# GRIDLOCK_SCAN_V2
# gridlock_scan.py — 교착 조각의 크기별 존재·채택률 + 두 축 난이도 (양자 계산 없음)
#
# 왜 두 축인가
#   현실 RTGS 에서 그리디가 실패한다는 근거는 영란은행 LSM(유동성 요구량 20% 절감)이다.
#   그건 '유동성 사용' 축이고, 우리가 쓰던 hardness 는 '처리 금액' 축이다. 서로 다르다.
#   실측: 금액 난이도 8~12% 인 조각에서 유동성 절감이 38~48% 로 나왔다.
#   -> 금액 축만 보면 "규모가 커지면 쉬워진다"로 잘못 읽힌다.
#
# 세 지표
#   1) 금액 난이도   = 1 - 탐욕settle / 최적settle          (기존 hardness)
#   2) LSM 절감      = 1 - 최소liq(탐욕과 같은 금액) / 탐욕liq
#                      탐욕이 0건이면 정의 불가 -> 교착 조각에서는 안 나온다
#   3) 유동성 효율   = 최적settle / 최적liq                  (교착 18q 의 '5.5배'가 이 값)
#
# 교착 4조건 (전부 통과해야 채택)
#   A 실행가능 조합 > 1 / B 최적 성사 >= 1 / C 최적 > 단독 / D 위반 0
#
# 사전 선언 원칙: 탐색 격자를 아래에 고정하고 로그에 전량 보고한다.
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\gridlock_scan.py > .\gridlock_log.txt 2>&1

import os, sys, json, time, argparse
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import qs_core as C
import qs_data as D
import qs_classical as CL

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="ledger.csv")
ap.add_argument("--targets", default="12,15,18,21")
ap.add_argument("--tol", type=int, default=1)
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--budget", type=float, default=600.0, help="목표 크기당 시간 상한(초)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="gridlock_scan.json")
args = ap.parse_args()

WEIGHTS = (1.0, 0.0, 0.5)
WINDOWS = [("09:00", "12:00"), ("10:00", "13:00"), ("13:00", "16:00")]
TOPNS   = (4, 5, 6, 7)
MLS     = (4, 8)
ALPHAS  = (0.45, 0.35, 0.25, 0.15)
NPAYS   = (4, 5, 6, 7, 8, 9, 10, 11, 12)

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

def slack_layout_fixed(inst):
    npay = len(inst.payments); n = npay; specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank); rhs = inst.balances[bank]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs)
        idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n

_p = C.Instance(["A", "B"], [("A", "B", 3, 1.0)], {"A": 0, "B": 0}, set())
_b = sum(C.exact_reference(_p, (1.0, 0.0, 0.0))["best_x"])
C.slack_layout = slack_layout_fixed
_a = sum(C.exact_reference(_p, (1.0, 0.0, 0.0))["best_x"])
print("슬랙 패치 자가검사: %d건 -> %d건 %s" % (_b, _a, "OK" if (_b == 1 and _a == 0) else "★이상"))

def min_liq_for(inst, target):
    """금액을 target 이상 처리하면서 유동성 사용을 최소화 (Davey&Gray LSM 정의)."""
    amt = np.array(inst.amounts, float); A = C.coeff_matrix(inst)
    bal = np.array([inst.balances[b] for b in inst.banks], float)
    npay, nb = len(amt), len(inst.banks)
    c = np.concatenate([np.zeros(npay), np.ones(nb)])
    cons = [LinearConstraint(np.hstack([A, -np.eye(nb)]), -np.inf, 0),
            LinearConstraint(np.hstack([A, np.zeros((nb, nb))]), -np.inf, bal),
            LinearConstraint(np.concatenate([-amt, np.zeros(nb)])[None, :],
                             -np.inf, -target + 1e-9)]
    integ = np.concatenate([np.ones(npay), np.zeros(nb)])
    try:
        r = milp(c=c, constraints=cons, integrality=integ,
                 bounds=Bounds(np.zeros(npay + nb),
                               np.concatenate([np.ones(npay), np.full(nb, np.inf)])))
        return float(r.fun) if r.success else None
    except Exception:
        return None

def make_inst(part, alpha, ml, backlog_frac=0.4, bw=3.0, seed=0):
    unit = float(part["Amount_KRW"].max()) / ml
    pays, out_raw = [], defaultdict(float)
    for _, r in part.iterrows():
        a = max(1, int(round(r["Amount_KRW"] / unit)))
        pays.append((r["Sender"], r["Receiver"], a, 1.0))
        out_raw[r["Sender"]] += r["Amount_KRW"]
    banks = sorted(set(part["Sender"]) | set(part["Receiver"]))
    bal = {b: max(0, int(round(alpha * out_raw.get(b, 0.0) / unit))) for b in banks}
    rng = np.random.default_rng(seed)
    nb = max(1, round(len(pays) * backlog_frac))
    bl = sorted(rng.choice(len(pays), size=min(nb, len(pays)), replace=False).tolist())
    pays = [(a, b, amt, (bw if k in set(bl) else 1.0))
            for k, (a, b, amt, _) in enumerate(pays)]
    return C.Instance(banks, pays, bal, set(),
                      meta=dict(mode="gridlock_scan", alpha=alpha, max_levels=ml,
                                backlog=bl, backlog_weight=bw))

def audit(inst):
    ref = C.exact_reference(inst, WEIGHTS)
    npay = len(inst.payments)
    single = sum(1 for k in range(npay)
                 if C.feasible(inst, [1 if i == k else 0 for i in range(npay)]))
    bx = list(ref["best_x"])
    k_opt = sum(bx)
    viol = C.total_violation(inst, bx)
    opt = C.raw_objectives(inst, bx)
    g, _ = CL.greedy(inst, "value")
    og = C.raw_objectives(inst, g)
    best = ref.get("best_settle") or 0.0

    hard_amt = 1.0 - og["settle"] / max(best, 1e-9)                   # 지표 1
    lsm = None                                                        # 지표 2
    if og["liq_used"] > 1e-9 and og["settle"] > 1e-9:
        L = min_liq_for(inst, og["settle"])
        if L is not None:
            lsm = 1.0 - L / og["liq_used"]
    eff = (opt["settle"] / opt["liq_used"]) if opt["liq_used"] > 1e-9 else None  # 지표 3

    return dict(n=ref["n_qubits"], npay=npay, e_best=ref["e_best"],
                k_opt=k_opt, single=single, nfeas=ref["n_feasible"], viol=viol,
                best_settle=best, greedy_settle=og["settle"],
                opt_liq=opt["liq_used"], greedy_liq=og["liq_used"],
                hard_amt=hard_amt, lsm_saving=lsm, liq_eff=eff,
                A=ref["n_feasible"] > 1, B=k_opt >= 1,
                Cc=k_opt > single, Dd=viol <= 1e-9)

def pick(cand, npay, rng):
    rows = cand.sample(frac=1, random_state=int(rng.integers(1_000_000)))
    got, oc, ic = [], {}, {}
    for i, r in rows.iterrows():
        if len(got) >= npay: break
        if oc.get(r.Sender, 0) >= 3 or ic.get(r.Receiver, 0) >= 3: continue
        got.append(i); oc[r.Sender] = oc.get(r.Sender, 0) + 1
        ic[r.Receiver] = ic.get(r.Receiver, 0) + 1
    return cand.loc[got]

print("=" * 78)
print("원장 %s / 가중치 %s" % (args.csv, WEIGHTS))
print("사전 선언 격자: 창구 %d종 / 은행 %s / ml %s / alpha %s / 결제 %s / trials %d"
      % (len(WINDOWS), TOPNS, MLS, ALPHAS, NPAYS, args.trials))
df = D.load_csv(args.csv)
print("거래 %d건" % len(df))
targets = [int(x) for x in args.targets.split(",")]
rng = np.random.default_rng(args.seed)
out = []

for tgt in targets:
    lo, hi = tgt - args.tol, tgt + args.tol
    t0 = time.time(); tried = passed = 0; hits = []; alls = []; stop = False
    print("=" * 78)
    print("[목표 %d큐빗 (%d~%d)]" % (tgt, lo, hi))
    for w0, w1 in WINDOWS:
        if stop: break
        day = sorted(df["date"].unique())[0]
        d = df[df["date"] == day]
        hm = d["Time"].dt.strftime("%H:%M")
        win = d[(hm >= w0) & (hm < w1)]
        if len(win) == 0: continue
        order = list(D.sinkrank(win).keys())
        for topn in TOPNS:
            if stop: break
            banks = set(order[:topn])
            cand = win[win.Sender.isin(banks) & win.Receiver.isin(banks)]
            for npay in NPAYS:
                if stop: break
                if len(cand) < npay: continue
                for tr in range(args.trials):
                    if time.time() - t0 > args.budget:
                        print("  시간 상한 %.0f초 도달, 이 크기 중단" % args.budget)
                        stop = True; break
                    part = pick(cand, npay, rng)
                    if len(part) < npay: continue
                    for ml in MLS:
                        for al in ALPHAS:
                            inst = make_inst(part, al, ml, seed=tr)
                            try:
                                _, _, nn = C.slack_layout(inst)
                            except Exception:
                                continue
                            if not (lo <= nn <= hi):
                                continue
                            tried += 1
                            r = audit(inst)
                            r.update(win="%s-%s" % (w0, w1), topn=topn, ml=ml, alpha=al)
                            alls.append(r)
                            if r["A"] and r["B"] and r["Cc"] and r["Dd"]:
                                passed += 1; hits.append(r)
    dt = time.time() - t0
    rate = passed / tried if tried else 0.0
    print("  시도 %d / 통과 %d -> 채택률 %.1f%%  (%.0f초)" % (tried, passed, 100 * rate, dt))

    def med(rows, key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(np.median(v)) if v else None
    def fmt(x, pct=True):
        return "-" if x is None else ("%.0f%%" % (100 * x) if pct else "%.2f배" % x)

    print("  [전체 %d개]  금액난이도 중앙 %s | LSM절감 중앙 %s | 유동성효율 중앙 %s"
          % (len(alls), fmt(med(alls, "hard_amt")), fmt(med(alls, "lsm_saving")),
             fmt(med(alls, "liq_eff"), False)))
    if hits:
        print("  [교착 %d개] 금액난이도 중앙 %s | LSM절감 중앙 %s | 유동성효율 중앙 %s"
              % (len(hits), fmt(med(hits, "hard_amt")), fmt(med(hits, "lsm_saving")),
                 fmt(med(hits, "liq_eff"), False)))
        hits.sort(key=lambda r: (-(r["k_opt"] - r["single"]), -r["hard_amt"]))
        b = hits[0]
        print("  최고 교착: %d큐빗 결제%d | 최적 %d건 / 단독 %d건 (강도 %d)"
              % (b["n"], b["npay"], b["k_opt"], b["single"], b["k_opt"] - b["single"]))
        print("            금액난이도 %s | 유동성효율 %s | 최적 settle %.1f / liq %.1f"
              % (fmt(b["hard_amt"]), fmt(b["liq_eff"], False), b["best_settle"], b["opt_liq"]))
        h100 = [r for r in hits if r["hard_amt"] > 0.999 and r["best_settle"] > 0]
        print("  난이도 100%% 이면서 최적금액>0: %d개" % len(h100))
    else:
        print("  교착 조각 없음")
    out.append(dict(target=tgt, tried=tried, passed=passed, rate=rate, seconds=dt,
                    all_median=dict(hard_amt=med(alls, "hard_amt"),
                                    lsm_saving=med(alls, "lsm_saving"),
                                    liq_eff=med(alls, "liq_eff")),
                    hit_median=dict(hard_amt=med(hits, "hard_amt"),
                                    lsm_saving=med(hits, "lsm_saving"),
                                    liq_eff=med(hits, "liq_eff")),
                    hits=hits[:10]))

print("=" * 78)
print("%-8s %-7s %-7s %-9s %-11s %-11s %-11s"
      % ("목표큐빗", "시도", "통과", "채택률", "금액난이도", "LSM절감", "유동성효율"))
for o in out:
    m = o["all_median"]
    f = lambda x, p=True: "-" if x is None else ("%.0f%%" % (100 * x) if p else "%.2f배" % x)
    print("%-8d %-7d %-7d %-9s %-11s %-11s %-11s"
          % (o["target"], o["tried"], o["passed"], "%.1f%%" % (100 * o["rate"]),
             f(m["hard_amt"]), f(m["lsm_saving"]), f(m["liq_eff"], False)))
print()
print("읽는 법")
print("  금액난이도가 크기와 함께 떨어지는데 LSM절감이 유지·상승하면,")
print("  '규모가 커지면 쉬워진다'는 금액 축에서만 참이다.")
print("  영란은행이 LSM 을 도입한 이유가 후자 축이다 (Davey&Gray 2014, 요구량 20% 절감).")
json.dump(dict(csv=args.csv, weights=list(WEIGHTS),
               grid=dict(windows=WINDOWS, topns=list(TOPNS), mls=list(MLS),
                         alphas=list(ALPHAS), npays=list(NPAYS), trials=args.trials),
               results=out),
          open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("\n저장:", args.out)
print("=" * 78)