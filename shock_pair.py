# SHOCK_PAIR_V1
# shock_pair.py — 팀원 스트레스 원장에서 "격자 친화 / 비친화" 교착 인스턴스 쌍을 찾는다
#
# 목적 (8/22 파스칼 잔여 200샷 설계):
#   B1/B2 는 원래 '격자 친화 최상 / 최하' 대조 설계였으나 은행 데이터가 안 들어간
#   합성 문제였다(심사평 1의 뿌리). 같은 설계를 진짜 교착 인스턴스로 재현한다.
#   18큐빗은 무잡음 에뮬도 못 찾았으므로 8~10큐빗으로 낮춘다(진단이 지시한 선택).
#
# 흐름:
#   0. 스트레스 원장을 레벨별 CSV 로 분리 (심사평 3 실험에도 그대로 쓴다)
#   1. qs_core.slack_layout 패치 (qsrun.py 와 동일)
#   2. 레벨별로 교착 인스턴스 탐색 + 4조건 감사
#   3. 통과분에 대해 게이지 변환 -> friendliness_score 로 격자 친화도 평가
#   4. 친화 최상 / 최하 한 쌍 선정 -> shock_friendly.json / shock_unfriendly.json
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_pair.py > .\shock_pair_log.txt 2>&1

import os, sys, json, glob, argparse
from collections import defaultdict
import numpy as np
import pandas as pd

import qs_core as C
import qs_bridge as B
import qs_layout as L

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="Main_Data_Outage_Stress_Combined.csv")
ap.add_argument("--levels", default="70,50,30", help="탐색할 스트레스 레벨(쉼표)")
ap.add_argument("--qmin", type=int, default=8)
ap.add_argument("--qmax", type=int, default=10)
ap.add_argument("--npay", default="4,5", help="결제 건수 후보")
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

WEIGHTS = (1.0, 0.0, 0.5)
WINDOWS = [("09:00", "12:00"), ("10:00", "13:00"), ("13:00", "16:00")]

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

# ==================================================================
print("=" * 68)
print("[0] 원장 분리")
if not os.path.exists(args.csv):
    print("FAIL: %s 없음" % args.csv); sys.exit(1)
raw = pd.read_csv(args.csv)
print("  전체 %d행 | 열: %s" % (len(raw), safe(list(raw.columns))))

lvcol = next((c for c in raw.columns if "stress" in c.lower()), None)
if lvcol is None:
    print("FAIL: Stress_Level 열을 못 찾음"); sys.exit(1)
levels = [int(x) for x in args.levels.split(",")]
split_files = {}
for lv in sorted(raw[lvcol].unique()):
    sub = raw[raw[lvcol] == lv].drop(columns=[lvcol])
    fn = "ledger_stress%s.csv" % lv
    sub.to_csv(fn, index=False, encoding="utf-8-sig")
    split_files[int(lv)] = fn
    print("  레벨 %-3s -> %s (%d행, 은행 %d)"
          % (lv, fn, len(sub), len(set(sub.Sender) | set(sub.Receiver))))

# ==================================================================
print("\n[1] qs_core 슬랙 패치")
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

_probe = C.Instance(["A", "B"], [("A", "B", 3, 1.0)], {"A": 0, "B": 0}, set())
_before = sum(C.exact_reference(_probe, (1.0, 0.0, 0.0))["best_x"])
C.slack_layout = slack_layout_fixed
_after = sum(C.exact_reference(_probe, (1.0, 0.0, 0.0))["best_x"])
print("  자가검사 %d건 -> %d건 : %s" % (_before, _after,
      "패치 확인" if (_before == 1 and _after == 0) else "★예상과 다름"))

# ==================================================================
print("\n[2] 격자 준비")
device = None
u, p, pr = (os.environ.get("PASQAL_USER"), os.environ.get("PASQAL_PASS"),
            os.environ.get("PASQAL_PROJECT"))
if u and p and pr:
    try:
        from pulser_pasqal import PasqalCloud
        devs = dict(PasqalCloud(username=u, password=p, project_id=pr).fetch_available_devices())
        device = next((d for k, d in devs.items() if "fresnel_can1" in str(k).lower()), None)
        print("  장비: FRESNEL_CAN1 (클라우드 실측 사양)")
    except Exception as e:
        print("  클라우드 조회 실패:", safe(repr(e))[:120])
if device is None:
    from pulser.devices import AnalogDevice as device
    print("  장비: AnalogDevice (로컬 대체 — 친화도는 격자 간격에만 의존하므로 사용 가능,")
    print("        단 최종 제출 전 클라우드 사양으로 재확인 권장)")

layout = None
for na in range(args.qmax, args.qmin - 1, -1):
    picked, err = L.get_layout(device, n_atoms=na)
    if picked is not None:
        layout = picked[1]
        print("  격자: %s (트랩 %d)" % (safe(picked[0]), layout.number_of_traps))
        break
if layout is None:
    print("FAIL: 격자를 못 얻음"); sys.exit(1)

# ==================================================================
def outage_window(df, start, end, day=None):
    day = day or sorted(df["date"].unique())[0]
    d = df[df["date"] == day].copy()
    hm = d["Time"].dt.strftime("%H:%M")
    return d[(hm >= start) & (hm < end)]

def make_shock_instance(part, alpha, max_levels, backlog_frac=0.4,
                        backlog_weight=3.0, seed=0):
    unit = float(part["Amount_KRW"].max()) / max_levels
    pays, out_raw = [], defaultdict(float)
    for _, r in part.iterrows():
        a = max(1, int(round(r["Amount_KRW"] / unit)))
        pays.append((r["Sender"], r["Receiver"], a, 1.0))
        out_raw[r["Sender"]] += r["Amount_KRW"]
    banks = sorted(set(part["Sender"]) | set(part["Receiver"]))
    bal = {b: max(0, int(round(alpha * out_raw.get(b, 0.0) / unit))) for b in banks}
    rng = np.random.default_rng(seed)
    n_bl = max(1, round(len(pays) * backlog_frac))
    bl = sorted(rng.choice(len(pays), size=min(n_bl, len(pays)), replace=False).tolist())
    pays = [(a, b, amt, (backlog_weight if k in set(bl) else 1.0))
            for k, (a, b, amt, _) in enumerate(pays)]
    return C.Instance(banks, pays, bal, set(),
                      meta=dict(mode="shock_stress", alpha=alpha,
                                max_levels=max_levels, backlog=bl,
                                backlog_weight=backlog_weight))

def audit(inst, weights=WEIGHTS):
    ref = C.exact_reference(inst, weights)
    npay = len(inst.payments)
    single = sum(1 for k in range(npay)
                 if C.feasible(inst, [1 if i == k else 0 for i in range(npay)]))
    k_opt = sum(ref["best_x"])
    viol = C.total_violation(inst, list(ref["best_x"]))
    ok = (ref["n_feasible"] > 1) and (k_opt >= 1) and (k_opt > single) and (viol <= 1e-9)
    return dict(n_qubits=ref["n_qubits"], e_best=ref["e_best"], k_opt=k_opt,
                single=single, n_feasible=ref["n_feasible"], viol=viol,
                best_x=list(ref["best_x"]), passed=bool(ok))

def cyclic_pick(cand, n_pay, rng):
    rows = cand.sample(frac=1, random_state=int(rng.integers(1_000_000)))
    picked, oc, ic = [], {}, {}
    for i, r in rows.iterrows():
        if len(picked) >= n_pay: break
        if oc.get(r.Sender, 0) >= 3 or ic.get(r.Receiver, 0) >= 3: continue
        picked.append(i); oc[r.Sender] = oc.get(r.Sender, 0) + 1; ic[r.Receiver] = ic.get(r.Receiver, 0) + 1
    return cand.loc[picked]

def friendliness_of(inst):
    """qs_core 대칭형 -> step 규약 -> 게이지 -> 친화도. (규약 변환 필수)"""
    Q_sym, const, npay, n, _ = C.build_qubo(inst, WEIGHTS)
    Q_step = B.to_step_convention(Q_sym)
    Q2, flips, resid, const2, meta = B.gauge_transform(Q_step, const)
    if not meta.get("all_removed", False):
        return None, None, "게이지 잔존(음수 결합 제거 실패)"
    sc, det = L.friendliness_score(Q2, layout)
    if not np.isfinite(sc):
        return None, None, det.get("note", "친화도 계산 불가")
    return float(sc), det, None

# ==================================================================
print("\n[3] 교착 인스턴스 탐색 + 친화도 평가")
import qs_data as D
rng = np.random.default_rng(args.seed)
NPAYS = [int(x) for x in args.npay.split(",")]
cands = []
for lv in levels:
    fn = split_files.get(lv)
    if fn is None:
        print("  레벨 %s 없음, 건너뜀" % lv); continue
    df = D.load_csv(fn)
    print("  [레벨 %s] 거래 %d건" % (lv, len(df)))
    for w0, w1 in WINDOWS:
        win = outage_window(df, w0, w1)
        if len(win) == 0: continue
        order = list(D.sinkrank(win).keys())
        for topn in (4, 5, 6):
            banks = set(order[:topn])
            cand = win[win.Sender.isin(banks) & win.Receiver.isin(banks)]
            for npay in NPAYS:
                if len(cand) < npay + 1: continue
                for trial in range(args.trials):
                    part = cyclic_pick(cand, npay, rng)
                    if len(part) < npay: continue
                    for ml in (4, 8):
                        for a in (0.45, 0.35, 0.25, 0.15):
                            inst = make_shock_instance(part, a, ml, seed=trial)
                            r = audit(inst)
                            if not r["passed"]: continue
                            if not (args.qmin <= r["n_qubits"] <= args.qmax): continue
                            fs, det, err = friendliness_of(inst)
                            if fs is None: continue
                            r.update(level=lv, win="%s-%s" % (w0, w1), topn=topn,
                                     npay=npay, ml=ml, alpha=a, friendliness=fs,
                                     detail=det, inst=inst)
                            cands.append(r)
    print("      누적 후보 %d개" % len(cands))

if len(cands) < 2:
    print("\nFAIL: 후보 %d개. --qmax 를 올리거나 --trials 를 늘려 재실행." % len(cands))
    sys.exit(1)

# 중복 제거 (같은 결제 집합)
seen, uniq = set(), []
for r in cands:
    key = (r["level"], tuple(sorted((a, b, amt) for a, b, amt, _ in r["inst"].payments)),
           r["ml"], r["alpha"])
    if key in seen: continue
    seen.add(key); uniq.append(r)
print("\n  고유 후보 %d개 (중복 제거 전 %d)" % (len(uniq), len(cands)))

uniq.sort(key=lambda d: d["friendliness"])
STRONG = [r for r in uniq if r["k_opt"] - r["single"] >= 2]
if len(STRONG) >= 2:
    uniq = STRONG
    print("  교착강도 2 이상만 사용: %d개" % len(uniq))
print("\n  친화도 순 상위/하위 (낮을수록 격자 친화적)")
print("   %-6s %-4s %-13s %-4s %-6s %-7s %-6s %-5s %-5s %-6s"
      % ("친화도", "레벨", "창구", "큐빗", "e_best", "최적/단독", "실행가", "결제", "ml", "alpha"))
for r in uniq[:4] + (["..."] if len(uniq) > 8 else []) + uniq[-4:]:
    if r == "...":
        print("   ..."); continue
    print("   %-6.3f %-4s %-13s %-4d %-6.1f %-7s %-6d %-5d %-5d %-6s"
          % (r["friendliness"], r["level"], r["win"], r["n_qubits"], r["e_best"],
             "%d/%d" % (r["k_opt"], r["single"]), r["n_feasible"], r["npay"], r["ml"], r["alpha"]))

def _key(r):
    return (r["n_qubits"], round(r["e_best"], 3), r["k_opt"], r["single"],
            r["n_feasible"], r["npay"], r["win"])
groups = {}
for r in uniq:
    groups.setdefault(_key(r), []).append(r)
matched = [(g[-1]["friendliness"] - g[0]["friendliness"], g[0], g[-1])
           for g in groups.values() if len(g) >= 2]
if matched:
    gap, friendly, unfriendly = max(matched, key=lambda t: t[0])
    print("  ★일치 쌍 채택: 조건 동일, 친화도 차 %.3f" % gap)
else:
    friendly, unfriendly = uniq[0], uniq[-1]
    print("  일치 쌍 없음 - 최소/최대로 대체")
for tag, r, fn in (("친화 최상", friendly, "shock_friendly.json"),
                   ("비친화 최상", unfriendly, "shock_unfriendly.json")):
    inst = r["inst"]
    print("\n" + "=" * 68)
    print(" %s -> %s" % (tag, fn))
    print("=" * 68)
    print("  레벨 %s / 창구 %s / 은행 %d / 결제 %d / 큐빗 %d"
          % (r["level"], r["win"], len(inst.banks), len(inst.payments), r["n_qubits"]))
    print("  친화도 %.4f (결합 %d개 중 격자 실현값 10%% 이내 %.0f%%)"
          % (r["friendliness"], r["detail"]["n_couplings"],
             100 * r["detail"]["frac_within_10pct"]))
    print("  e_best %.1f / 최적 %d건 / 단독 %d건 / 교착강도 %d / 실행가능 %d"
          % (r["e_best"], r["k_opt"], r["single"], r["k_opt"] - r["single"], r["n_feasible"]))
    print("  금액 %s / 잔고 %s" % (inst.amounts, safe(inst.balances)))
    out = dict(source_csv=split_files[r["level"]], stress_level=r["level"],
               window=r["win"], weights=list(WEIGHTS), max_levels=r["ml"],
               alpha=r["alpha"], n_qubits=r["n_qubits"], banks=list(inst.banks),
               payments=[[a, b, int(amt), float(w)] for a, b, amt, w in inst.payments],
               balances={k: int(v) for k, v in inst.balances.items()},
               meta=inst.meta,
               audit=dict(e_best=r["e_best"], k_opt=r["k_opt"], single=r["single"],
                          n_feasible=r["n_feasible"], violation=r["viol"],
                          best_x=r["best_x"]),
               friendliness=dict(score=r["friendliness"], **r["detail"]),
               note="shock_pair.py 산출. slack_layout 패치 적용. "
                    "파스칼 탑재 시 to_step_convention -> gauge_transform 순서 필수")
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

json.dump([{k: v for k, v in r.items() if k != "inst"} for r in uniq],
          open("shock_pair_candidates.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
print("\n저장: shock_friendly.json / shock_unfriendly.json / shock_pair_candidates.json")
print("친화도 대비 %.3f -> %.3f (%.1f배)"
      % (friendly["friendliness"], unfriendly["friendliness"],
         unfriendly["friendliness"] / max(friendly["friendliness"], 1e-9)))
print("=" * 68)