# -*- coding: utf-8 -*-
"""
qsrun.py — 이것 하나만 실행하면 된다.

  python qsrun.py

qs_core.py 와 qs_data.py 가 있는 폴더에 넣을 것.
다른 파일(qs_fix, qs_shock)은 필요 없다. 전부 이 안에 들어 있다.

하는 일
  0. 폴더 상태 확인
  1. qs_core 슬랙 구멍 메우기 + 자가검사
  2. B1/B2/D/E 진단 (가능하면)
  3. 장애 인스턴스 탐색 -> shock_instance.json 저장
"""
import glob
import inspect
import json
import os
import sys
from collections import defaultdict

def _has_ledger_columns(path):
    """거래 원장인지 헤더만 보고 판정한다. BOM 과 CP949 를 모두 견딘다."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            head = f.readline()
    except UnicodeDecodeError:
        with open(path, encoding="cp949") as f:
            head = f.readline()
    cols = {c.strip() for c in head.split(",")}
    return {"Time", "Sender", "Receiver"} <= cols


HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

print("=" * 64)
print(" qsrun — 실행 폴더:", HERE)
print("=" * 64)

try:
    import numpy as np
    import qs_core as C
    import qs_data as D
except Exception as e:
    print(f"\nX 필요한 파일을 못 읽음: {e}")
    print("  이 파일을 qs_core.py / qs_data.py 가 있는 폴더에 두고 실행할 것.")
    print("  현재 폴더의 .py 파일:", sorted(glob.glob("*.py"))[:20])
    raise SystemExit(1)

csvs = sorted(glob.glob("*.csv"))
print(f"  보이는 CSV: {csvs if csvs else '없음 ★'}")
if not csvs:
    print("  X 원장 CSV 를 이 폴더에 두고 다시 실행.")
    raise SystemExit(1)

# ==================================================================
# 1. 슬랙 구멍 메우기
# ==================================================================
print("\n[1] qs_core 슬랙 구멍 메우기")

_orig_slack_layout = C.slack_layout


def slack_layout_fixed(inst):
    """잔고 0 + 수취 0 인 은행도 제약을 받게 한다."""
    npay = len(inst.payments)
    n = npay
    specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank)
        rhs = inst.balances[bank]
        hi = sum(max(0.0, float(x)) for x in c)
        if hi <= rhs:
            continue                       # 최대로 보내도 잔고 안 넘음
        sw = C.slack_weights(c, rhs)       # 빈 목록이어도 벌점은 건다
        idxs = list(range(n, n + len(sw)))
        n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


_probe = C.Instance(["A", "B"], [("A", "B", 3, 1.0)], {"A": 0, "B": 0}, set())
_before = sum(C.exact_reference(_probe, (1.0, 0.0, 0.0))["best_x"])
C.slack_layout = slack_layout_fixed
_after = sum(C.exact_reference(_probe, (1.0, 0.0, 0.0))["best_x"])
print(f"    자가검사: 잔고 0 인 A 가 3을 보내는 문제 -> "
      f"고치기 전 {_before}건 / 고친 후 {_after}건")
print("    =>", "구멍 메움 확인" if (_before == 1 and _after == 0)
      else "★예상과 다름 — 이 줄을 클로드에 알릴 것")

# ==================================================================
# 2. B1/B2/D/E 진단
# ==================================================================
print("\n[2] B1/B2/D/E 진단 — 현재 이 경로는 동작하지 않는다.")
print("    cloud1_pasqal.build_stage_problem 은 (Q, const, info, note) 를 돌려주는데")
print("    이 진단은 qs_core.Instance 를 요구한다. info 에 결제쌍이 없어 Instance 를")
print("    되만들 수 없다 — 시그니처가 아니라 반환 구조가 어긋난 것이다.")
print("    파스칼 관련 수치는 score_pair.py 로 검증한다 (START_HERE 4번).")
print("    건너뛰고 계속 진행한다.")


# ==================================================================
# 3. 장애 인스턴스 탐색
# ==================================================================
# 자동 선택(sorted(glob)[0])은 Main_Bank_data.csv 를 집어 KeyError 를 낸다.
# 그 파일은 은행 메타데이터이지 거래 원장이 아니다. 원장을 명시 고정한다.
CSV = "ledger.csv"             # 자동 선택 금지 — qsrun_stress.py 와 같은 방식
QUBIT_CAP = 20
N_PAY = 8
WEIGHTS = (1.0, 0.0, 0.5)      # (금액, 상계불균형, 지연)
WINDOWS = [("09:00", "12:00"), ("10:00", "13:00"), ("13:00", "16:00")]

csv = CSV or csvs[0]
if csv and not _has_ledger_columns(csv):
    sys.exit(f"[중단] {csv} 는 거래 원장이 아니다 (Time/Sender/Receiver 컬럼 없음).\n"
             f"        CSV 변수에 원장 파일명을 지정할 것 — 예: ledger.csv")
print(f"\n[3] 장애 인스턴스 탐색 — 원장: {csv}")
df = D.load_csv(csv)
print(f"    거래 {len(df):,}건 / 은행 {len(set(df.Sender) | set(df.Receiver))}개")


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
    bl = sorted(rng.choice(len(pays), size=min(n_bl, len(pays)),
                           replace=False).tolist())
    pays = [(a, b, amt, (backlog_weight if k in set(bl) else 1.0))
            for k, (a, b, amt, _) in enumerate(pays)]
    return C.Instance(banks, pays, bal, set(),
                      meta=dict(mode="shock_csv", alpha=alpha,
                                max_levels=max_levels, backlog=bl,
                                backlog_weight=backlog_weight))


def audit(inst, weights=WEIGHTS, verbose=False):
    ref = C.exact_reference(inst, weights)
    npay = len(inst.payments)
    single = sum(1 for k in range(npay)
                 if C.feasible(inst, [1 if i == k else 0 for i in range(npay)]))
    k_opt = sum(ref["best_x"])
    viol = C.total_violation(inst, list(ref["best_x"]))
    A, B = ref["n_feasible"] > 1, k_opt >= 1
    Cc, Dd = k_opt > single, viol <= 1e-9
    out = dict(n_qubits=ref["n_qubits"], e_best=ref["e_best"], k_opt=k_opt,
               single=single, n_feasible=ref["n_feasible"], viol=viol,
               best_x=ref["best_x"], passed=bool(A and B and Cc and Dd))
    if verbose:
        print(f"    {'O' if A else 'X'} A 실행가능 조합 {ref['n_feasible']}개 (>1)")
        print(f"    {'O' if B else 'X'} B 최적 성사 {k_opt}건 (>=1)")
        print(f"    {'O' if Cc else 'X'} C 교착해소: 최적 {k_opt}건 > 단독 {single}건")
        print(f"    {'O' if Dd else 'X'} D 최적해 규칙 준수 (위반량 {viol:.1f})")
        print("    =>", "장애 인스턴스 적합" if out["passed"] else "★부적합")
    return out


def cyclic_pick(cand, n_pay, rng):
    rows = cand.sample(frac=1, random_state=int(rng.integers(1_000_000)))
    picked, oc, ic = [], {}, {}
    for i, r in rows.iterrows():
        if len(picked) >= n_pay:
            break
        if oc.get(r.Sender, 0) >= 3 or ic.get(r.Receiver, 0) >= 3:
            continue
        picked.append(i)
        oc[r.Sender] = oc.get(r.Sender, 0) + 1
        ic[r.Receiver] = ic.get(r.Receiver, 0) + 1
    return cand.loc[picked]


print("    탐색 중 (10~40초)...")
rng = np.random.default_rng(0)
found = []
for w0, w1 in WINDOWS:
    win = outage_window(df, w0, w1)
    if len(win) == 0:
        continue
    order = list(D.sinkrank(win).keys())
    for topn in (5, 6, 7):
        banks = set(order[:topn])
        cand = win[win.Sender.isin(banks) & win.Receiver.isin(banks)]
        if len(cand) < N_PAY + 2:
            continue
        for trial in range(25):
            part = cyclic_pick(cand, N_PAY, rng)
            if len(part) < N_PAY:
                continue
            for ml in (4, 8, 16):
                for a in (0.45, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10):
                    inst = make_shock_instance(part, a, ml, seed=trial)
                    r = audit(inst)
                    if r["passed"] and r["n_qubits"] <= QUBIT_CAP:
                        r.update(win=f"{w0}-{w1}", ml=ml, alpha=a, inst=inst,
                                 cash=any(v > 0 for v in inst.balances.values()))
                        found.append(r)

if not found:
    print("\n    X 조건 통과 설정 없음. QUBIT_CAP 를 올려서 다시 실행.")
    raise SystemExit(1)

found.sort(key=lambda d: (not d["cash"], -(d["k_opt"] - d["single"]), d["n_qubits"]))
print(f"\n    통과 설정 {len(found)}개. 상위 6개:")
print(f"    {'큐빗':>5}{'창구':>14}{'ml':>4}{'alpha':>7}"
      f"{'e_best':>9}{'최적':>5}{'단독':>5}{'교착':>5}")
for d in found[:6]:
    print(f"    {d['n_qubits']:>5}{d['win']:>14}{d['ml']:>4}{d['alpha']:>7}"
          f"{d['e_best']:>9.2f}{d['k_opt']:>5}{d['single']:>5}"
          f"{d['k_opt'] - d['single']:>5}")

best = found[0]
inst = best["inst"]
print("\n" + "=" * 64)
print(" 채택된 장애 인스턴스")
print("=" * 64)
print(f"  창구 {best['win']} / 은행 {len(inst.banks)}개 / "
      f"결제 {len(inst.payments)}건 / 큐빗 {best['n_qubits']}")
print(f"  금액: {inst.amounts}")
print(f"  잔고: {inst.balances}")
print(f"  대기물량(지연 3배): {inst.meta['backlog']}")
audit(inst, verbose=True)

out = dict(csv=csv, window=best["win"], weights=list(WEIGHTS),
           max_levels=best["ml"], alpha=best["alpha"],
           n_qubits=best["n_qubits"], banks=inst.banks,
           payments=[[a, b, int(amt), float(w)] for a, b, amt, w in inst.payments],
           balances={k: int(v) for k, v in inst.balances.items()},
           meta=inst.meta,
           audit=dict(e_best=best["e_best"], k_opt=best["k_opt"],
                      single=best["single"], n_feasible=best["n_feasible"],
                      violation=best["viol"], best_x=list(best["best_x"])),
           note="qs_core.slack_layout 패치 적용 상태에서 생성됨")
with open("shock_instance.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n  -> shock_instance.json 저장 완료. 이 파일을 클로드에 올릴 것.")