# Q7_CHECK_V1
# q7_check.py — 7큐빗 인스턴스가 '문제로서 성립하는가'를 먼저 판정한다
#
# 배경: 심사평 2 가 명시한 크기 목록(7·15·20·23) 중 7만 미측정.
#       인수인계 기준 7큐빗 = 결제 1~2건이라 순서 결정 문제가 성립 안 할 수 있다.
#       성립하면 probe2 로 측정하고, 안 하면 사유를 수치로 남긴다. 둘 다 답이다.
#
# 판정 기준 (교착 인스턴스와 동일한 4조건 + 탐색성):
#   A 실행가능 조합 > 1      (선택지가 있는가)
#   B 최적 성사 >= 1건        (아무것도 안 하기가 최적이 아닌가)
#   C 최적 > 단독 가능        (묶어야 풀리는가 = 교착)
#   D 최적해 규칙 준수
#   E 탐색성: 최적해가 유일하지 않거나 전수 열거가 자명하지 않은가
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\q7_check.py > .\q7_check_log.txt 2>&1

import os, sys, glob, json, inspect, itertools
from collections import defaultdict
import numpy as np

import qs_core as C

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

TARGET = 7
WEIGHTS = (1.0, 0.0, 0.0)     # p(N) 계열과 동일 규약 (교착 인스턴스의 0.5 아님)

print("=" * 70)
print("[0] qs_data 인스턴스 생성 경로 확인")
try:
    import qs_data as D
except Exception as e:
    print("qs_data import 실패:", safe(repr(e))); sys.exit(1)
fns = [(n, f) for n, f in inspect.getmembers(D, inspect.isfunction)
       if getattr(f, "__module__", "") == D.__name__]
for n, f in fns:
    try:
        sg = str(inspect.signature(f))
    except Exception:
        sg = "(?)"
    print("  %-22s %s" % (n, safe(sg)[:80]))

csvs = sorted(glob.glob("*.csv"))
LEDGER = "ledger.csv" if os.path.exists("ledger.csv") else (csvs[0] if csvs else None)
print("  원장:", LEDGER, "(12~20큐빗 계열과 같은 원장을 써야 비교 가능)")
if LEDGER is None:
    print("FAIL: CSV 없음"); sys.exit(1)

print()
print("[1] 결제 건수 -> 큐빗 수 관계 (슬랙이 몇 개 붙는가)")
df = D.load_csv(LEDGER)
day = sorted(df["date"].unique())[0]
d = df[df["date"] == day].copy()
hm = d["Time"].dt.strftime("%H:%M")
win = d[(hm >= "09:00") & (hm < "12:00")]
print("  창구 09:00-12:00 거래 %d건" % len(win))

def build(part, alpha=0.25, max_levels=4, seed=0):
    unit = float(part["Amount_KRW"].max()) / max_levels
    pays, out_raw = [], defaultdict(float)
    for _, r in part.iterrows():
        a = max(1, int(round(r["Amount_KRW"] / unit)))
        pays.append((r["Sender"], r["Receiver"], a, 1.0))
        out_raw[r["Sender"]] += r["Amount_KRW"]
    banks = sorted(set(part["Sender"]) | set(part["Receiver"]))
    bal = {b: max(0, int(round(alpha * out_raw.get(b, 0.0) / unit))) for b in banks}
    return C.Instance(banks, pays, bal, set(),
                      meta=dict(mode="q7_probe", alpha=alpha, max_levels=max_levels))

def audit(inst, w=WEIGHTS):
    ref = C.exact_reference(inst, w)
    npay = len(inst.payments)
    single = sum(1 for k in range(npay)
                 if C.feasible(inst, [1 if i == k else 0 for i in range(npay)]))
    k_opt = sum(ref["best_x"])
    viol = C.total_violation(inst, list(ref["best_x"]))
    return dict(n=ref["n_qubits"], npay=npay, e_best=ref["e_best"], k_opt=k_opt,
                single=single, nfeas=ref["n_feasible"], viol=viol,
                A=ref["n_feasible"] > 1, B=k_opt >= 1,
                Cc=k_opt > single, Dd=viol <= 1e-9)

rng = np.random.default_rng(0)
order = list(D.sinkrank(win).keys())
rows = []
for npay in (1, 2, 3, 4, 5):
    for topn in (3, 4, 5):
        banks = set(order[:topn])
        cand = win[win.Sender.isin(banks) & win.Receiver.isin(banks)]
        if len(cand) < npay:
            continue
        for trial in range(30):
            part = cand.sample(n=npay, random_state=int(rng.integers(1_000_000)))
            for a in (0.45, 0.25, 0.15):
                inst = build(part, alpha=a)
                r = audit(inst)
                r.update(topn=topn, alpha=a, trial=trial, inst=inst)
                rows.append(r)

byn = defaultdict(list)
for r in rows:
    byn[r["n"]].append(r)
print("  결제  큐빗분포(개수)")
bypay = defaultdict(lambda: defaultdict(int))
for r in rows:
    bypay[r["npay"]][r["n"]] += 1
for npay in sorted(bypay):
    print("   %2d건 -> %s" % (npay, dict(sorted(bypay[npay].items()))))

print()
print("[2] 7큐빗 인스턴스 판정")
cands = byn.get(TARGET, [])
print("  7큐빗 후보 %d개" % len(cands))
if not cands:
    near = sorted(byn) if byn else []
    print("  ★ 7큐빗이 아예 생성되지 않음. 생성된 큐빗 수: %s" % near)
    print("  -> 사유: 이 원장·창구에서 결제 건수를 조정해도 7큐빗 구성이 나오지 않는다.")
    print("     (결제 n건 -> 슬랙이 은행 수만큼 붙어 큐빗이 건너뛴다)")
    json.dump(dict(target=TARGET, found=0, qubit_values=sorted(byn),
                   verdict="7큐빗 구성 미생성"),
              open("q7_check_result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n저장: q7_check_result.json")
    sys.exit(0)

ok = [r for r in cands if r["A"] and r["B"] and r["Cc"] and r["Dd"]]
partial = [r for r in cands if r["A"] and r["B"] and r["Dd"]]
print("  4조건 전부 통과 (교착 포함): %d개" % len(ok))
print("  A/B/D 통과, 교착(C) 없음:    %d개" % len(partial))
print()
print("  %-5s %-5s %-7s %-6s %-6s %-7s %-6s" % ("결제", "큐빗", "e_best", "최적", "단독", "실행가", "조건"))
for r in sorted(cands, key=lambda r: (-int(r["Cc"]), -r["nfeas"]))[:10]:
    print("  %-5d %-5d %-7.2f %-6d %-6d %-7d %s%s%s%s"
          % (r["npay"], r["n"], r["e_best"], r["k_opt"], r["single"], r["nfeas"],
             "A" if r["A"] else "-", "B" if r["B"] else "-",
             "C" if r["Cc"] else "-", "D" if r["Dd"] else "-"))

print()
if ok:
    best = max(ok, key=lambda r: (r["k_opt"] - r["single"], r["nfeas"]))
    print("  판정: 7큐빗 성립 O — 교착 인스턴스 존재")
    print("  대표: 결제 %d건 / e_best %.2f / 최적 %d건 / 단독 %d건 / 실행가능 %d"
          % (best["npay"], best["e_best"], best["k_opt"], best["single"], best["nfeas"]))
    print("  -> probe2 로 P0 측정 진행:")
    print("     qs_probe2_v3.py --csv %s --mode fixed_steps --ladder %d "
          "--max-qubits 8 --steps-points 3 --trials 60 --no-gap --out probe2_v3_7q.json"
          % (LEDGER, best["npay"]))
    verdict = "성립"
elif partial:
    b = max(partial, key=lambda r: r["nfeas"])
    print("  판정: 7큐빗 부분 성립 — 실행가능 조합은 있으나 교착(C)이 없다")
    print("  대표: 결제 %d건 / 실행가능 %d개 / 최적 %d건 = 단독 %d건"
          % (b["npay"], b["nfeas"], b["k_opt"], b["single"]))
    print("  -> 결제를 하나씩 봐도 같은 답이 나오므로 '순서를 정하는 문제'가 아니다.")
    print("     덱 사유: 7큐빗은 결제 %d건 규모이며 단독 처리와 묶음 처리의 최적해가")
    print("     일치해 조합 최적화 문제로 성립하지 않는다(실측 후보 %d개 전수)."
          % (b["npay"], len(cands)))
    verdict = "부분성립(교착 없음)"
else:
    print("  판정: 7큐빗 미성립 — 실행가능 조합이 1개 이하이거나 최적이 0건")
    verdict = "미성립"

json.dump(dict(target=TARGET, ledger=LEDGER, weights=list(WEIGHTS),
               n_candidates=len(cands), n_pass4=len(ok), n_pass_ABD=len(partial),
               qubit_values=sorted(byn), verdict=verdict,
               samples=[{k: v for k, v in r.items() if k != "inst"}
                        for r in cands[:20]]),
          open("q7_check_result.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
print("\n저장: q7_check_result.json")
print("=" * 70)