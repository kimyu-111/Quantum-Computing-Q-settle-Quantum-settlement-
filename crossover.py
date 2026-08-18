# CROSSOVER_V2
# crossover.py — 교차점 재계산 (제출물용 정본)
#
# 왜 다시 만드나
#   기존 값(교차점 5,572건, T = 4.15e-6 x N^1.597)을 만든 코드가 저장소에 없다.
#   심사자가 재현할 수 없으므로 계산을 코드로 복원하고 가정을 전부 명시한다.
#
# ★ V2 에서 고친 것 — 예열 이상치 (2026-08-18)
#   V1 결과(crossover_result.json)는 지수 0.570 / R^2 0.178 이 나왔다.
#   원인은 <첫 MILP 호출이 라이브러리 로딩을 떠안는 것>이다.
#   기록: 결제 50건 0.360초 vs 100건 0.0098초 — 크기는 절반인데 37배 느리다.
#   그 한 점이 로그-로그 직선의 기울기를 끌어내려 지수를 1.61 -> 0.57 로,
#   R^2 를 0.963 -> 0.178 로 망가뜨렸다.
#
#   대응 두 가지를 <둘 다> 넣는다.
#     1) 측정 전에 버리는 실행(warm-up)을 한 번 돌려 로딩을 미리 끝낸다.
#     2) 적합에서 첫 점을 제외한다(--fit-skip). 예열이 완벽하지 않을 때의 보험.
#   전체 점으로 적합한 결과(fit_all)도 함께 저장해 비교할 수 있게 둔다.
#
#   ※ 이것은 측정 절차의 결함을 고친 것이지, 유리한 점을 골라낸 것이 아니다.
#     버리는 점이 무엇이고 왜 버렸는지가 출력과 JSON 에 전부 남는다.
#
# 무엇이 달라지나
#   "양자가 풀었다"의 정의를 하나로 두지 않고 세 가지로 놓고 각각 교차점을 낸다.
#     정의 A (낙관): 한 배치(S샷)를 한 번 쏘는 시간. 정답 여부를 따지지 않는다.
#     정의 B (엄격): 정확한 최적해를 한 번 얻기까지 = (1/p_opt) x 샷시간
#     정의 C (실무): 고전 어림법보다 나은 답을 한 번 얻기까지 = (1/p_greedy) x 샷시간
#   p_opt / p_greedy 는 probe 측정치에서 읽는다(--p-opt, --p-greedy 로 덮어쓸 수 있다).
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\crossover.py > .\crossover_log.txt 2>&1

import argparse, json, time, math, os
import numpy as np
import qs_core as C
import qs_classical as CL

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="ledger.csv")
ap.add_argument("--sizes", default="50,100,200,400,800,1600",
                help="측정할 결제 건수(쉼표)")
ap.add_argument("--shot-us", type=float, default=8000.0,
                help="양자 1샷 소요 시간(마이크로초). 기본 8ms = 중성원자 통상값")
ap.add_argument("--batch-shots", type=int, default=500,
                help="정의 A 에서 한 배치의 샷 수")
ap.add_argument("--p-opt", type=float, default=0.003,
                help="정확한 최적해 도달 확률 (probe 실측 0.3~2%)")
ap.add_argument("--p-greedy", type=float, default=0.10,
                help="고전 어림법 이상 확률 (probe 실측 하한 8~13%)")
ap.add_argument("--milp-cap", type=float, default=120.0,
                help="MILP 한 건에 이 초를 넘기면 더 큰 크기는 건너뛴다")
ap.add_argument("--no-warmup", action="store_true",
                help="예열 실행을 끈다 (V1 동작 재현용)")
ap.add_argument("--fit-skip", type=int, default=1,
                help="적합에서 앞의 몇 점을 뺄 것인가. 0 이면 전부 쓴다")
ap.add_argument("--out", default="crossover_result_v2.json")
args = ap.parse_args()

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

print("=" * 72)
print("[1] 고전 시간 실측 — 결제 건수별 MILP 소요")
import qs_data as D
df = D.load_csv(args.csv)
sizes = [int(s) for s in args.sizes.split(",")]
print("  원장 %s | 거래 %d건 | 측정 크기 %s" % (args.csv, len(df), sizes))

try:
    insts = D.growing_instances(df, sizes=tuple(sizes), alpha=0.25, seed=0)
except Exception as e:
    print("  growing_instances 실패:", safe(repr(e))[:160]); raise

# ★ 예열 — 첫 MILP 호출이 scipy/HiGHS 로딩을 떠안아 이상치가 되는 것을 막는다.
#   결과는 버린다. 걸린 시간만 기록해 둔다 (이 값이 곧 로딩 비용이다).
warm_s = None
if not args.no_warmup:
    warm_inst = insts[0]
    t0 = time.perf_counter()
    C.milp_best_settle(warm_inst)
    warm_s = time.perf_counter() - t0
    print("  예열 실행 %.3f초 (결제 %d건, 결과는 버린다 — 이만큼이 로딩 비용)"
          % (warm_s, len(warm_inst.payments)))
else:
    print("  예열 없음 (--no-warmup) — 첫 점이 이상치가 될 수 있다")

rows = []
for inst in insts:
    npay = len(inst.payments)
    t0 = time.perf_counter()
    truth = C.milp_best_settle(inst)
    dt = time.perf_counter() - t0
    if not truth:
        print("  결제 %5d : MILP 해 없음, 건너뜀" % npay); continue
    g, _ = CL.greedy(inst, "value")
    gv = C.raw_objectives(inst, g)["settle"]
    rows.append(dict(npay=npay, n_banks=len(inst.banks), t_milp=dt,
                     truth=float(truth), greedy=float(gv),
                     hardness=1.0 - gv / max(truth, 1e-9)))
    print("  결제 %5d : MILP %8.3f초 | 최적 %.1f | 탐욕 %.1f | 난이도 %.3f"
          % (npay, dt, truth, gv, rows[-1]["hardness"]))
    if dt > args.milp_cap:
        print("  -> %.0f초 초과, 더 큰 크기 중단" % args.milp_cap); break

if len(rows) < 3:
    print("FAIL: 측정점 %d개 (3개 이상 필요)" % len(rows)); raise SystemExit(1)

def power_fit(rs):
    """로그-로그 직선 적합. T(N) = a x N^b 와 R^2 를 돌려준다."""
    N = np.array([r["npay"] for r in rs], float)
    T = np.array([r["t_milp"] for r in rs], float)
    b, loga = np.polyfit(np.log(N), np.log(T), 1)
    a = math.exp(loga)
    pred = a * N ** b
    r2 = 1 - float(((np.log(T) - np.log(pred)) ** 2).sum()
                   / max(((np.log(T) - np.log(T).mean()) ** 2).sum(), 1e-15))
    return dict(a=a, b=b, r2=r2, form="T = a x N^b", n_points=len(rs),
                npay_used=[int(r["npay"]) for r in rs])


skip = max(0, min(args.fit_skip, len(rows) - 3))     # 최소 3점은 남긴다
if skip != args.fit_skip:
    print("  [주의] --fit-skip %d 은 점이 모자라 %d 로 줄였다"
          % (args.fit_skip, skip))
fit_all = power_fit(rows)
fit = power_fit(rows[skip:]) if skip else fit_all
a, b, r2 = fit["a"], fit["b"], fit["r2"]

print()
print("  적합(사용): T(N) = %.3e x N^%.3f   (R^2 %.4f, 점 %d개 %s)"
      % (a, b, r2, fit["n_points"], fit["npay_used"]))
if skip:
    print("  적합(전체): T(N) = %.3e x N^%.3f   (R^2 %.4f, 점 %d개)"
          % (fit_all["a"], fit_all["b"], fit_all["r2"], fit_all["n_points"]))
    print("  -> 앞 %d점을 뺐다. 뺀 점: %s"
          % (skip, [(int(r["npay"]), round(r["t_milp"], 4)) for r in rows[:skip]]))
print("  참고: 기존 문서값 4.15e-06 x N^1.597 / 부록 8-2 기록 4.25e-06 x N^1.610")
if r2 < 0.9:
    print("  ★R^2 가 0.9 미만이다. 이 교차점은 신뢰 구간이 넓다 —"
          " 측정을 늘리거나 이상치를 확인할 것")

print("=" * 72)
print("[2] 양자 시간 — 정의 3종")
shot = args.shot_us * 1e-6
defs = [("A 낙관: 배치 1회(%d샷)" % args.batch_shots, args.batch_shots * shot,
         "정답 여부를 따지지 않는다. 하드웨어 사양만 반영"),
        ("B 엄격: 최적해 1회 도달", (1.0 / max(args.p_opt, 1e-12)) * shot,
         "성공확률 p_opt=%.4f 실측 반영" % args.p_opt),
        ("C 실무: 어림법 초과 1회", (1.0 / max(args.p_greedy, 1e-12)) * shot,
         "p_greedy=%.4f 실측 반영" % args.p_greedy)]
for nm, tq, note in defs:
    print("  %-26s %10.3f초   (%s)" % (nm, tq, note))

print("=" * 72)
print("[3] 교차점 — 고전 시간이 양자 시간을 넘어서는 결제 건수")
out = []
for nm, tq, note in defs:
    Ncross = (tq / a) ** (1.0 / b)
    out.append(dict(definition=nm, t_quantum=tq, n_crossover=Ncross, note=note))
    print("  %-26s 교차점 %12s건" % (nm, format(int(round(Ncross)), ",")))

print()
print("  민감도: 샷 시간을 바꾸면")
for us in (1000.0, 4000.0, 8000.0, 20000.0):
    s = us * 1e-6
    line = []
    for nm, _, _ in defs:
        mult = (args.batch_shots if nm.startswith("A")
                else 1.0 / args.p_opt if nm.startswith("B") else 1.0 / args.p_greedy)
        line.append("%s=%s" % (nm[0], format(int(round(((mult * s) / a) ** (1.0 / b))), ",")))
    print("    샷 %6.1fms -> %s" % (us / 1000.0, " | ".join(line)))

json.dump(dict(csv=args.csv, rows=rows,
               fit=fit, fit_all_points=fit_all,
               warmup_seconds=warm_s, fit_skip=skip,
               shot_seconds=shot, batch_shots=args.batch_shots,
               p_opt=args.p_opt, p_greedy=args.p_greedy,
               crossovers=out),
          open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print()
print("저장:", args.out)
print("=" * 72)
print("해석 주의")
print("  · 정의 A 는 '기계가 한 번 도는 시간'일 뿐 문제를 푼 시간이 아니다.")
print("  · 정의 B 가 MILP 와 같은 잣대(정확한 최적)로 비교한 값이다.")
print("  · 정의 C 는 '실무에서 쓸 만한 답'을 기준으로 한 값이다.")
print("  · 샷 시간은 플랫폼·대기열에 따라 달라지므로 민감도 표를 함께 볼 것.")
print("=" * 72)