# IONQ_SHOCK_EXP_V1
# ionq_shock_exp.py — 교착 인스턴스 IonQ 시뮬 실험 (크레딧 0)
#
# 실험 A. 변형 비교      : 어느 QAOA 설정이 교착 문제에서 이기는가 (8/19 실기 설정 결정)
# 실험 B. 걸음 사다리    : p=1..4 에서 성능이 오르는가 (진단의 양방향 예측력 검증)
# 실험 C. 잡음 축소계수 L: 파스칼에서 잡은 "실기 = (1-L) 무잡음 + L 균일" 이 이온에서도 성립하는가
#
# 규약 주의:
#   qs_ionq.solve_qaoa 는 인스턴스 객체를 받아 내부에서 C.build_qubo 를 부른다 -> 변환 불필요
#   cloud2_ionq(실기) 에 넣을 때만 B.to_step_convention 경유 (이 스크립트는 실기 미사용)
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_shock_exp.py > .\ionq_shock_log.txt 2>&1
#   (빠르게만 보려면  --quick)

import argparse, json, math, time, sys
import numpy as np
import qs_core as C
import qs_ionq as I
def _slack_fixed(inst):
    npay = len(inst.payments); n = npay; specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank); rhs = inst.balances[bank]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs)
        idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n
C.slack_layout = _slack_fixed
ap = argparse.ArgumentParser()
ap.add_argument("--instance", default="shock_instance.json")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--shots", type=int, default=2000)
ap.add_argument("--budget", type=int, default=60)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default="ionq_shock_result.json")
args = ap.parse_args()
if args.quick:
    args.seeds, args.shots, args.budget = 3, 800, 40

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

# ---------- 인스턴스 ----------
raw = json.load(open(args.instance, encoding="utf-8"))
banks = list(raw["banks"])
inst = C.Instance(banks, [tuple(p) for p in raw["payments"]],
                  dict(raw["balances"]), set(banks), dict(raw["meta"]))
W = tuple(raw.get("weights", (1.0, 0.0, 0.5)))
aud = raw.get("audit", {})

Q, const, npay, n, _ = C.build_qubo(inst, W)
ref = C.exact_reference(inst, W)
print("=" * 72)
print("인스턴스: %s | 은행 %d | 결제 %d | 큐빗 %d | weights %s"
      % (args.instance, len(banks), npay, n, W))
print("정답지: e_best=%s e_rand=%.2f best_settle=%s | audit e_best=%s"
      % (ref.get("e_best"), ref["e_rand"], ref.get("best_settle"), aud.get("e_best")))
if ref.get("e_best") is not None and aud.get("e_best") is not None:
    ok = abs(ref["e_best"] - float(aud["e_best"])) < 1e-6
    print("정답지 대조: %s" % ("일치 OK" if ok else "★불일치 - 중단 권고"))
    if not ok:
        sys.exit(1)

diag = I.qubo_diag(Q, const, n)
E_BEST, E_RAND = float(diag.min()), float(ref["e_rand"])
opt_states = set(np.where(diag < E_BEST + 1e-6)[0].tolist())
print("전수 최소 %.3f | 축퇴 %d | 무작위 평균 %.2f" % (E_BEST, len(opt_states), E_RAND))
print("=" * 72)

rows = []

def run(variant, p, seed, tag):
    t0 = time.perf_counter()
    try:
        sc = I.solve_qaoa(inst, variant=variant, p=p, seed=seed,
                          budget=args.budget, shots=args.shots,
                          weights=W, ref=ref)
    except Exception as e:
        print("  %-10s p=%d seed=%d -> %s" % (variant, p, seed, safe(repr(e))[:110]))
        return None
    sc.update(exp=tag, p=p, wall=round(time.perf_counter() - t0, 2))
    rows.append(sc)
    print("  %-10s p=%d seed=%d | 에너지점수 %7s | 가용률 %5s | 금액비(수선전) %5s | %.1fs"
          % (variant, p, seed, sc.get("energy_score"), sc.get("feas_rate"),
             sc.get("value_ratio_raw"), sc["wall"]))
    return sc

# ---------- 실험 A: 변형 비교 ----------
print("[실험 A] 변형 비교 (p=2, 시드 %d개)  — 목적: 8/19 실기 설정 결정" % args.seeds)
VARIANTS = ["기본", "워름0.10", "워름스타트", "꼬리평균", "워름+꼬리", "어닐링출발"]
if args.quick:
    VARIANTS = ["기본", "워름0.10", "꼬리평균"]
for v in VARIANTS:
    for s in range(args.seeds):
        run(v, 2, s, "A")
print()

def med(tag, v=None, p=None):
    xs = [r["energy_score"] for r in rows
          if r["exp"] == tag and (v is None or r["variant"] == v)
          and (p is None or r["p"] == p) and r.get("energy_score") is not None]
    return float(np.median(xs)) if xs else None

print("  [A 요약] 변형별 에너지점수 중앙값 (높을수록 좋음, 0=찍기)")
ranking = sorted(((med("A", v=v), v) for v in VARIANTS if med("A", v=v) is not None), reverse=True)
for sc, v in ranking:
    print("    %-10s %.4f" % (v, sc))
best_variant = ranking[0][1] if ranking else "기본"
print("  -> 8/19 실기 후보: %s" % best_variant)
print()

# ---------- 실험 B: 걸음 사다리 ----------
print("[실험 B] 깊이 사다리 (%s, p=1..4) — 목적: 정체 구간과 다른 반응이 나오는가" % best_variant)
for p in ([1, 2, 3] if args.quick else [1, 2, 3, 4]):
    for s in range(args.seeds):
        run(best_variant, p, s, "B")
print("  [B 요약] p별 에너지점수 중앙값")
prev = None
for p in ([1, 2, 3] if args.quick else [1, 2, 3, 4]):
    m = med("B", p=p)
    if m is None:
        continue
    arrow = "" if prev is None else ("  상승" if m > prev + 1e-6 else "  정체/하락")
    print("    p=%d  %.4f%s" % (p, m, arrow))
    prev = m
print()

# ---------- 실험 C: 잡음 축소계수 L ----------
print("[실험 C] 잡음 축소계수 L — 목적: 파스칼 실측(L 0.15~0.45)이 다른 하드웨어에서도 성립하는가")
print("  모형: p_잡음 = (1-L) p_무잡음 + L x 균일")

def counts_from_psi(psi, shots, rng, depol):
    """상태벡터 -> 측정. depol 만큼 균일분포와 섞어 잡음 채널을 흉내낸다."""
    pr = np.abs(psi) ** 2
    pr = pr / pr.sum()
    if depol > 0:
        pr = (1 - depol) * pr + depol / len(pr)
    idx = rng.choice(len(pr), size=shots, p=pr)
    u, c = np.unique(idx, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}

def marg(counts, n):
    tot = sum(counts.values())
    m = np.zeros(n)
    for s, v in counts.items():
        for k in range(n):
            if (s >> k) & 1:
                m[k] += v
    return m / tot

# 최적 각도로 상태 하나 만든 뒤, 잡음 세기를 바꿔가며 L 을 회수할 수 있는지 검증
sc = run(best_variant, 2, 0, "C_base")
if sc is not None:
    ang = np.array(sc["angles"], dtype=float)
    lo, span = diag.min(), max(diag.max() - diag.min(), 1e-12)
    dnorm = (diag - lo) / span
    warm = None
    if I.VARIANTS[best_variant][2] is not None:
        warm = I.warm_state(C.relax_qubo(Q, const), I.VARIANTS[best_variant][2])
    psi = I.run_circuit(n, dnorm, ang[:2], ang[2:], warm=warm)
    rng = np.random.default_rng(0)
    base = counts_from_psi(psi, 20000, rng, 0.0)
    m0 = marg(base, n)
    print("  주입 L | 회수 L(주변확률 회귀) | R^2 | 성공확률 | 유효상태수")
    crow = []
    for L in (0.0, 0.1, 0.2, 0.3, 0.5):
        cN = counts_from_psi(psi, 20000, rng, L)
        m1 = marg(cN, n)
        x, y = m0 - 0.5, m1 - 0.5
        slope = float((x @ y) / (x @ x)) if float(x @ x) > 1e-12 else float("nan")
        r2 = 1 - float(((y - slope * x) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-15))
        tot = sum(cN.values())
        succ = sum(v for s, v in cN.items() if s in opt_states) / tot
        H = -sum((v / tot) * math.log2(v / tot) for v in cN.values())
        print("   %5.2f | %18.3f | %.3f | %8.4f | %.0f" % (L, 1 - slope, r2, succ, 2 ** H))
        crow.append(dict(L_in=L, L_out=1 - slope, r2=r2, succ=succ, eff_states=2 ** H))
    rows.append(dict(exp="C_sweep", data=crow))
print()

json.dump(dict(instance=args.instance, n=n, npay=npay, weights=list(W),
               e_best=E_BEST, e_rand=E_RAND, degeneracy=len(opt_states),
               best_variant=best_variant, rows=rows),
          open(args.out, "w"), indent=1, default=str)
print("=" * 72)
print("saved", args.out)
print("=" * 72)