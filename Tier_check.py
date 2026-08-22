# TIER_CHECK_V1
# tier_check.py — 근사 기준별 도달률 (qs_probe2_v3 의 cum[q] 정의를 그대로 옮김)
#
# 왜 필요한가
#   성공확률(정확한 최적 도달)만 보면 0 이 나오는 인스턴스가 있다.
#   그런데 같은 실행에서 최적 금액에는 매번 도달한다(수선기 경유).
#   그 사이를 재는 것이 근사 기준이다. 23큐빗에서 0.99% -> 54.4% 로 55배 벌어졌다.
#
# 정의 (qs_probe2_v3.py shortfall_profile 과 동일)
#   cum[q] = P( 규칙을 지킨 상태 & 처리금액 >= 최적금액 - q )
#   q=0 이 성공확률, q=1 이 "1단위 이내", q=3 이 "3단위 이내"
#
# 새 계산은 하지 않는다. 기존 함수만 부른다.
#   qs_core.build_qubo / relax_qubo / feasible / raw_objectives
#   qs_ionq.qubo_diag / warm_state / run_circuit / VARIANTS
#
# 실행
#   python -X utf8 -u tier_check.py --instance shock_stress70.json \
#          --angles ionq_stress_local.json --variant 워름+꼬리

import argparse, json
import numpy as np
import qs_core as C
import qs_ionq as I


def slack_layout_fixed(inst):
    """qsrun / gridlock_scan 과 동일한 슬랙 패치. 인스턴스 재구성 조건을 맞춘다."""
    npay = len(inst.payments); n = npay; specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank); rhs = inst.balances[bank]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs)
        idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


C.slack_layout = slack_layout_fixed

ap = argparse.ArgumentParser()
ap.add_argument("--instance", default="shock_stress70.json")
ap.add_argument("--angles", default="ionq_stress_local.json")
ap.add_argument("--variant", default=None, help="생략하면 저장된 best_variant")
ap.add_argument("--p", type=int, default=2)
ap.add_argument("--qmax", type=int, default=5)
ap.add_argument("--out", default="tier_result.json")
args = ap.parse_args()

r = json.load(open(args.instance, encoding="utf-8"))
inst = C.Instance(list(r["banks"]), [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(r["banks"]), dict(r["meta"]))
W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
Q, const, npay, n, _ = C.build_qubo(inst, W)
ref = C.exact_reference(inst, W)
best_settle = float(ref["best_settle"])

print("=" * 70)
print("인스턴스 %s | 큐빗 %d (결제 %d + 슬랙 %d) | 최적 금액 %.1f"
      % (args.instance, n, npay, n - npay, best_settle))

# ---- 각도 ----
ab = json.load(open(args.angles, encoding="utf-8"))
variant = args.variant or ab.get("best_variant")
cand = [x for x in ab["rows"]
        if isinstance(x, dict) and x.get("variant") == variant
        and x.get("p") == args.p and x.get("angles")
        and x.get("energy_score") is not None]
if not cand:
    raise SystemExit("★ %s p=%d 각도를 %s 에서 못 찾음" % (variant, args.p, args.angles))
row = max(cand, key=lambda x: x["energy_score"])
ang = np.asarray(row["angles"], float)
print("각도: 변형 %s / p=%d / 시드 %s / 에너지점수 %.4f"
      % (variant, args.p, row.get("seed"), row["energy_score"]))

# ---- 상태벡터 재구성 (qs_ionq.solve_qaoa 와 같은 경로) ----
diag = I.qubo_diag(Q, const, n)
lo, span = diag.min(), max(diag.max() - diag.min(), 1e-12)
dnorm = (diag - lo) / span
eps = I.VARIANTS[variant][2]
warm = I.warm_state(C.relax_qubo(Q, const), eps) if eps is not None else None
psi = I.run_circuit(n, dnorm, ang[:args.p], ang[args.p:], warm=warm)
probs = np.abs(psi) ** 2
probs /= probs.sum()

# ---- 결제 비트 조합별 (실행가능, 처리금액) 표 : 2^npay 개만 계산 ----
pat = np.arange(1 << npay)
feas_p = np.zeros(1 << npay, bool)
settle_p = np.zeros(1 << npay)
for m in range(1 << npay):
    bits = [(m >> k) & 1 for k in range(npay)]
    full = bits + [0] * (n - npay)          # 슬랙은 금액·실행가능에 영향 없음
    feas_p[m] = C.feasible(inst, full)
    settle_p[m] = C.raw_objectives(inst, full)["settle"]

# ---- 2^n 상태를 결제 패턴으로 접어서 질량 합산 ----
states = np.arange(1 << n, dtype=np.int64)
pidx = states & ((1 << npay) - 1)           # 큐빗 0..npay-1 = 결제 (LSB)
fs = np.where(feas_p[pidx], settle_p[pidx], -1.0)
feas_mask = fs >= 0

print("=" * 70)
print("가용 질량(규칙 준수) %.4f" % probs[feas_mask].sum())
print()
print(" 기준                     도달률      최적 대비")
out = {}
for q in range(args.qmax + 1):
    m = probs[feas_mask & (fs >= best_settle - q - 1e-9)].sum()
    out[q] = float(m)
    label = "정확한 최적" if q == 0 else "%d단위 이내" % q
    print("  %-22s %8.4f%%   %s" % (label, m * 100,
          "-" if q == 0 else ("%.0f배" % (m / out[0]) if out[0] > 1e-12 else "0에서 상승")))
print("  %-22s %8.4f%%" % ("실행가능(규칙 준수)", probs[feas_mask].sum() * 100))

json.dump(dict(instance=args.instance, qubits=n, npay=npay,
               best_settle=best_settle, variant=variant, p=args.p,
               seed=row.get("seed"), energy_score=row["energy_score"],
               feasible_mass=float(probs[feas_mask].sum()),
               cum={str(k): v for k, v in out.items()}),
          open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n저장: %s" % args.out)
print("=" * 70)