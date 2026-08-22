# -*- coding: utf-8 -*-
"""eps_local2.py — ε=0 인스턴스 로컬 검증·각도 탐색 (상태벡터 정확 확률)"""
import json, time
import numpy as np
import qs_core as C
import qs_ionq as I


def slack_fixed(inst):
    npay = len(inst.payments); n = npay; specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank); rhs = inst.balances[bank]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs)
        idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


C.slack_layout = slack_fixed
W = (1.0, 0.0, 0.5)
r = json.load(open("shock_eps0.json", encoding="utf-8"))
banks = list(r["banks"])
inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(banks), dict(r["meta"]))
Q, const, npay, n, _ = C.build_qubo(inst, W)
ref = C.exact_reference(inst, W)
diag = I.qubo_diag(Q, const, n)
N = 1 << n
opt_mask = np.abs(diag - ref["e_best"]) < 1e-6
deg = int(opt_mask.sum())

idx = np.arange(N, dtype=np.int64)
pay = idx & ((1 << npay) - 1)
amounts = np.array(inst.amounts[:npay], float)
Abits = ((pay[:, None] >> np.arange(npay)) & 1).astype(float)
Aval = Abits @ amounts
feas_pay = np.ones(N, bool)
for bank in banks:
    c = np.array(C.bank_coeffs(inst, bank), float)
    net = Abits @ c
    feas_pay &= (net <= inst.balances[bank] + 1e-9)
pay_ok = feas_pay & (np.abs(Aval - ref["best_settle"]) < 1e-9)

print("=" * 76)
print("ε=0 인스턴스 (L <= 0, 유동성 한 푼도 안 씀)")
print("=" * 76)
print("큐빗 %d (결제 %d + 슬랙 %d) | 최적 에너지 %.1f | 최적 상태 %d개"
      % (n, npay, n - npay, ref["e_best"], deg))
print("최적 처리금액 %.0f (audit %s) | 실행가능 결제조합 %d / 256"
      % (ref["best_settle"], r["audit"]["k_opt"], r["audit"]["n_feasible"]))
print("무작위 기준 — 전 비트 %.3e | 결제조합 %.4f%%"
      % (deg / N, 100 * r["audit"]["n_opt_combo"] / 256))
assert abs(ref["best_settle"] - r["audit"]["k_opt"]) < 1e-9
print("정답지 일치 확인\n")

lo, span = diag.min(), max(diag.max() - diag.min(), 1e-12)
dnorm = (diag - lo) / span


def exact_probs(angles, p, variant):
    obj, init, warm_eps, _ = I.VARIANTS[variant]
    warm = None
    if warm_eps is not None:
        c_star = C.relax_qubo(Q, const, n)
        warm = I.warm_state(c_star, warm_eps)
    psi = I.run_circuit(n, dnorm, angles[:p], angles[p:], warm=warm)
    pr = np.abs(psi) ** 2
    return float(pr[opt_mask].sum()), float(pr[pay_ok].sum()), float(pr[feas_pay].sum())


VAR = ["기본", "워름0.10", "워름+꼬리", "어닐링출발", "꼬리평균", "사다리"]
print("%-12s %2s %4s %12s %12s %10s" % ("변형", "p", "시드", "전비트", "결제조합", "실행가능"))
rows = []
for v in VAR:
    for p in (1, 2):
        for sd in range(6):
            res = I.solve_qaoa(inst, variant=v, p=p, seed=sd, budget=60,
                               shots=512, weights=W, ref=ref)
            a = np.array(res["angles"], float)
            sp, pk, fr = exact_probs(a, p, v)
            rows.append(dict(v=v, p=p, seed=sd, sp=sp, pay=pk, feas=fr,
                             es=res["energy_score"], angles=list(a)))
        b = max([d for d in rows if d["v"] == v and d["p"] == p], key=lambda d: d["pay"])
        print("%-12s %2d %4d %11.4f%% %11.4f%% %9.2f%%"
              % (v, p, b["seed"], 100 * b["sp"], 100 * b["pay"], 100 * b["feas"]))

rows.sort(key=lambda d: -d["pay"])
t = rows[0]
print("\n최고 (결제조합 기준): %s p=%d 시드 %d" % (t["v"], t["p"], t["seed"]))
print("  전 비트 %.4f%% (무작위의 %.0f배) | 결제조합 %.4f%% (무작위의 %.0f배) | 실행가능 %.2f%%"
      % (100 * t["sp"], t["sp"] / (deg / N),
         100 * t["pay"], t["pay"] / (r["audit"]["n_opt_combo"] / 256), 100 * t["feas"]))

json.dump({"rows": [{k: v for k, v in d.items()} for d in rows]},
          open("ionq_eps0_local.json", "w", encoding="utf-8"), ensure_ascii=False)
print("저장: ionq_eps0_local.json")
