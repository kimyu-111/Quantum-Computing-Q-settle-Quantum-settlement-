# -*- coding: utf-8 -*-
"""eps_exact.py — 발사기 회로를 문자 그대로 재현하고, 그 회로 위에서 각도를 다시 찾는다.

★★★ 발사 금지 ★★★
이 스크립트는 규약 버그(자기수정 18)가 있던 시점의 회로를 재현하는 진단 도구다.
G1 게이트가 span 4737(eps0) / 5617(평시) 을 요구하는데, 이는 왜곡 규약의 값이다.
수정된 발사기는 1396.5 / 1548.5 를 쓰므로 여기서 나온 각도는 실기에 쓸 수 없다.
5차 실기의 정본 각도는 ionq_eps0_angles_v3.json 이다.
규약 버그를 어떻게 규명했는지의 기록으로만 보존한다.

게이트 (하나라도 실패하면 중단):
  G1  span 재현      — eps0 4737.0 / 평시 5617.0
  G2  ε=0 시뮬 대조  — 실측 1,000샷 counts 와 에너지점수·큐빗별 자화 일치
  G3  평시 교차 앵커 — 1차 클라우드 시뮬 성공률 3.55% 재현
  G4  최적 각도 재검증 — 빠른 모형의 승자를 qiskit 정확 계산으로 재확인

필요 파일: qs_core.py qs_bridge.py cloud2_ionq.py (qs_toy.py 없으면 스텁 생성)
"""
import json, os, sys, time
import numpy as np

if not os.path.exists("qs_toy.py"):
    open("qs_toy.py", "w", encoding="utf-8").write(
        "# stub for import only — cloud2_ionq.score() 전용, 본 스크립트는 미사용\n"
        "import numpy as np\n"
        "def qubo_energy(Q, x, const):\n"
        "    Q = np.asarray(Q, float); x = np.asarray(x, float)\n"
        "    return float(x @ Q @ x + const)\n")
    print("[준비] qs_toy.py 스텁 생성 (import 전용)")

import qs_core as C
import qs_bridge as B
import cloud2_ionq as CI
from qiskit.quantum_info import Statevector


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


C.slack_layout = slack_layout_fixed
W = (1.0, 0.0, 0.5)


def launcher_build(instance_file):
    """ionq_launch.py 61~113행을 문자 그대로 복제한다 (규약 수정 이전 판)."""
    r = json.load(open(instance_file, encoding="utf-8"))
    banks = list(r["banks"])
    inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                      dict(r["balances"]), set(banks), dict(r["meta"]))
    Qs, const, npay, n, _ = C.build_qubo(inst, W)
    ref = C.exact_reference(inst, W)
    Q_step = B.to_step_convention(Qs)
    Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
    h, J, off = CI.qubo_to_ising(Qg)          # ← 규약 버그 지점 (수정판은 upper_to_sym 을 거친다)
    span = CI.energy_span(h, J)
    flips = np.asarray(flips, dtype=bool)
    mask = 0
    for q in range(n):
        if flips[q]:
            mask |= (1 << q)
    return dict(inst=inst, ref=ref, npay=npay, n=n, Q_step=Q_step, const=const,
                Qg=Qg, constg=constg, flips=flips, mask=mask, h=h, J=J, span=span)


def problem_energy(ctx):
    import qs_ionq as I
    Qs, const, npay, n, _ = C.build_qubo(ctx["inst"], W)
    return I.qubo_diag(Qs, const, n)


def exact_probs_qiskit(ctx, a0, a1, thetas):
    qc = CI.build_qaoa(ctx["h"], ctx["J"], [a0 / max(ctx["span"], 1e-12)], [a1],
                       thetas=thetas)
    qc.remove_final_measurements()
    sv = Statevector.from_instruction(qc)
    return np.asarray(sv.probabilities())


def ising_diag(ctx):
    n = ctx["n"]; h = np.asarray(ctx["h"], float)
    Ju = np.triu(np.asarray(ctx["J"], float), 1)
    E = np.empty(1 << n)
    ar = np.arange(n)
    for s in range(0, 1 << n, 1 << 16):
        idx = np.arange(s, min(1 << n, s + (1 << 16)), dtype=np.int64)
        X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
        Z = 1.0 - 2.0 * X
        E[s:s + len(idx)] = Z @ h + np.einsum("si,ij,sj->s", Z, Ju, Z)
    return E


def rx_all(psi, n, phi):
    c, s = np.cos(phi / 2), -1j * np.sin(phi / 2)
    for q in range(n):
        psi = psi.reshape(-1, 2, 1 << q)
        a, b = psi[:, 0, :].copy(), psi[:, 1, :].copy()
        psi[:, 0, :] = c * a + s * b
        psi[:, 1, :] = s * a + c * b
    return psi.reshape(-1)


def fast_probs(Eis, n, a0, a1, span):
    psi = np.full(1 << n, 1 / np.sqrt(1 << n), dtype=np.complex128)
    psi = psi * np.exp(-1j * (a0 / max(span, 1e-12)) * Eis)
    psi = rx_all(psi, n, 2.0 * a1)
    return np.abs(psi) ** 2


def main():
    print("★ 이 스크립트는 왜곡 규약 진단 전용이며 실기 발사에 쓸 수 없다.")
    print("  5차 정본 각도: ionq_eps0_angles_v3.json")
    t0 = time.time()
    cx = launcher_build("shock_eps0.json")
    n, npay, mask = cx["n"], cx["npay"], cx["mask"]
    N = 1 << n
    E = problem_energy(cx)
    ref = cx["ref"]
    print("[구성] eps0: 큐빗 %d / e_best %.1f / span %.1f / flip %d개"
          % (n, ref["e_best"], cx["span"], int(cx["flips"].sum())))

    assert abs(cx["span"] - 4737.0) < 1.0, "G1 실패: span %.1f (기대 4737.0)" % cx["span"]
    print("G1 통과 — span 4737 재현 (왜곡 규약 확인)")

    Eis = ising_diag(cx)
    y = np.arange(N, dtype=np.int64)
    Eg_from_problem = E[y ^ mask]
    A = np.vstack([Eis, np.ones(N)]).T
    coef, *_ = np.linalg.lstsq(A, Eg_from_problem, rcond=None)
    residual = float(np.abs(A @ coef - Eg_from_problem).max())
    print("[진단] E_problem[y^mask] ≈ %.4f * E_ising + %.2f | 최대 잔차 %.3e"
          % (coef[0], coef[1], residual))

    pay = (y ^ mask) & ((1 << npay) - 1)
    Ab = ((pay[:, None] >> np.arange(npay)) & 1).astype(float)
    amts = np.array(cx["inst"].amounts[:npay], float)
    Av = Ab @ amts
    feas = np.ones(N, bool)
    for b in cx["inst"].banks:
        cb = np.array(C.bank_coeffs(cx["inst"], b), float)
        feas &= (Ab @ cb) <= cx["inst"].balances[b] + 1e-9
    ok = feas & (np.abs(Av - ref["best_settle"]) < 1e-9)

    th_pi2 = 2 * np.arcsin(np.sqrt(np.clip(np.full(n, 0.5), 0.10, 0.90)))
    aB = (-4.184074386693796, 0.5112542134666462)
    prQ = exact_probs_qiskit(cx, aB[0], aB[1], th_pi2)
    cnt = json.load(open("sim_counts.json"))
    hw = np.zeros(N)
    for k, v in cnt.items():
        hw[int(k, 2)] += int(v)
    tot = hw.sum(); hw /= tot
    Eg = E[y ^ mask]
    esM = (ref["e_rand"] - float(hw @ Eg)) / (ref["e_rand"] - ref["e_best"])
    esQ = (ref["e_rand"] - float(prQ @ Eg)) / (ref["e_rand"] - ref["e_best"])
    bits = ((y[:, None] >> np.arange(n)) & 1).astype(float)
    zM = 1 - 2 * (hw @ bits); zQ = 1 - 2 * (prQ @ bits)
    sig = np.sqrt(np.clip(1 - zM ** 2, 1e-9, None) / tot)
    chi = float((((zQ - zM) / sig) ** 2).mean())
    print("G2 — ES 모형 %.4f / 실측 %.4f (Δ %.4f) | 자화 chi2/%d = %.2f"
          % (esQ, esM, abs(esQ - esM), n, chi))
    assert abs(esQ - esM) <= 0.05 and chi <= 3.0, "G2 실패 — 재현 안 됨, 중단"
    print("G2 통과 — 발사기 회로 정확 재현 확인")

    cxA = launcher_build("shock_instance.json")
    assert abs(cxA["span"] - 5617.0) < 1.0, "G3-span 실패: %.1f" % cxA["span"]
    c0 = np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(cxA["Q_step"])),
                                 cxA["const"]), float)
    c0 = np.where(cxA["flips"], 1.0 - c0, c0)
    thA = 2 * np.arcsin(np.sqrt(np.clip(c0, 0.10, 0.90)))
    prA = exact_probs_qiskit(cxA, 3.37669275423134, -0.4014442990195523, thA)
    EA = problem_energy(cxA)
    yA = np.arange(1 << cxA["n"], dtype=np.int64)
    optA = np.abs(EA[yA ^ cxA["mask"]] - cxA["ref"]["e_best"]) < 1e-6
    sA = float(prA[optA].sum())
    print("G3 — 평시 성공확률 모형 %.4f / 실측 0.0355 (4000샷, ±0.006 허용)" % sA)
    assert abs(sA - 0.0355) <= 0.006, "G3 실패 — 평시 앵커 불일치"
    print("G3 통과 — 두 앵커 동시 재현. 왜곡 규약 확정.")

    rng = np.random.default_rng(0)
    for _ in range(5):
        ta0 = float(rng.uniform(-25, 25)); ta1 = float(rng.uniform(0.05, 1.5))
        d = np.abs(fast_probs(Eis, n, ta0, ta1, cx["span"]) -
                   exact_probs_qiskit(cx, ta0, ta1, th_pi2)).max()
        assert d < 1e-8, "빠른 모형 불일치 %.2e" % d
    print("[모형] 빠른 모형 = qiskit 정확 일치 (5점 대조, 오차 < 1e-8)")

    print("[탐색] 격자 41 x 31 ...")
    best = []
    for a0 in np.linspace(-30, 30, 41):
        if abs(a0) < 1e-9:
            continue
        for a1 in np.linspace(0.05, 1.55, 31):
            pr = fast_probs(Eis, n, a0, a1, cx["span"])
            best.append((float(pr @ ok), float(a0), float(a1)))
    best.sort(reverse=True)

    from scipy.optimize import minimize
    refined = []
    for pk, a0, a1 in best[:3]:
        res = minimize(lambda t: -float(fast_probs(Eis, n, t[0], t[1], cx["span"]) @ ok),
                       [a0, a1], method="COBYLA",
                       options={"maxiter": 80, "rhobeg": 0.4})
        refined.append((-res.fun, float(res.x[0]), float(res.x[1])))
    refined.sort(reverse=True)
    pk, a0, a1 = refined[0]

    prW = exact_probs_qiskit(cx, a0, a1, th_pi2)
    pkQ = float(prW @ ok)
    esW = (ref["e_rand"] - float(prW @ Eg)) / (ref["e_rand"] - ref["e_best"])
    assert abs(pkQ - pk) < 1e-8, "G4 실패"
    lo95 = pkQ - 1.96 * np.sqrt(pkQ * (1 - pkQ) / 1000)
    hi95 = pkQ + 1.96 * np.sqrt(pkQ * (1 - pkQ) / 1000)
    print("G4 통과 — 최적 각도 qiskit 재확인")
    print("\n[결과] a0=%.6f a1=%.6f" % (a0, a1))
    print("  결제조합 %.4f%% -> 1,000샷 기대 %.1f회 (95%% 구간 %d ~ %d회)"
          % (100 * pkQ, 1000 * pkQ, max(0, round(1000 * lo95)), round(1000 * hi95)))
    print("  에너지점수 예측 %.4f (시뮬 게이트 밴드: ±0.05)" % esW)
    print("  참고 — 이전 각도의 이 회로 값: 결제조합 %.4f%% (실기 0회의 원인)"
          % (100 * float(prQ @ ok)))
    print("\n★ 다시 강조: 이 각도는 왜곡 규약 회로용이다. 실기에 쓰지 말 것.")


if __name__ == "__main__":
    main()
