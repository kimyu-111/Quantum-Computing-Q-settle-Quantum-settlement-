# -*- coding: utf-8 -*-
"""_ctx.py — 공통 문맥 로더 (규약 수정 포함)

fix=True  : 수정 규약 (평시 span 1548.5) — 4~7차 실기가 쓴 것
fix=False : 왜곡 규약 (평시 span 5617.0) — 1~3차 실기 재현용, 발사 금지

다른 분석 스크립트가 이 파일을 import 한다.
"""
import json
import numpy as np
import qs_core as C, qs_bridge as B, qs_ionq as I, cloud2_ionq as CI
from qiskit.quantum_info import Statevector


def sf(inst):
    npay = len(inst.payments); n = npay; specs = []
    for b in inst.banks:
        c = C.bank_coeffs(inst, b); rhs = inst.balances[b]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs); idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((b, c, sw, idxs, sum(sw)))
    return specs, npay, n


C.slack_layout = sf
W = (1.0, 0.0, 0.5)


def ctx(f, fix=True):
    r = json.load(open(f, encoding="utf-8")); banks = list(r["banks"])
    inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                      dict(r["balances"]), set(banks), dict(r["meta"]))
    Qs, const, npay, n, _ = C.build_qubo(inst, W); ref = C.exact_reference(inst, W)
    Q_step = B.to_step_convention(Qs)
    Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
    Qin = C.upper_to_sym(B._step_to_upper(Qg)) if fix else Qg
    h, J, off = CI.qubo_to_ising(Qin); span = CI.energy_span(h, J)
    mask = 0
    for q in range(n):
        if flips[q]:
            mask |= (1 << q)
    E = I.qubo_diag(Qs, const, n)
    c0 = np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_step)), const), float)
    c0 = np.where(flips, 1.0 - c0, c0)
    thW = 2 * np.arcsin(np.sqrt(np.clip(c0, 0.10, 0.90)))
    thN = 2 * np.arcsin(np.sqrt(np.clip(np.full(n, 0.5), 0.10, 0.90)))
    N = 1 << n; y = np.arange(N, dtype=np.int64)
    pay = (y ^ mask) & ((1 << npay) - 1)
    Ab = ((pay[:, None] >> np.arange(npay)) & 1).astype(float)
    amts = np.array(inst.amounts[:npay], float); Av = Ab @ amts
    feas = np.ones(N, bool)
    for b in inst.banks:
        cb = np.array(C.bank_coeffs(inst, b), float); feas &= (Ab @ cb) <= inst.balances[b] + 1e-9
    ok = feas & (np.abs(Av - ref["best_settle"]) < 1e-9)
    opt = np.abs(E[y ^ mask] - ref["e_best"]) < 1e-6
    ar = np.arange(n); X = ((y[:, None] >> ar) & 1).astype(float); Z = 1 - 2 * X
    Eis = Z @ h + np.einsum("si,ij,sj->s", Z, np.triu(J, 1), Z)
    return dict(h=h, J=J, span=span, thW=thW, thN=thN, n=n, ok=ok, opt=opt, feas=feas, ref=ref,
                mask=mask, E=E, y=y, Eis=Eis, Eg=E[y ^ mask], npay=npay)


def fastp(cx, a0, a1, th, warm):
    n = cx["n"]; psi = np.array([1.0 + 0j])
    for q in range(n):
        amp = np.array([np.cos(th[q] / 2), np.sin(th[q] / 2)], dtype=np.complex128)
        psi = np.kron(amp, psi)
    psi = psi * np.exp(-1j * (a0 / max(cx["span"], 1e-12)) * cx["Eis"])
    if warm:
        psi = I.apply_warm_mixer(psi, n, a1, th)
    else:
        c, s = np.cos(a1), -1j * np.sin(a1)
        for q in range(n):
            p = psi.reshape(-1, 2, 1 << q); a, b = p[:, 0, :].copy(), p[:, 1, :].copy()
            p[:, 0, :] = c * a + s * b; p[:, 1, :] = s * a + c * b; psi = p.reshape(-1)
    return np.abs(psi) ** 2


def qp(cx, a0, a1, th):
    qc = CI.build_qaoa(cx["h"], cx["J"], [a0 / max(cx["span"], 1e-12)], [a1], thetas=th)
    qc.remove_final_measurements()
    return np.asarray(Statevector.from_instruction(qc).probabilities())


def band(p, shots=1000):
    s = np.sqrt(p * (1 - p) / shots)
    return max(0, int(round(shots * (p - 1.96 * s)))), int(round(shots * (p + 1.96 * s)))


def esc(cx, pr):
    return (cx["ref"]["e_rand"] - float(pr @ cx["Eg"])) / (cx["ref"]["e_rand"] - cx["ref"]["e_best"])
