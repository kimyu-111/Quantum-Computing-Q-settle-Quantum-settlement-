# -*- coding: utf-8 -*-
"""IonQ 실기 counts 재채점 — ionq_launch.py 의 경로를 그대로 밟는다.
   1) slack_layout 패치  2) to_step_convention  3) gauge_transform 의 flips
   4) 비트열은 오른쪽이 큐빗0 (Qiskit)  5) decode 후 qs_core 로 금액 채점
   확정 수치(45회 / 193회, 26.60% / 19.30%)와 대조해 규약이 맞는지 먼저 검증한다.
"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import qs_core as C
import qs_bridge as B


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


def prep(inst_path):
    r = json.load(open(inst_path, encoding="utf-8"))
    inst = C.Instance(list(r["banks"]), [tuple(p) for p in r["payments"]],
                      dict(r["balances"]), set(r["banks"]), dict(r["meta"]))
    W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
    Q, const, npay, n, specs = C.build_qubo(inst, W)
    Qs = C.upper_to_sym(Q) if Q.shape[0] == n and not np.allclose(Q, Q.T) else Q
    Q_step = B.to_step_convention(Qs)
    Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
    flips = np.asarray(flips, dtype=bool)
    ref = C.exact_reference(inst, W)
    return dict(inst=inst, n=n, npay=npay, flips=flips, W=W,
                best=float(ref["best_settle"]), e_best=float(ref["e_best"]),
                all_removed=meta.get("all_removed"))


def score(counts_path, P):
    n, npay, flips = P["n"], P["npay"], P["flips"]
    counts = json.load(open(counts_path, encoding="utf-8"))
    shots = sum(counts.values())
    # 최적 결제 조합 집합 (금액 기준)
    best = P["best"]
    rows = []
    for bs, c in counts.items():
        b = bs.replace(" ", "")
        idx = int(b, 2)
        gbits = np.array([(idx >> i) & 1 for i in range(n)], dtype=int)  # 오른쪽이 큐빗0
        x = np.where(flips, 1 - gbits, gbits)                            # 게이지 해제
        o = C.raw_objectives(P["inst"], x[:npay])
        rows.append((float(o["settle"]), C.feasible(P["inst"], x[:npay]), int(c),
                     tuple(x[:npay].tolist())))
    return shots, rows, best


if __name__ == "__main__":
    for cp, ip, tag, expect in [
        ("ionq_qpu_counts_01a0134b.json", "shock_instance.json", "1차 평시 18q", (45, 266)),
        ("ionq_qpu_counts_01a0144c.json", "shock_stress70.json", "2차 장애 20q", (0, 193)),
    ]:
        P = prep(ip)
        shots, rows, best = score(cp, P)
        opt_shots = sum(c for s, f, c, _ in rows if abs(s - best) < 1e-9 and f)
        opt_any = sum(c for s, f, c, _ in rows if abs(s - best) < 1e-9)
        feas = sum(c for s, f, c, _ in rows if f)
        print(f"### {tag} | 게이지 flip {int(P['flips'].sum())}개 / 잔여제거 {P['all_removed']}")
        print(f"    샷 {shots} | 고유 {len(rows)} | 최적 금액 {best:.1f} (e_best {P['e_best']:.1f})")
        print(f"    최적 금액 도달(합법) {opt_shots}샷 = {opt_shots/shots:.2%}"
              f" | 합법 무관 {opt_any}샷 | 실행가능 {feas}샷 = {feas/shots:.2%}")
        print(f"    기대값(확정 수치): 전비트 {expect[0]}회 / 결제조합 {expect[1]}회")
        print()
