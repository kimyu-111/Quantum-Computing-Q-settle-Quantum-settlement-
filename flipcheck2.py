# FLIPCHECK2_V1
import json
import numpy as np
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

r = json.load(open("shock_stress70.json", encoding="utf-8"))
banks = list(r["banks"])
inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(banks), dict(r["meta"]))
W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
Qs, const, npay, n, _ = C.build_qubo(inst, W)
ref = C.exact_reference(inst, W)
print("큐빗 %d (결제 %d + 슬랙 %d) / e_best %.1f (audit %s)"
      % (n, npay, n - npay, ref["e_best"], r["audit"]["e_best"]))

Q_step = B.to_step_convention(Qs)
Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
flips = np.asarray(flips, dtype=bool)

mask = 0
for q in range(n):
    if flips[q]:
        mask |= (1 << q)

print("뒤집는 비트 %d개 (발사 로그: 10개)" % int(flips.sum()))
print("flip 인덱스:", [q for q in range(n) if flips[q]])
print("코드가 준 마스크 : %s" % format(mask, "0%db" % n))
print("내가 역산한 마스크: 00011111100000011101")
print("일치 여부:", "일치" if format(mask, "0%db" % n) == "00011111100000011101" else "★불일치")