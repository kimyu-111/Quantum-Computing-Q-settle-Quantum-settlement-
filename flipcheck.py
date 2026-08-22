# FLIPCHECK_V1
import json
import numpy as np
import qs_core as C
import qs_bridge as B

r = json.load(open("shock_instance.json", encoding="utf-8"))
banks = list(r["banks"])
inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(banks), dict(r["meta"]))
W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
Qs, const, npay, n, _ = C.build_qubo(inst, W)
Q_step = B.to_step_convention(Qs)
Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
flips = np.asarray(flips, dtype=bool)

mask = 0
for q in range(n):
    if flips[q]:
        mask |= (1 << q)

print("큐빗 %d / 뒤집는 비트 %d개" % (n, int(flips.sum())))
print("flip 인덱스:", [q for q in range(n) if flips[q]])
print("flip 마스크(비트 q = 큐빗 q):", format(mask, "0%db" % n))
print("내가 역산한 값        : 001100011101001001")
print("일치 여부:", "일치" if format(mask, "0%db" % n) == "001100011101001001" else "★불일치")

# 왕복 검증: 게이지 최적 관측값 -> 결제 8비트
y = int("001100111110110110", 2)
x = y ^ mask
print("게이지 최적 001100111110110110 -> 결제 8비트 %s" % format(x & 0xFF, "08b"))