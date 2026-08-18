import time
from braket.circuits import Circuit
from braket.devices import LocalSimulator
sim = LocalSimulator("braket_sv")

def circ(n, p=2):
    c = Circuit()
    for q in range(n):
        c.h(q)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = pairs[:int(len(pairs) * 0.45)]        # 우리 문제와 비슷한 빽빽함
    for _ in range(p):
        for i, j in pairs:
            c.zz(i, j, 0.3)
        for q in range(n):
            c.rz(q, 0.2)
            c.rx(q, 0.4)
    return c

sim.run(circ(8), shots=100).result()               # 워밍업
print(f"{'큐빗':>4}{'회로1번':>10}{'시드20개 실험 전체':>20}")
for n in [7, 12, 15, 18, 20, 22]:
    t0 = time.time()
    sim.run(circ(n), shots=1000).result()
    dt = time.time() - t0
    print(f"{n:>4}{dt:>9.3f}초{dt*8400/60:>17.0f}분")   # 변형7 × 시드20 × 60회