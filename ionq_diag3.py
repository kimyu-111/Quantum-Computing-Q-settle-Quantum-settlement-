# IONQ_DIAG3_V1
# ionq_diag3.py — 지원 게이트를 BackendV2 방식으로 조회하고, 통과하는 basis 를 찾는다.
#
# 확정된 사실
#   · build_qaoa 는 rzz 를 쓴다
#   · cloud2_ionq 는 basis_gates=["rz","ry","rx","rxx"] 로 변환한다
#   · native 는 ry 를 거부(IonQGateError), qis 는 rxx 때문에 400 으로 추정
#   · qiskit-ionq 1.1.1 = Qiskit 2.x -> backend.configuration() 없음. operation_names 로 조회
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_diag3.py > .\ionq_diag3_log.txt 2>&1

import os, sys
import numpy as np
from qiskit import QuantumCircuit, transpile

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

key = os.environ.get("IONQ_API_KEY")
if not key:
    print("FAIL: IONQ_API_KEY 필요"); sys.exit(1)

from qiskit_ionq import IonQProvider
provider = IonQProvider(key)

print("=" * 72)
print("[0] 지원 게이트 조회 (BackendV2)")
backends = {}
for gs in ("qis", "native", None):
    try:
        b = provider.get_backend("ionq_simulator", gateset=gs) if gs else \
            provider.get_backend("ionq_simulator")
    except Exception as e:
        print("  gateset=%-7s get_backend 실패: %s" % (gs, safe(repr(e))[:80])); continue
    ops = None
    for attr in ("operation_names", "_gateset", "gateset"):
        v = getattr(b, attr, None)
        if v is not None:
            try:
                ops = [v] if isinstance(v, str) else list(v)
                print("  gateset=%-7s %-16s -> %s" % (gs, attr, safe(ops)))
            except Exception:
                pass
    try:
        t = b.target
        print("  gateset=%-7s target.operation_names -> %s" % (gs, safe(list(t.operation_names))))
        ops = list(t.operation_names)
    except Exception as e:
        print("  gateset=%-7s target 조회 실패: %s" % (gs, safe(repr(e))[:70]))
    backends[gs] = (b, ops)

print("=" * 72)
print("[1] 후보 basis 로 2큐빗 회로 제출 (시뮬레이터, 무료)")

CANDS = [
    ("qis-cx",    "qis",    ["rz", "ry", "rx", "cx"]),
    ("qis-cx-h",  "qis",    ["h", "rz", "ry", "rx", "cx"]),
    ("qis-auto",  "qis",    None),
    ("none-cx",   None,     ["rz", "ry", "rx", "cx"]),
    ("none-auto", None,     None),
    ("native-ms", "native", ["gpi", "gpi2", "ms"]),
]

def circ(n):
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for i in range(n - 1):
        qc.rzz(0.3, i, i + 1)
    qc.rx(0.2, range(n))
    qc.measure(range(n), range(n))
    return qc

def tp(qc, b, basis):
    kw = dict(optimization_level=1, seed_transpiler=42)
    return transpile(qc, basis_gates=basis, **kw) if basis else transpile(qc, backend=b, **kw)

winner = None
for tag, gs, basis in CANDS:
    if gs not in backends:
        print("  %-11s -> 백엔드 없음" % tag); continue
    b = backends[gs][0]
    try:
        qc_t = tp(circ(2), b, basis)
        ops = dict(qc_t.count_ops())
        c = b.run(qc_t, shots=50).get_counts()
        print("  %-11s -> OK  상태 %d개 | 게이트 %s" % (tag, len(c), safe(ops)))
        if winner is None:
            winner = (tag, gs, basis)
    except Exception as e:
        print("  %-11s -> 실패 %s" % (tag, safe(repr(e))[:100]))

print("=" * 72)
if winner is None:
    print("★ 통과 없음. [0] 의 게이트 목록을 붙일 것.")
    sys.exit(2)

tag, gs, basis = winner
print("채택: %s  (gateset=%s, basis=%s)" % (tag, gs, safe(basis)))
b = backends[gs][0]

print()
print("[2] 큐빗 수 확장 + 잡음모델 확인")
for n in (6, 12, 18):
    try:
        b.run(tp(circ(n), b, basis), shots=50).get_counts()
        print("  %2d큐빗 -> OK" % n)
    except Exception as e:
        print("  %2d큐빗 -> 실패 %s" % (n, safe(repr(e))[:110])); break
for nz in ("ideal", "forte-1", "aria-1"):
    try:
        b.run(tp(circ(4), b, basis), shots=50, noise_model=nz).get_counts()
        print("  잡음 %-9s -> OK" % nz)
    except Exception as e:
        print("  잡음 %-9s -> 실패 %s" % (nz, safe(repr(e))[:90]))

print("=" * 72)
print("[3] 실제 교착 회로의 게이트 수 재산출 (과금 근거)")
try:
    import json, qs_core as C, qs_bridge as B
    import cloud2_ionq as CI
    r = json.load(open("shock_instance.json", encoding="utf-8"))
    banks = list(r["banks"])
    inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                      dict(r["balances"]), set(banks), dict(r["meta"]))
    W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
    Qs, const, npay, n, _ = C.build_qubo(inst, W)
    Qst = B.to_step_convention(Qs)
    Qg, flips, resid, c2, meta = B.gauge_transform(Qst, const)
    h, J, off = CI.qubo_to_ising(Qg)
    rng = np.random.default_rng(0)
    for layers in (1, 2):
        qc = CI.build_qaoa(h, J, rng.uniform(0, np.pi, layers),
                           rng.uniform(0, np.pi / 2, layers))
        qc_t = tp(qc, b, basis)
        ops = dict(qc_t.count_ops())
        g = sum(v for k, v in ops.items() if k != "measure")
        two = sum(v for k, v in ops.items() if k in ("rxx", "cx", "cz", "ms", "zz"))
        print("  p=%d -> 깊이 %d / 전체 %d / 2큐빗 %d" % (layers, qc_t.depth(), g, two))
        print("     %s" % safe(ops))
        print("     500샷: 1큐빗 게이트샷 %s / 2큐빗 %s"
              % (format((g - two) * 500, ","), format(two * 500, ",")))
except Exception as e:
    print("  건너뜀:", safe(repr(e))[:150])
print("=" * 72)