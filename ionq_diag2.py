# IONQ_DIAG2_V1
# ionq_diag2.py — IonQ 가 실제로 받는 게이트를 SDK 에 직접 물어보고, 그 게이트만으로 제출한다.
#
# diag1 결과:
#   gateset=native -> IonQGateError(gate_name='ry')  = ry 는 네이티브가 아니다
#   gateset=qis    -> 400 no details                 = 회로에 QIS 밖 게이트가 섞였다(추정)
#
# 그래서 추측을 멈추고 backend 가 광고하는 basis_gates 를 읽어, 그 안에서만 회로를 만든다.
# 전부 무료(시뮬레이터).
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_diag2.py > .\ionq_diag2_log.txt 2>&1

import os, sys
import numpy as np
from qiskit import QuantumCircuit, transpile

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

key = os.environ.get("IONQ_API_KEY")
if not key:
    print("FAIL: IONQ_API_KEY 필요"); sys.exit(1)

from qiskit_ionq import IonQProvider
import qiskit_ionq
print("qiskit-ionq 버전:", getattr(qiskit_ionq, "__version__", "?"))
provider = IonQProvider(key)

print("=" * 72)
print("[0] 백엔드가 광고하는 게이트 목록")
info = {}
for bname in ("ionq_simulator", "ionq_qpu"):
    for gs in ("qis", "native", None):
        try:
            backend = (provider.get_backend(bname, gateset=gs) if gs
                       else provider.get_backend(bname))
        except Exception as e:
            print("  %s / gateset=%s -> get_backend 실패: %s"
                  % (bname, gs, safe(repr(e))[:90])); continue
        gates = None
        for attr in ("gates",):
            if hasattr(backend, attr):
                try: gates = list(getattr(backend, attr))
                except Exception: pass
        if gates is None:
            try: gates = list(backend.configuration().basis_gates)
            except Exception as e: gates = ["(조회 실패: %s)" % safe(repr(e))[:50]]
        print("  %-16s gateset=%-7s -> %s" % (bname, gs, safe(gates)))
        info[(bname, gs)] = (backend, gates)

print("=" * 72)
print("[1] 광고된 게이트만으로 2큐빗 회로를 만들어 제출")

def build_min(n, basis):
    """basis 안에 있는 게이트만 쓴다."""
    qc = QuantumCircuit(n, n)
    if "h" in basis:
        qc.h(range(n))
    elif "ry" in basis:
        for q in range(n):
            qc.ry(np.pi / 2, q)
    else:
        for q in range(n):
            qc.x(q)
    for i in range(n - 1):
        if "cx" in basis:
            qc.cx(i, i + 1)
        elif "rxx" in basis:
            qc.rxx(0.3, i, i + 1)
    if "rz" in basis:
        qc.rz(0.2, 0)
    qc.measure(range(n), range(n))
    return qc

ok_combo = None
for (bname, gs), (backend, gates) in info.items():
    if not isinstance(gates, list) or not gates or str(gates[0]).startswith("("):
        continue
    basis = [str(g) for g in gates]
    for noise in (None, "ideal"):
        tag = "%s / gateset=%-6s / noise=%-5s" % (bname.ljust(15), gs, noise)
        if bname == "ionq_qpu":
            print("  %s -> QPU 는 건너뜀(과금)" % tag); continue
        try:
            qc = build_min(2, basis)
            qc_t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=42)
            kw = {"shots": 50}
            if noise: kw["noise_model"] = noise
            job = backend.run(qc_t, **kw)
            c = job.get_counts()
            print("  %s -> OK, 상태 %d개, 사용게이트 %s"
                  % (tag, len(c), safe(dict(qc_t.count_ops()))))
            if ok_combo is None: ok_combo = (bname, gs, noise, basis)
        except Exception as e:
            print("  %s -> 실패 %s" % (tag, safe(repr(e))[:110]))

print("=" * 72)
if ok_combo is None:
    print("★ 여전히 통과 없음. 위 [0] 의 게이트 목록과 오류를 붙일 것.")
    sys.exit(2)

bname, gs, noise, basis = ok_combo
print("통과 조합: backend=%s gateset=%s noise=%s" % (bname, gs, noise))
print("사용 가능 게이트:", safe(basis))
print()
print("[2] 같은 조합으로 큐빗 수 올리기")
backend = (provider.get_backend(bname, gateset=gs) if gs else provider.get_backend(bname))
for n in (2, 6, 12, 18):
    try:
        qc_t = transpile(build_min(n, basis), backend=backend,
                         optimization_level=1, seed_transpiler=42)
        kw = {"shots": 50}
        if noise: kw["noise_model"] = noise
        c = backend.run(qc_t, **kw).get_counts()
        print("  %2d큐빗 -> OK (상태 %d개, 2큐빗게이트 %d)"
              % (n, len(c), sum(v for k, v in qc_t.count_ops().items()
                                if k in ("rxx", "cx", "ms", "zz"))))
    except Exception as e:
        print("  %2d큐빗 -> 실패 %s" % (n, safe(repr(e))[:120])); break

print("=" * 72)
print("cloud2_ionq 수정 지침")
print("  현재:  transpile(qc, basis_gates=['rz','ry','rx','rxx'], ...)")
print("  변경:  transpile(qc, backend=backend, optimization_level=1, seed_transpiler=42)")
print("         (backend 를 넘기면 SDK 가 그 백엔드의 게이트로 알아서 맞춘다)")
print("  주의:  게이트 수가 바뀌므로 과금 근거를 다시 뽑아야 한다.")
print("=" * 72)