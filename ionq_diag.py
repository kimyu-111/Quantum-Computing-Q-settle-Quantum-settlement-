# IONQ_DIAG_V1
# ionq_diag.py — IonQ 시뮬레이터 400 에러의 원인을 좁힌다 (전부 무료, QPU 미사용)
#
# 배경: cloud2_ionq --target sim 에서 ideal / noisy 둘 다 HTTP 400 internal_error.
#       회로는 만들어졌는데 API 가 거부한다. 원인 후보 4개를 작은 회로로 하나씩 배제한다.
#
#   후보 1. 백엔드 이름   : "simulator" vs "ionq_simulator"
#   후보 2. 게이트셋      : rxx 는 IonQ 네이티브 게이트다. gateset="native" 없이 보내면 거부될 수 있다
#   후보 3. noise_model   : run(..., noise_model=...) 인자 형태가 최신 SDK 와 안 맞을 수 있다
#   후보 4. 큐빗 수       : 18큐빗이 잡음 시뮬 상한을 넘을 수 있다
#
# 실행:
#   $env:IONQ_API_KEY = "<키>"   (이미 세션에 있으면 생략)
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_diag.py > .\ionq_diag_log.txt 2>&1

import os, sys, itertools, traceback
import numpy as np
from qiskit import QuantumCircuit, transpile

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

key = os.environ.get("IONQ_API_KEY")
print("API key:", bool(key))
if not key:
    print("FAIL: IONQ_API_KEY 환경변수 필요"); sys.exit(1)

from qiskit_ionq import IonQProvider
provider = IonQProvider(key)

print("=" * 70)
print("[0] 사용 가능 백엔드")
names = []
for b in provider.backends():
    nm = b.name if isinstance(getattr(b, "name", None), str) else b.name()
    names.append(nm)
    print("   ", safe(nm))

print("=" * 70)
print("[1] 작은 회로(2큐빗)로 조합 시험 — 무엇이 통과하는가")

def make_circ(n, native):
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for i in range(n - 1):
        qc.rxx(0.3, i, i + 1) if native else qc.cx(i, i + 1)
    qc.rz(0.2, 0)
    qc.measure(range(n), range(n))
    basis = ["rz", "ry", "rx", "rxx"] if native else ["h", "cx", "rz", "sx", "x"]
    return transpile(qc, basis_gates=basis, optimization_level=1, seed_transpiler=42)

results = []
for bname in ("ionq_simulator", "simulator"):
    if bname not in names and bname != "simulator":
        continue
    for gateset in ("native", "qis", None):
        for noise in (None, "ideal", "forte-1"):
            tag = "backend=%-16s gateset=%-6s noise=%-8s" % (bname, gateset, noise)
            try:
                kw = {}
                if gateset:
                    kw["gateset"] = gateset
                try:
                    backend = provider.get_backend(bname, **kw)
                except TypeError:
                    if gateset:
                        print("  %s -> gateset 인자 미지원, 건너뜀" % tag); continue
                    backend = provider.get_backend(bname)
                qc_t = make_circ(2, native=(gateset == "native"))
                rk = {"shots": 50}
                if noise:
                    rk["noise_model"] = noise
                job = backend.run(qc_t, **rk)
                counts = job.get_counts()
                ok = sum(counts.values())
                print("  %s -> OK (%d샷 회수, 상태 %d개)" % (tag, ok, len(counts)))
                results.append((bname, gateset, noise, True, ""))
            except Exception as e:
                msg = safe(repr(e))
                short = msg[:110]
                print("  %s -> 실패 %s" % (tag, short))
                results.append((bname, gateset, noise, False, short))

good = [r for r in results if r[3]]
print()
if not good:
    print("★ 통과 조합 없음. 2큐빗도 안 되면 SDK/키/권한 문제다. 위 오류 문구를 붙일 것.")
    sys.exit(2)
print("통과 조합 %d개:" % len(good))
for b, g, nz, _, _ in good:
    print("   backend=%s gateset=%s noise=%s" % (b, g, nz))

print("=" * 70)
print("[2] 통과 조합으로 큐빗 수를 올려본다 (18까지)")
b, g, nz = good[0][:3]
print("  사용 조합: backend=%s gateset=%s noise=%s" % (b, g, nz))
for n in (2, 6, 12, 18):
    try:
        kw = {"gateset": g} if g else {}
        try:
            backend = provider.get_backend(b, **kw)
        except TypeError:
            backend = provider.get_backend(b)
        qc_t = make_circ(n, native=(g == "native"))
        rk = {"shots": 50}
        if nz:
            rk["noise_model"] = nz
        job = backend.run(qc_t, **rk)
        c = job.get_counts()
        print("  %2d큐빗 -> OK (상태 %d개)" % (n, len(c)))
    except Exception as e:
        print("  %2d큐빗 -> 실패 %s" % (n, safe(repr(e))[:120]))
        break

print("=" * 70)
print("결론 사용법: cloud2_ionq 의 get_backend / run 호출을 위 통과 조합으로 맞추면 된다.")
print("=" * 70)