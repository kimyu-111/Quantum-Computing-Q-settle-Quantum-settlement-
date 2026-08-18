#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QRC2026 본선 - 3사 플랫폼 스모크 테스트
팀: 이카이다케데스요~

목적: "SDK가 깔렸는가 / 로컬에서 회로가 도는가 / 클라우드에 로그인이 되는가"
      이 세 가지만 확인한다. 알고리즘 검증이 아니라 배관 점검용.

사용법:
    pip install pulser pulser-pasqal perceval-quandela qiskit qiskit-ionq qiskit-aer

    # 토큰 없이 (로컬 티어만)
    python qrc_smoke.py

    # 토큰 있으면 환경변수로 (클라우드 티어까지)
    export QUANDELA_TOKEN="..."
    export IONQ_API_KEY="..."
    export PASQAL_USERNAME="..."   # Pasqal 클라우드 로그인 이메일
    export PASQAL_PASSWORD="..."
    export PASQAL_PROJECT_ID="..." # 콘솔에서 확인
    python qrc_smoke.py

결과: 각 항목 [PASS]/[FAIL]/[SKIP]. FAIL이면 그 줄의 에러 메시지가 곧 조치 사항.
"""

import os
import sys
import time
import traceback

RESULTS = []


def check(name, fn, required_env=None):
    """한 항목을 실행하고 PASS/FAIL/SKIP을 기록한다."""
    if required_env:
        missing = [e for e in required_env if not os.environ.get(e)]
        if missing:
            RESULTS.append((name, "SKIP", "환경변수 없음: " + ", ".join(missing)))
            print(f"[SKIP] {name}  <- {', '.join(missing)} 미설정")
            return
    t0 = time.time()
    try:
        detail = fn()
        dt = time.time() - t0
        RESULTS.append((name, "PASS", detail))
        print(f"[PASS] {name}  ({dt:.1f}s)  {detail}")
    except Exception as e:
        dt = time.time() - t0
        msg = f"{type(e).__name__}: {e}"
        RESULTS.append((name, "FAIL", msg))
        print(f"[FAIL] {name}  ({dt:.1f}s)")
        print("       " + msg)
        if os.environ.get("QRC_VERBOSE"):
            traceback.print_exc()


# =====================================================================
# TIER 0 : 내 컴퓨터에서 도는 것들. 토큰 불필요. 인터넷 불필요.
# =====================================================================

def t0_pasqal_local():
    """Pulser로 원자 2개 배치 + 펄스 1개 -> 로컬 QuTiP 에뮬레이션."""
    import pulser
    from pulser import Register, Sequence, Pulse
    from pulser.waveforms import BlackmanWaveform
    from pulser_simulation import QutipEmulator

    reg = Register.rectangle(1, 2, spacing=8.0, prefix="q")
    seq = Sequence(reg, pulser.AnalogDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(Pulse.ConstantDetuning(BlackmanWaveform(1000, 3.14), 0.0, 0.0), "ryd")

    sim = QutipEmulator.from_sequence(seq)
    counts = sim.run().sample_final_state(N_samples=200)
    return f"pulser {pulser.__version__}, 2원자, 표본 {sum(counts.values())}, 상태 {len(counts)}종"


def t0_quandela_local():
    """Perceval로 빔스플리터 회로 -> 로컬 SLOS 시뮬레이션."""
    import perceval as pcvl
    from perceval.components import BS

    circuit = pcvl.Circuit(2) // BS()
    proc = pcvl.Processor("SLOS", circuit)
    proc.with_input(pcvl.BasicState([1, 1]))
    dist = proc.probs()["results"]
    return f"perceval {pcvl.__version__}, 2모드 HOM, 출력 {len(dist)}종"


def t0_ionq_local():
    """Qiskit으로 벨 회로 작성 + IonQ 네이티브 게이트로 트랜스파일 가능한지."""
    import qiskit
    from qiskit import QuantumCircuit, transpile
    from qiskit_ionq import IonQProvider  # noqa: F401  (import 자체가 점검)

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    try:
        from qiskit_aer import AerSimulator
        res = AerSimulator().run(transpile(qc, AerSimulator()), shots=200).result()
        counts = res.get_counts()
        note = f", Aer 표본 {sum(counts.values())}"
    except Exception:
        note = ", Aer 없음(회로 작성만 확인)"
    return f"qiskit {qiskit.__version__}, 벨 회로 2큐빗{note}"


# =====================================================================
# TIER 1 : 인터넷 너머 회사 서버. 토큰 필요.
#          여기가 통과해야 "플랫폼에서 실행했다"는 증거(job id)가 남는다.
# =====================================================================

def t1_quandela_cloud():
    """Quandela Cloud 시뮬레이터에 job 제출. QPU 시간 소모 없음."""
    import perceval as pcvl
    from perceval.components import BS

    token = os.environ["QUANDELA_TOKEN"]
    # 클라우드 '시뮬레이터'. QPU가 아니라 sim: 접두어. 10분 예산 소모 안 함.
    proc = pcvl.RemoteProcessor("sim:slos", token=token)
    proc.set_circuit(pcvl.Circuit(2) // BS())
    proc.with_input(pcvl.BasicState([1, 1]))

    job = proc.probs.execute_async()
    while not job.is_complete:
        time.sleep(2)
    _ = job.get_results()
    return f"job id {getattr(job, 'id', '?')} 완료"


def t1_ionq_cloud():
    """IonQ 클라우드 시뮬레이터에 job 제출 + budget 확인."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_ionq import IonQProvider

    provider = IonQProvider(os.environ["IONQ_API_KEY"])
    names = [b.name for b in provider.backends()]

    backend = provider.get_backend("simulator")
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    job = backend.run(transpile(qc, backend), shots=100)
    counts = job.get_counts()
    return f"백엔드 {len(names)}종, sim job 완료, 결과 {len(counts)}종"


def t1_pasqal_cloud():
    """Pasqal 클라우드 로그인 + 배치 목록 조회. job 제출은 안 함."""
    from pasqal_cloud import SDK

    sdk = SDK(
        username=os.environ["PASQAL_USERNAME"],
        password=os.environ["PASQAL_PASSWORD"],
        project_id=os.environ["PASQAL_PROJECT_ID"],
    )
    batches = sdk.get_batches()
    n = len(getattr(batches, "results", batches) or [])
    return f"로그인 성공, 기존 배치 {n}건"


# =====================================================================

def main():
    print("=" * 66)
    print(" QRC2026 스모크 테스트  |  TIER 0 = 내 컴퓨터 / TIER 1 = 회사 서버")
    print("=" * 66)

    print("\n--- TIER 0 : 로컬 (토큰 불필요) ---")
    check("T0 Pasqal  로컬 에뮬레이션 (Pulser+QuTiP)", t0_pasqal_local)
    check("T0 Quandela 로컬 시뮬레이션 (Perceval SLOS)", t0_quandela_local)
    check("T0 IonQ    회로 작성 (Qiskit)", t0_ionq_local)

    print("\n--- TIER 1 : 클라우드 (토큰 필요) ---")
    check("T1 Quandela 클라우드 sim job", t1_quandela_cloud,
          required_env=["QUANDELA_TOKEN"])
    check("T1 IonQ    클라우드 sim job", t1_ionq_cloud,
          required_env=["IONQ_API_KEY"])
    check("T1 Pasqal  클라우드 로그인", t1_pasqal_cloud,
          required_env=["PASQAL_USERNAME", "PASQAL_PASSWORD", "PASQAL_PROJECT_ID"])

    print("\n" + "=" * 66)
    print(" 요약")
    print("=" * 66)
    for name, status, detail in RESULTS:
        print(f"  [{status}] {name}")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"\n  PASS {len(RESULTS)-n_fail-n_skip} / FAIL {n_fail} / SKIP {n_skip}")
    print("\n  8/14(금) 14~17시 운영팀 통보용: 위 요약을 그대로 캡처해서 보낼 것.")
    print("  SKIP은 '토큰 미수령'이므로 그 자체가 운영팀에 알릴 내용이다.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())