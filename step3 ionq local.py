"""
step3_ionq_local.py  —  IonQ (게이트) / 토큰 없이 100% 로컬

무엇을 하는가
  1) 결제 QUBO 를 QAOA 회로로 바꾼다 (기획서 4-1: QAOA 층수 2, 샷 512)
  2) IonQ 하드웨어에 맞춰 트랜스파일하고, 게이트 수·깊이·2큐빗 연산 수를 센다
     -> IonQ 는 '게이트 수 x shots' 에 비례해 과금하므로, 이 숫자가 곧 비용 견적이다
  3) 로컬 Aer 로 무잡음 / 잡음 두 조건을 돌려 에너지점수를 비교한다
     (기획서 4-1: "지금까지의 모든 양자 수치는 무잡음 이상 조건의 상한" — 그 공백을 메우는 실험)
  4) 고전 완전탐색과 대조

실행:  python step3_ionq_local.py
설치:  pip install qiskit qiskit-aer     (클라우드는 추가로 qiskit-ionq)

[중요] IonQ 클라우드 시뮬레이터 상한은 29큐빗이다.
       기획서 4-4 의 "노이즈 시뮬레이터 36큐빗" 은 실행 불가이므로 29 로 고쳐야 하고,
       그 변경 사유를 덱에 한 줄 적으면 감점이 아니라 실측 근거가 된다.
"""

import json
import numpy as np
import qs_toy as T

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# ============================================================================
# 설정
# ============================================================================
N_QUBITS = 8
QAOA_LAYERS = 2       # 기획서 4-1 과 동일
SHOTS = 512           # 기획서 4-1 과 동일
IONQ_BASIS = ["rz", "ry", "rx", "rxx"]   # IonQ 계열 네이티브에 가까운 집합
IONQ_SIM_MAX_QUBITS = 29                 # IonQ 클라우드 시뮬 상한
OUT = "step3_ionq_result.json"


def qubo_to_ising(Q):
    """
    QUBO(x in {0,1}) -> Ising(z in {-1,+1}).  x = (1 - z)/2
    반환: h(선형), J(결합), offset
    """
    n = Q.shape[0]
    a = np.diag(Q).copy()
    b = Q - np.diag(np.diag(Q))

    h = np.zeros(n)
    J = np.zeros((n, n))
    offset = 0.0

    for i in range(n):
        h[i] += -a[i] / 2.0
        offset += a[i] / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            bij = b[i, j]
            if bij == 0:
                continue
            J[i, j] += bij / 4.0
            h[i] += -bij / 4.0
            h[j] += -bij / 4.0
            offset += bij / 4.0
    return h, J, offset


def build_qaoa(h, J, gammas, betas):
    """표준 QAOA 회로. 비용층(RZ/RZZ) + 혼합층(RX) 을 p번 반복."""
    n = len(h)
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i in range(n):
            if abs(h[i]) > 1e-12:
                qc.rz(2 * g * h[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-12:
                    qc.rzz(2 * g * J[i, j], i, j)
        qc.rx(2 * b, range(n))
    qc.measure(range(n), range(n))
    return qc


def energy_from_counts(counts, Q, const=0.0):
    """측정 분포로부터 에너지점수와 성공확률을 낸다."""
    n = Q.shape[0]
    energies = []
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        energies.append(T.qubo_energy(Q, x, const))
    e_best, e_worst = min(energies), max(energies)

    total = sum(counts.values())
    acc, hit = 0.0, 0
    for bits, c in counts.items():
        # Qiskit 비트열은 왼쪽이 최상위 큐빗이므로 뒤집는다
        x = np.array([int(ch) for ch in bits[::-1]], dtype=float)
        e = T.qubo_energy(Q, x, const)
        acc += e * c
        if abs(e - e_best) < 1e-9:
            hit += c
    e_mean = acc / total
    span = (e_worst - e_best) or 1.0
    return {"energy_score": (e_worst - e_mean) / span,
            "success_prob": hit / total,
            "mean_energy": e_mean, "best_energy": e_best}


def main():
    print("=" * 74)
    print("IonQ 게이트 방식 로컬 검증 (토큰 불필요)")
    print("=" * 74)
    report = {"n_qubits": N_QUBITS, "qaoa_layers": QAOA_LAYERS, "shots": SHOTS}

    if N_QUBITS > IONQ_SIM_MAX_QUBITS:
        print(f"[경고] {N_QUBITS}큐빗은 IonQ 클라우드 시뮬 상한 "
              f"{IONQ_SIM_MAX_QUBITS} 를 넘는다")

    # ── 문제 준비 ─────────────────────────────────────────────────────────
    Q, info = T.make_instance(N_QUBITS, concentration=2.0, seed=2)
    Q_g, flips, resid, const = T.gauge_transform(Q)
    print(f"\n인스턴스: 결제 {info['n_payments']}건 / 은행 {info['n_banks']}개 "
          f"/ 집중도 {info['concentration']:.2f}")
    print(f"게이지 변환 후 잔여 음수 무게 {resid:.4f}")
    print("  ※ 게이트 방식은 음수 결합에 제약이 없다. 중성원자와 갈라지는 지점이며,")
    print("    기획서 판정 규칙 2번('잔여 음수 > 0 이면 게이트 권고')의 근거다.")

    h, J, offset = qubo_to_ising(Q_g)

    # ── 회로 생성 + 트랜스파일 (비용 견적의 근거) ─────────────────────────
    rng = np.random.default_rng(0)
    gammas = rng.uniform(0, np.pi, QAOA_LAYERS)
    betas = rng.uniform(0, np.pi / 2, QAOA_LAYERS)
    qc = build_qaoa(h, J, gammas, betas)

    qc_t = transpile(qc, basis_gates=IONQ_BASIS, optimization_level=3,seed_transpiler=42)
    ops = dict(qc_t.count_ops())
    two_q = sum(v for k, v in ops.items() if k in ("rxx", "cx", "cz"))
    total_gates = sum(v for k, v in ops.items() if k != "measure")

    print(f"\n[회로 자원] IonQ 게이트 집합으로 트랜스파일")
    print(f"    깊이 {qc_t.depth()} / 전체 게이트 {total_gates} / 2큐빗 게이트 {two_q}")
    print(f"    게이트 구성: {ops}")
    print(f"    -> 과금 근거: 게이트 수 x shots = {total_gates} x {SHOTS} "
          f"= {total_gates * SHOTS:,}")
    print("    ※ job 당 '최소 과금액'이 따로 있다. 작은 job 을 여러 번 던지는 것이")
    print("      가장 비싼 패턴이므로, 실기는 한 번에 몰아서 제출할 것.")
    print("      정확한 단가는 IonQ 리소스 추정기와 dry run 으로 확인:")
    print("      https://www.ionq.com/programs/research-credits/resource-estimator")
    report["circuit"] = {"depth": qc_t.depth(), "total_gates": total_gates,
                         "two_qubit_gates": two_q, "ops": ops}

    # ── 무잡음 / 잡음 두 조건 ─────────────────────────────────────────────
    print(f"\n[실행] 로컬 Aer, {SHOTS}샷")

    sim_ideal = AerSimulator()
    counts_ideal = sim_ideal.run(qc_t, shots=SHOTS).result().get_counts()
    m_ideal = energy_from_counts(counts_ideal, Q_g, const)
    print(f"    무잡음  : 에너지점수 {m_ideal['energy_score']:.3f} / "
          f"성공확률 {m_ideal['success_prob']:.3f}")

    # 간단한 탈분극 잡음 (1큐빗 0.1%, 2큐빗 1%)
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["rz", "ry", "rx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["rxx"])
    sim_noisy = AerSimulator(noise_model=nm)
    counts_noisy = sim_noisy.run(qc_t, shots=SHOTS).result().get_counts()
    m_noisy = energy_from_counts(counts_noisy, Q_g, const)
    print(f"    잡음有  : 에너지점수 {m_noisy['energy_score']:.3f} / "
          f"성공확률 {m_noisy['success_prob']:.3f}")
    print(f"    감쇠량  : {m_ideal['energy_score'] - m_noisy['energy_score']:+.3f}")
    print("    ※ 여기 쓴 잡음률은 임의값이다. 실제 IonQ 잡음 모형은 클라우드에서")
    print("      noise_model='forte-1' 로 받아야 하며, 그 값이 나오기 전까지")
    print("      이 수치는 발표 자료에 쓰지 말 것.")
    report["ideal"] = m_ideal
    report["noisy"] = m_noisy

    # ── 고전 기준선 ───────────────────────────────────────────────────────
    x_best, e_best = T.brute_force(Q_g, const)
    print(f"\n[고전 완전탐색] 최적해 {x_best.tolist()} / 에너지 {e_best:.3f}")
    report["classical"] = {"x": x_best.tolist(), "energy": e_best}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n저장 완료: {OUT}")

    print("\n" + "=" * 74)
    print("클라우드로 올릴 때 (계정 열린 뒤):")
    print("  from qiskit_ionq import IonQProvider")
    print("  backend = IonQProvider(API_KEY).get_backend('simulator')")
    print("  job = backend.run(qc_t, shots=512, noise_model='forte-1')   # 무료")
    print("  ※ noise_model='ideal' 로 두면 샷이 아니라 '확률'이 돌아온다.")
    print("    분포 그림을 만들려면 잡음 모형을 지정할 것.")
    print("  실기: get_backend('qpu.forte-1') 로 바꾸고, 먼저 dry run 으로 비용 확인.")
    print("=" * 74)


if __name__ == "__main__":
    main()