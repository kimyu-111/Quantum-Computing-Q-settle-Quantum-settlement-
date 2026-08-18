"""
step1_pasqal_local.py  —  Pasqal (중성원자) / 토큰 없이 100% 로컬

무엇을 하는가
  기획서 표 4-4 의 A~D 단계를 '샷 0회'로 미리 재현한다.
    A단계: 게이지 변환 전 문제  -> 거부되어야 함 (음수 결합, 제약 1)
    B단계: 게이지 변환 후 문제  -> 실행되어야 함
    C단계: 집중도 높은 조각     -> 배치 실패여야 함 (제약 2, 기하 항)
    D단계: 집중도 낮은 조각     -> 실행되어야 함
  그리고 실행 가능한 케이스는 로컬 시뮬레이터로 실제로 돌려 측정 분포를 뽑는다.
  덤으로 표 4-6 의 '등급 체계의 보존성'(A급 연산 오차 0) 을 전수 대조로 검사한다.

실행:  python step1_pasqal_local.py
설치:  pip install pulser pulser-simulation

[클라우드로 넘어갈 때]  파일 맨 아래 CLOUD_SNIPPET 참고. 바뀌는 건 3줄이다.
"""

import json
import numpy as np
import qs_toy as T

from pulser import Register, Sequence, Pulse
from pulser.devices import AnalogDevice
from pulser.waveforms import InterpolatedWaveform
from pulser.backend import EmulationConfig, BitStrings
from pulser_simulation import QutipBackendV2

# ============================================================================
# 설정
# ============================================================================
DEVICE = AnalogDevice     # ※ 실제 Fresnel_Canada1 이 아니다. 아래 주의 참고
N_QUBITS = 10              # 로컬 시뮬 상한. 9를 넘기면 급격히 느려진다
SHOTS = 500
OUT = "step1_pasqal_result.json"

# ── 주의 ────────────────────────────────────────────────────────────────────
# AnalogDevice 는 Pulser 에 내장된 '예시' 사양이지 Fresnel_Canada1 이 아니다.
# 여기서 나온 원자 수·거리·반경 수치를 발표 자료에 그대로 쓰면 안 된다.
# (인수인계 문서의 '폐기 수치' 재혼입 위험 — 원자 수 관련 값 특히 주의)
# 실제 사양은 계정이 열린 뒤 아래로 받아 교체할 것:
#     devices = connection.fetch_available_devices()
# ────────────────────────────────────────────────────────────────────────────


def try_embed(Q, label):
    """QUBO 하나를 중성원자 배치로 바꿔 보고 올릴 수 있는지 판정한다."""
    stats = T.coupling_stats(Q)
    D, n_impossible = T.couplings_to_dists(Q)

    r = {
        "label": label,
        "n_qubits": int(Q.shape[0]),
        "negative_ratio": round(stats["negative_ratio"], 4),
        "negative_weight": round(stats["negative_weight"], 4),
        "impossible_pairs": n_impossible,
    }

    # --- 제약 1: 음수 결합은 중성원자로 실현 불가 ---
    if n_impossible > 0:
        r.update(verdict="REJECT", shots_used=0,
                 reason=f"제약1 — 음수 결합 {n_impossible}쌍은 실현할 원자 간 거리가 없음")
        return r, None

    # --- 제약 2: 평면 배치 (기하 항) ---
    coords, stress, scale = T.embed_2d(D, min_dist=DEVICE.min_atom_distance)
    geo = T.register_geometry(coords)
    r.update(embed_stress=round(stress, 4),
             rescale_factor=round(scale, 3),
             min_pair_distance=round(geo["min_pair_distance"], 2),
             max_radius=round(geo["max_radius"], 2),
             device_max_radius=float(DEVICE.max_radial_distance))

    reg = Register.from_coordinates(coords, prefix="q")
    try:
        DEVICE.validate_register(reg)
    except Exception as e:
        r.update(verdict="REJECT", shots_used=0,
                 reason=f"제약2 — 장비 배치 검증 실패: {type(e).__name__}: {e}")
        return r, None

    r.update(verdict="ACCEPT", reason="배치 성공, 실행 가능")
    return r, reg


def run_local(reg, label, Q=None, const=0.0):
    """실행 가능한 배치를 로컬 시뮬레이터로 돌려 측정 분포를 얻는다."""
    seq = Sequence(reg, DEVICE)
    seq.declare_channel("ryd", "rydberg_global")

    # 단열 스윕: 디튜닝을 음 -> 양으로 천천히 쓸어 최적해 쪽으로 유도한다
    duration = 2000  # ns
    seq.add(Pulse(InterpolatedWaveform(duration, [0, 10, 0]),
                  InterpolatedWaveform(duration, [-15, 0, 15]), 0), "ryd")

    obs = BitStrings(num_shots=SHOTS, evaluation_times=[1.0])
    res = QutipBackendV2(seq, config=EmulationConfig(observables=[obs])).run()

    raw = res.get_result(obs, 1.0)
    # ── 함정 주의 ──────────────────────────────────────────────────────────
    # BitStrings 는 collections.Counter 를 돌려준다.
    # 이걸 for 로 순회하면 '키'만 나오므로, 세면 전부 1이 되어 분포가 사라진다.
    # 오류 없이 답만 조용히 틀리는 종류다. 반드시 dict 로 다룰 것.
    # ──────────────────────────────────────────────────────────────────────
    counts = dict(raw) if hasattr(raw, "items") else \
        {b: sum(1 for y in raw if y == b) for b in set(raw)}

    total = sum(counts.values())
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    print(f"    측정 분포 상위 5 (총 {total}샷): {top}")

    # 두 지표를 함께 낸다 (기획서 3-2 / 탐침 2 의 정의)
    #   에너지점수 = 최악~최적 구간에서 측정 평균이 어디에 놓이는가 (1.0 = 최적)
    #   성공확률   = 최적 다발에 든 표본의 비율
    if Q is not None and Q.shape[0] <= 20:
        n = Q.shape[0]
        energies = []
        for k in range(1 << n):
            x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
            energies.append(T.qubo_energy(Q, x, const))
        e_best, e_worst = min(energies), max(energies)

        acc, hit = 0.0, 0
        for bits, c in counts.items():
            x = np.array([int(ch) for ch in bits], dtype=float)
            e = T.qubo_energy(Q, x, const)
            acc += e * c
            if abs(e - e_best) < 1e-9:
                hit += c
        e_mean = acc / total if total else 0.0
        span = (e_worst - e_best) or 1.0
        score = (e_worst - e_mean) / span
        prob = hit / total if total else 0.0
        print(f"    에너지점수 {score:.3f} (1.0=최적) / 성공확률 {prob:.3f}")
        if prob == 0.0:
            print("      └ 성공확률 0 은 코드 고장이 아니다. rydberg_global 채널은")
            print("        디튜닝을 '전 원자 공통'으로만 걸 수 있어서, 결제마다 다른")
            print("        선형항(금액)을 그대로 실현하지 못한다. 이것이 제약 3·4 이며")
            print("        기획서가 아날로그의 한계로 지목한 지점이다.")
        return counts, {"energy_score": score, "success_prob": prob}
    return counts, None


def main():
    print("=" * 74)
    print("Pasqal 로컬 검증 — 표 4-4 A~D 단계 (샷 0회 소모, 토큰 불필요)")
    print(f"장비 사양(예시): {DEVICE.name} / 최소간격 {DEVICE.min_atom_distance}um "
          f"/ 최대반경 {DEVICE.max_radial_distance}um")
    print("=" * 74)
    report = {"device_note": "AnalogDevice(예시). Fresnel_Canada1 아님",
              "shots_per_run": SHOTS, "cases": []}

    # ── A / B : 게이지 변환의 효과 ─────────────────────────────────────────
    # 음수 결합이 있으면서 게이지 변환으로 완전히 없어지는 인스턴스를 고른다
    Q_raw = None
    for s in range(200):
        q, info = T.make_instance(N_QUBITS, concentration=2.0, seed=s)
        _, _, resid, _ = T.gauge_transform(q)
        if T.coupling_stats(q)["n_negative"] > 0 and resid < 1e-9:
            Q_raw, meta = q, info
            break
    if Q_raw is None:
        raise SystemExit("A/B 시연용 인스턴스를 못 찾았다. seed 범위를 늘려라")

    print(f"\n인스턴스: 결제 {meta['n_payments']}건 / 은행 {meta['n_banks']}개 "
          f"/ 집중도 {meta['concentration']:.2f} / seed {meta['seed']}")

    print("\n[A단계] 게이지 변환 '전' 문제를 제출")
    rA, _ = try_embed(Q_raw, "A_변환전")
    print(f"    판정: {rA['verdict']} — {rA['reason']}")
    print("    -> 소모 샷 0회. 이것이 A단계가 '공짜로 얻는 절반'인 이유")
    report["cases"].append(rA)

    print("\n[B단계] 같은 문제를 게이지 변환 '후' 제출")
    Q_g, flips, resid, const = T.gauge_transform(Q_raw)
    print(f"    뒤집은 변수 {int(flips.sum())}개 / 잔여 음수 무게 {resid:.4f} "
          f"/ 상수항 {const:.2f}")
    rB, regB = try_embed(Q_g, "B_변환후")
    print(f"    판정: {rB['verdict']} — {rB['reason']}")
    if regB is not None:
        rB["counts"], rB["metrics"] = run_local(regB, "B", Q_g, const)
    report["cases"].append(rB)

    # ── 표 4-6 '등급 체계의 보존성' 전수 대조 ─────────────────────────────
    err = T.check_gauge_preservation(Q_raw, Q_g, flips, const)
    print(f"\n[보존성 검사] 게이지 변환 전후 에너지 최대 오차 = {err:.2e}")
    print("    통과 기준: 전 크기에서 오차 0 (부동소수 한계 1e-13 이하면 통과로 본다)")
    print(f"    -> {'통과' if err < 1e-13 else '실패 — A급 강등 검토 필요'}")
    report["gauge_preservation_max_error"] = err

    # ── C / D : 집중도에 따른 배치 가능성 ─────────────────────────────────
    for tag, conc in [("C", 3.5), ("D", 1.2)]:
        print(f"\n[{tag}단계] 집중도 {conc} 조각 제출")
        q, info = T.make_instance(N_QUBITS, concentration=conc, seed=5)
        q2, _, _, _ = T.gauge_transform(q)
        r, reg = try_embed(q2, f"{tag}_집중도{conc}")
        r["concentration"] = info["concentration"]
        print(f"    은행 {info['n_banks']}개 / 실제 집중도 {info['concentration']:.2f}")
        if "max_radius" in r:
            print(f"    배치 반경 {r['max_radius']}um (상한 {r['device_max_radius']}um)")
        print(f"    판정: {r['verdict']} — {r['reason']}")
        if reg is not None:
            r["counts"], r["metrics"] = run_local(reg, tag, q2)
        report["cases"].append(r)

    # ── 고전 기준선 (배점 3번) ────────────────────────────────────────────
    x_best, e_best = T.brute_force(Q_g, const)
    print(f"\n[고전 완전탐색] 최적해 {x_best.tolist()} / 에너지 {e_best:.3f}")
    report["classical_brute_force"] = {"x": x_best.tolist(), "energy": e_best}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n저장 완료: {OUT}")

    print("\n" + "=" * 74)
    print("판정 대조표 — 기획서 표 4-4 의 '예상 결과'와 맞춰볼 것")
    print("  A 거부 / B 실행 / C 거부 / D 실행 이 나와야 기획서와 일치")
    got = {c['label'][0]: c['verdict'] for c in report['cases']}
    print(f"  이번 실행: A={got.get('A')} B={got.get('B')} "
          f"C={got.get('C')} D={got.get('D')}")
    print("  불일치해도 괜찮다. 지금 쓰는 인스턴스는 토이라서 기획서 실측과 다르다.")
    print("  qs_core 로 교체한 뒤에도 불일치하면 그건 발표 재료다")
    print("  (M(pi) 모형이 보수적이었다는 보고 — 기획서 4-4 에 이미 약속해 둔 대응).")
    print("=" * 74)


CLOUD_SNIPPET = r"""
# ============================================================================
# [계정 열린 뒤] 클라우드로 바꾸는 법 — 위 코드에서 바뀌는 건 이게 전부다
# ============================================================================
from pulser_pasqal import PasqalCloud
connection = PasqalCloud(username=EMAIL, project_id=PROJECT_ID, password=PW)
print(connection.fetch_available_devices())     # <- 진짜 Fresnel 사양을 여기서 받는다
# DEVICE = <위에서 받은 실제 device> 로 교체

# (1) 에뮬레이터 리허설 — mimic_qpu=True 로 QPU 와 동일한 제약 검사를 강제
from pulser.backends import EmuFreeBackend      # 버전에 따라 EmuMPSBackend 등
bknd = EmuFreeBackend(seq, connection=connection, mimic_qpu=True)
results = bknd.run(job_params=[{"runs": 100}])

# (2) 실기 — 백엔드 클래스 이름만 바꾼다. 8/22 에 이 한 줄만 교체
from pulser import QPUBackend
bknd = QPUBackend(seq, connection=connection)
results = bknd.run(job_params=[{"runs": 150}])  # 표 4-4 B단계 = 150샷
"""

if __name__ == "__main__":
    main()