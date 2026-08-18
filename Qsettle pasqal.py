"""
Q-Settle 스파이크 Step 3: Pasqal 중성원자에 우리 QUBO 넣어보기
================================================================
목적은 '성공'이 아니다. **어디서 막히는지 기록하는 것**이 목적이다.

중성원자 컴퓨터가 뭐냐:
  진공 속에 원자를 레이저로 하나씩 붙잡아 평면에 늘어놓는다.
  원자 두 개가 가까우면 서로 세게 밀어내고, 멀면 약하게 밀어낸다.
  밀어내는 세기 = C6 / (거리^6)
  => 즉 "원자를 어디에 놓느냐"가 곧 "문제를 어떻게 입력하느냐"다.
  이걸 임베딩(embedding)이라고 부른다.
================================================================
"""
import math
import time
import itertools
import numpy as np
from scipy.optimize import minimize

from pulser import Pulse, Sequence, Register
from pulser.devices import AnalogDevice
from pulser.waveforms import InterpolatedWaveform
from pulser_simulation import QutipEmulator

# 우리 토이 코드 재사용 (실행부는 빼고 함수만)
_src = open("qsettle_toy.py",encoding="utf-8").read().split('if __name__')[0]
exec(_src)


# =============================================================
# PART A. 코드 짜기 전에 수학으로 먼저 판정한다
# =============================================================
def diagnose(scn):
    Q, const, tot, n, sb = build_qubo(scn, 1.0)
    off = [(i, j, Q[i][j]) for i in range(tot) for j in range(i + 1, tot)
           if abs(Q[i][j]) > 1e-9]
    neg = [t for t in off if t[2] < 0]
    print(f"\n[{scn['name']}] 큐빗 {tot}개, 결합 {len(off)}개")
    print(f"  음수 결합 {len(neg)}개 ({len(neg)/len(off)*100:.0f}%)")
    return Q, tot, n, len(neg)


def print_walls():
    print("=" * 66)
    print("PART A. 하드웨어가 물리적으로 못 하는 것")
    print("=" * 66)

    d = AnalogDevice
    print(f"\n  [Pasqal AnalogDevice 실제 사양]")
    print(f"    최대 원자 수 : {d.max_atom_num}개")
    print(f"    최소 간격    : {d.min_atom_distance} 마이크로미터")
    print(f"    최대 반경    : {d.max_radial_distance} 마이크로미터")
    print(f"    배치 차원    : {d.dimensions}차원 (평면)")
    print(f"    개별 원자 조절: {'가능' if d.dmm_channels else '불가능 (전체 일괄만)'}")

    print("\n  --- 벽 1. 밀어내는 힘은 항상 양수다 ---")
    for scn in (SCENARIO_NORMAL, SCENARIO_TIGHT):
        diagnose(scn)
    print("    원자 사이 힘 C6/r^6 은 아무리 멀리 놓아도 0에 가까워질 뿐 음수가 안 된다.")
    print("    우리 QUBO의 음수 결합은 '원자 배치'로는 표현할 수 없다. 물리 한계.")

    print("\n  --- 벽 2. 평면에 놓을 자유도가 모자란다 ---")
    print("    원자 N개를 평면에 놓으면 조절 가능한 숫자는 2N-3개(좌표에서 회전·평행이동 제외).")
    print("    그런데 맞춰야 할 결합은 N(N-1)/2개.")
    for N in range(3, 9):
        dof, need = 2 * N - 3, N * (N - 1) // 2
        mark = "가능" if dof >= need else "★불가능"
        print(f"      원자 {N}개: 자유도 {dof:2d} vs 결합 {need:2d}  {mark}")
    print("    => 원자 4개부터 정확한 임베딩은 수학적으로 불가능. 근사만 가능.")

    print("\n  --- 벽 3. 원자마다 다른 세기를 줄 수 없다 ---")
    print("    QUBO의 대각항(변수 하나짜리 항)은 원자별로 값이 다르다.")
    print("    그런데 AnalogDevice는 레이저를 전체에 똑같이 쏜다. 개별 조절 채널 0개.")
    print("    => 대각항도 근사해야 한다.")


# =============================================================
# PART B. 아주 작은 문제 만들기 (원자 7개)
# =============================================================
# 위 벽들 때문에 큰 문제는 애초에 안 들어간다. 최소 크기부터.
SCENARIO_MICRO = {
    "name": "초미니",
    "banks": ["A", "B"],
    "liquidity": {"A": 1, "B": 0},
    "payments": [
        ("A", "B", 1),   # p1
        ("B", "A", 1),   # p2
        ("A", "B", 1),   # p3
    ],
}


# =============================================================
# PART C. 원자 위치 찾기 = 임베딩
# =============================================================
def embed(Q, device=AnalogDevice, seed=0):
    """QUBO 결합 세기에 최대한 가깝도록 원자 좌표를 찾는다."""
    N = len(Q)
    C6 = device.interaction_coeff
    rmin = device.min_atom_distance
    rmax = device.max_radial_distance

    target = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            target[i, j] = target[j, i] = Q[i][j]

    # 음수 목표는 물리적으로 못 만드므로 0으로 잘라낸다 (근사 1)
    target_clipped = np.clip(target, 0, None)
    scale = np.max(target_clipped)
    if scale > 0:
        target_clipped = target_clipped / scale * 20.0   # 장비 범위로 스케일

    def loss(flat):
        pos = flat.reshape(N, 2)
        d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(N)
        inter = C6 / d ** 6
        np.fill_diagonal(inter, 0)
        err = np.sum((inter - target_clipped) ** 2)
        # 장비 제약 위반 벌점
        too_close = np.sum(np.clip(rmin - (d + np.eye(N) * 999), 0, None) ** 2)
        too_far = np.sum(np.clip(np.linalg.norm(pos, axis=1) - rmax, 0, None) ** 2)
        return err + 1e6 * too_close + 1e6 * too_far

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(30):
        x0 = rng.uniform(-rmax / 2, rmax / 2, size=2 * N)
        r = minimize(loss, x0, method="Nelder-Mead",
                     options={"maxiter": 20000, "fatol": 1e-8, "xatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    pos = best.x.reshape(N, 2)

    d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(N)
    achieved = C6 / d ** 6
    np.fill_diagonal(achieved, 0)
    return pos, target, target_clipped, achieved, best.fun


# =============================================================
# PART D. 레이저 시간표 만들고 에뮬레이터 돌리기
# =============================================================
def run_pulser(pos, duration=4000):
    N = len(pos)
    reg = Register.from_coordinates(pos, prefix="q")
    seq = Sequence(reg, AnalogDevice)
    seq.declare_channel("ising", "rydberg_global")

    ch = AnalogDevice.channels["rydberg_global"]
    omega_max = min(ch.max_amp * 0.9, 12.0)
    delta = min(ch.max_abs_detuning * 0.5, 20.0)

    # 단열 통과: 세기는 올렸다 내리고, 디튜닝은 -에서 +로 천천히 민다.
    amp = InterpolatedWaveform(duration, [1e-9, omega_max, 1e-9])
    det = InterpolatedWaveform(duration, [-delta, 0, delta])
    seq.add(Pulse(amp, det, 0), "ising")

    sim = QutipEmulator.from_sequence(seq)
    res = sim.run()
    return res.sample_final_state(N_samples=2000)


# =============================================================
# PART E. 실행
# =============================================================
if __name__ == "__main__":
    print_walls()

    print("\n" + "=" * 66)
    print("PART B~D. 초미니 문제를 실제로 원자에 태워보기")
    print("=" * 66)

    scn = SCENARIO_MICRO
    ok = brute_force(scn)
    truth = max(ok, key=lambda r: (r["value"], r["count"]))
    print(f"  고전 정답: x={truth['bits']} 금액={truth['value']}")

    Q, const, tot, n, sb = build_qubo(scn, 2.0)
    print(f"  QUBO 크기: {tot} 큐빗 (결제 {n} + 슬랙 {tot-n})")

    print("\n  [임베딩 중...]")
    t0 = time.time()
    pos, target, clipped, achieved, err = embed(Q)
    print(f"  소요 {time.time()-t0:.1f}초")
    print("  원자 좌표(마이크로미터):")
    for i, p in enumerate(pos):
        print(f"    q{i}: ({p[0]:7.2f}, {p[1]:7.2f})")

    iu = np.triu_indices(tot, 1)
    scale = clipped[iu].max()
    nrmse = np.sqrt(np.mean((achieved[iu] - clipped[iu])**2)) / scale
    ok_cnt = int((np.abs(achieved[iu] - clipped[iu]) < 0.2 * scale).sum())
    print(f"\n  [임베딩 정확도]")
    print(f"    맞춰야 할 결합 {len(iu[0])}개 중 20% 오차 안에 든 것: {ok_cnt}개")
    print(f"    전체 오차(최대결합 대비): {nrmse*100:.0f}%")
    print(f"    음수 결합 {int((target[iu]<-1e-9).sum())}개는 표현 불가라 0으로 버림")

    print("\n  [에뮬레이터 실행 중...]")
    t0 = time.time()
    counts = run_pulser(pos)
    print(f"  소요 {time.time()-t0:.1f}초")

    print("\n  [측정 결과 상위 5개]")
    for bs, c in sorted(counts.items(), key=lambda kv: -kv[1])[:5]:
        x = tuple(int(b) for b in bs[:n])
        feas, val, cnt, liq, _ = settle(scn, x)
        mark = "가용" if feas else "★위반"
        hit = " <== 고전 정답과 일치" if x == truth["bits"] else ""
        print(f"    {bs}  {c:4d}회  결제부분 x={x} {mark} 금액={val}{hit}")

    # ---------- 몇 개까지 돌아가나 ----------
    print("\n" + "=" * 66)
    print("PART F. 에뮬레이터 한계 실측")
    print("=" * 66)
    for N in [8, 12, 14, 16, 18, 20]:
        coords = np.array([[7 * (i % 5), 7 * (i // 5)] for i in range(N)], float)
        try:
            t0 = time.time()
            reg = Register.from_coordinates(coords, prefix="q")
            seq = Sequence(reg, AnalogDevice)
            seq.declare_channel("ising", "rydberg_global")
            seq.add(Pulse(InterpolatedWaveform(2000, [1e-9, 8, 1e-9]),
                          InterpolatedWaveform(2000, [-10, 0, 10]), 0), "ising")
            QutipEmulator.from_sequence(seq).run()
            print(f"    원자 {N:2d}개 ({2**N:6d}개 상태): {time.time()-t0:6.1f}초")
        except Exception as e:
            print(f"    원자 {N:2d}개: 실패 - {type(e).__name__}: {str(e)[:60]}")
            break