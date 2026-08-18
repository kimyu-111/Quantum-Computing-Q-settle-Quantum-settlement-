"""
Q-Settle 스파이크: IonQ 게이트 방식 QAOA
================================================================
왜 이걸 하는가:
  Pasqal(중성원자)에서 벽 3개를 만났다.
    벽1. 원자는 밀어내기만 한다 -> 음수 결합 40%를 표현 못 함
    벽2. 평면 자유도 2N-3 < 결합 N(N-1)/2 -> 원자 4개부터 근사만 가능
    벽3. 레이저를 전체에 일괄로 쏨 -> 원자별 개별 세기 불가

  게이트 방식은 원자를 '놓는' 게 아니라 게이트를 '순서대로 쏘는' 방식이다.
  결합 하나당 게이트 하나를 쏘면 된다. 위치 개념이 없다.
  => 벽 1,2,3이 전부 사라지는지 실제로 확인한다.

  대신 새로운 대가가 있다. 그 대가가 뭔지 숫자로 재는 게 이 코드의 목적이다.
================================================================
"""
import math
import time
import itertools
import numpy as np
from scipy.optimize import minimize

from braket.circuits import Circuit
from braket.devices import LocalSimulator

# 토이 코드에서 함수만 가져오기 (실행부 제외)
exec(open("qsettle_toy.py", encoding="utf-8").read().split("if __name__")[0])

SIM = LocalSimulator("braket_sv")

# Pasqal 스파이크에서 쓴 것과 동일한 초미니 문제 (비교를 위해 그대로)
SCENARIO_MICRO = {
    "name": "초미니",
    "banks": ["A", "B"],
    "liquidity": {"A": 1, "B": 0},
    "payments": [("A", "B", 1), ("B", "A", 1), ("A", "B", 1)],
}


# =============================================================
# PART 1. QUBO -> 이징(Ising) 변환
# =============================================================
# QUBO 변수는 0/1 이다. 양자 게이트가 다루는 값은 +1/-1 이다.
# 둘을 잇는 다리:  x = (1 - s) / 2      (x=0 -> s=+1,  x=1 -> s=-1)
# 이걸 대입해서 전개하면 아래 h(혼자짜리)와 J(짝짜리)가 나온다.
def qubo_to_ising(Q, const):
    n = len(Q)
    h = np.zeros(n)     # 큐빗 하나에 거는 회전량
    J = {}              # 큐빗 두 개를 엮는 회전량
    off = const         # 어떤 답이든 똑같이 더해지는 상수 (순위에 영향 없음)

    for i in range(n):
        off += Q[i][i] / 2
        h[i] -= Q[i][i] / 2
        for j in range(i + 1, n):
            if abs(Q[i][j]) > 1e-12:
                off += Q[i][j] / 4
                h[i] -= Q[i][j] / 4
                h[j] -= Q[i][j] / 4
                J[(i, j)] = Q[i][j] / 4
    return h, J, off


def ising_energy(h, J, off, bits):
    s = [1 - 2 * b for b in bits]
    e = off + sum(h[i] * s[i] for i in range(len(bits)))
    e += sum(w * s[i] * s[j] for (i, j), w in J.items())
    return e


# =============================================================
# PART 2. QAOA 회로 조립
# =============================================================
# 구조는 아주 단순한 반복이다.
#
#   [시작] 모든 큐빗에 H  -> 모든 답이 똑같은 확률로 섞인 상태
#   [반복 p번]
#       비용층: 정답에 가까운 답의 위상을 감마만큼 돌린다
#       믹서층: 답들을 서로 섞어서 좋은 쪽으로 흐르게 한다 (베타만큼)
#   [끝] 측정 -> 비트열이 나온다
#
# 감마와 베타는 우리가 모른다. 고전 최적화기(COBYLA)가 찾아준다.
# 즉 QAOA는 순수 양자가 아니라 '양자 + 고전' 하이브리드다.

def qaoa_circuit(h, J, n, gammas, betas):
    c = Circuit()

    # 시작: 전부 균등하게 섞기
    for q in range(n):
        c.h(q)

    for gamma, beta in zip(gammas, betas):
        # --- 비용층 ---
        # 짝짜리 항: ZZ 회전. 게이트 방식은 J가 음수여도 그냥 각도가 반대일 뿐.
        # (Pasqal의 벽 1이 여기서 사라진다)
        for (i, j), w in J.items():
            c.zz(i, j, 2 * gamma * w)
        # 혼자짜리 항: Z 회전. 큐빗마다 각도가 달라도 상관없다.
        # (Pasqal의 벽 3이 여기서 사라진다)
        for q in range(n):
            if abs(h[q]) > 1e-12:
                c.rz(q, 2 * gamma * h[q])

        # --- 믹서층 ---
        for q in range(n):
            c.rx(q, 2 * beta)

    return c


def run_qaoa(h, J, off, n, p, shots=2000, seed=0, maxiter=120):
    """감마/베타를 고전 최적화기로 찾고, 최종 회로를 측정한다."""
    history = []

    def expectation(params):
        g, b = params[:p], params[p:]
        circ = qaoa_circuit(h, J, n, g, b)
        counts = SIM.run(circ, shots=shots).result().measurement_counts
        tot_e, tot_c = 0.0, 0
        for bs, c in counts.items():
            bits = [int(x) for x in bs]
            tot_e += ising_energy(h, J, off, bits) * c
            tot_c += c
        val = tot_e / tot_c
        history.append(val)
        return val

    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.uniform(0, np.pi, p),
                         rng.uniform(0, np.pi / 2, p)])
    res = minimize(expectation, x0, method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": 0.3})

    g, b = res.x[:p], res.x[p:]
    circ = qaoa_circuit(h, J, n, g, b)
    counts = SIM.run(circ, shots=shots).result().measurement_counts
    return counts, res, circ, history


# =============================================================
# PART 3. 회로 비용 세기 = 자원 추정의 재료
# =============================================================
def circuit_cost(J, n, p):
    """이 회로가 게이트를 몇 개 쓰는지, 깊이가 얼마인지."""
    zz = len(J) * p                    # 2큐빗 게이트 (비싸고 잘 틀림)
    rz = n * p
    rx = n * p
    h_ = n
    # IonQ는 이온 트랩이라 모든 큐빗끼리 직접 연결된다 (all-to-all).
    # 그래서 SWAP 게이트가 필요 없다. 초전도 방식이면 여기서 SWAP이 폭증한다.
    return dict(two_qubit=zz, one_qubit=rz + rx + h_, total=zz + rz + rx + h_)


# =============================================================
# PART 4. 실행
# =============================================================
if __name__ == "__main__":

    print("=" * 68)
    print("PART A. Pasqal에서 막혔던 것이 게이트에서는 어떻게 되나")
    print("=" * 68)

    for scn in (SCENARIO_MICRO, SCENARIO_TIGHT, SCENARIO_NORMAL):
        Q, const, tot, n, sb = build_qubo(scn, 2.0)
        h, J, off = qubo_to_ising(Q, const)
        neg = sum(1 for w in J.values() if w < 0)
        print(f"\n  [{scn['name']}] 큐빗 {tot}개")
        print(f"    결합 {len(J)}개 중 음수 {neg}개 ({neg/len(J)*100:.0f}%)")
        print(f"    Pasqal: 음수 {neg}개 표현 불가 -> 0으로 버려야 함")
        print(f"    IonQ  : 음수 = ZZ 회전 각도가 반대 방향일 뿐. 전부 표현 가능")

    print("\n  [벽 2 - 배치 자유도] IonQ는 '배치'라는 개념이 없음.")
    print("    이온이 일렬로 갇혀 있고 레이저로 원하는 쌍을 직접 겨냥한다.")
    print("    결합 N(N-1)/2개를 전부 독립적으로 지정 가능. 과잉결정 문제 없음.")

    # ---------------------------------------------------------
    print("\n" + "=" * 68)
    print("PART B. 초미니 문제 - Pasqal이 틀렸던 그 문제")
    print("=" * 68)

    scn = SCENARIO_MICRO
    ok = brute_force(scn)
    truth = max(ok, key=lambda r: (r["value"], r["count"]))
    Q, const, tot, n, sb = build_qubo(scn, 2.0)
    h, J, off = qubo_to_ising(Q, const)

    # 진짜 최저 에너지 (전수탐색)
    all_e = sorted((ising_energy(h, J, off, z), z)
                   for z in itertools.product([0, 1], repeat=tot))
    gs_e, gs_z = all_e[0]
    print(f"  고전 정답: x={truth['bits']} 금액={truth['value']}억")
    print(f"  QUBO 최저에너지 {gs_e:.2f} 에서의 결제부분 x={tuple(gs_z[:n])}")
    print(f"  Pasqal 결과: x=(0,1,1) 금액 2억  <- 틀림 (음수결합 8개 버려서)")

    print("\n  [QAOA p 스윕]  p = 반복 층 수")
    print(f"  {'p':>2} {'최적화시간':>9} {'결제정답':>8} {'규칙준수':>8} {'완전일치':>8} "
          f"{'2큐빗':>8} {'깊이':>7}")
    results = {}
    for p in [1, 2, 3, 4, 6]:
        t0 = time.time()
        counts, res, circ, hist = run_qaoa(h, J, off, tot, p, shots=2000, seed=1)
        dt = time.time() - t0
        total = sum(counts.values())
        exact = sum(c for bs, c in counts.items()
                    if tuple(int(x) for x in bs) == tuple(gs_z))
        # 실제로 중요한 건 결제 결정 부분. 슬랙은 달라도 상관없다.
        pay_ok = sum(c for bs, c in counts.items()
                     if tuple(int(x) for x in bs[:n]) == truth["bits"])
        feas_r = sum(c for bs, c in counts.items()
                     if settle(scn, [int(x) for x in bs[:n]])[0])
        cost = circuit_cost(J, tot, p)
        results[p] = (pay_ok / total, cost, counts, exact / total, feas_r / total)
        print(f"  {p:>2} {dt:>8.1f}초 {pay_ok/total*100:>7.1f}% "
              f"{feas_r/total*100:>7.1f}% {exact/total*100:>7.1f}% "
              f"{cost['two_qubit']:>8,} {circ.depth:>7,}")

    print("\n  [가장 좋았던 p의 측정 결과 상위 5개]")
    best_p = max(results, key=lambda k: results[k][0])
    for bs, c in sorted(results[best_p][2].items(), key=lambda kv: -kv[1])[:5]:
        x = tuple(int(v) for v in bs[:n])
        feas, val, cnt, liq, _ = settle(scn, x)
        mark = "가용" if feas else "★위반"
        hit = " <== 정답" if x == truth["bits"] else ""
        print(f"    {bs} {c:5d}회  x={x} {mark} 금액={val}억{hit}")

    # ---------------------------------------------------------
    print("\n" + "=" * 68)
    print("PART C. 무작위 추측과 비교 - 정말 의미가 있나")
    print("=" * 68)
    feas_states = [z for z in itertools.product([0, 1], repeat=tot)
                   if settle(scn, z[:n])[0]]
    print(f"  전체 상태 {2**tot}개 중 무작위로 정답 뽑을 확률: {1/2**tot*100:.2f}%")
    rand_pay = len([z for z in itertools.product([0,1], repeat=n)
                    if z == truth["bits"]]) / 2**n
    print(f"  결제 결정만 보면 무작위 정답률: {rand_pay*100:.1f}%")
    for p in sorted(results):
        r = results[p][0]
        print(f"    p={p}: {r*100:5.1f}%  = 무작위 대비 {r/rand_pay:5.2f}배")

    # ---------------------------------------------------------
    print("\n" + "=" * 68)
    print("PART D. 자원 추정 - 산업 규모로 키우면")
    print("=" * 68)
    print("  QUBO 결합 수는 큐빗 수의 제곱에 비례한다(밀도 약 45%).")
    print("  2큐빗 게이트 = 결합 수 x p")
    print()
    print(f"  {'결제건수':>9} {'큐빗':>8} {'결합':>12} {'2큐빗게이트(p=3)':>18} {'IonQ 실행시간':>14}")
    IONQ_2Q_TIME = 600e-6      # IonQ Forte 2큐빗 게이트 시간, 초 (추정치)
    IONQ_2Q_ERR = 0.005        # 2큐빗 게이트 오류율 (추정치)
    for M, B in [(3, 2), (4, 3), (100, 10), (1000, 20), (100000, 50)]:
        slack = B * math.ceil(math.log2(10 ** 9))
        Nq = M + slack
        links = int(Nq * (Nq - 1) / 2 * 0.45)
        g2 = links * 3
        t = g2 * IONQ_2Q_TIME
        if t < 60:
            ts = f"{t:.1f}초"
        elif t < 3600:
            ts = f"{t/60:.0f}분"
        elif t < 86400:
            ts = f"{t/3600:.0f}시간"
        else:
            ts = f"{t/86400:,.0f}일"
        print(f"  {M:>9,} {Nq:>8,} {links:>12,} {g2:>18,} {ts:>14}")

    print("\n  [게이트 오류 누적]")
    print("  게이트 하나가 성공할 확률이 99.5%라면, 회로 전체 성공 확률은")
    print("  0.995^(게이트수). 게이트가 늘면 지수적으로 0에 수렴한다.")
    print(f"  {'2큐빗게이트수':>14} {'회로 성공확률':>16}")
    for g2 in [10, 100, 1000, 10000, 100000]:
        pr = (1 - IONQ_2Q_ERR) ** g2
        print(f"  {g2:>14,} {pr:>15.2e}")
    print("\n  => 오류 보정 없이는 게이트 수천 개가 사실상 상한.")
    print("     이게 '언제부터 의미 있나' 질문의 정량적 답이다.")

    # ---------------------------------------------------------
    print("\n" + "=" * 68)
    print("PART E. 재현성 - 시드를 바꾸면 결과가 유지되나")
    print("=" * 68)
    print("  (같은 문제, 같은 p, 시작점만 다름. 무작위 기준선 12.5%)")
    print(f"  {'p':>2} " + " ".join(f"{'시드'+str(s):>8}" for s in range(5))
          + f"{'평균':>9}{'최악':>9}")
    for p in [1, 2, 3, 4, 6]:
        rs = []
        for seed in range(5):
            counts, _, _, _ = run_qaoa(h, J, off, tot, p, shots=1500, seed=seed)
            t = sum(counts.values())
            pay = sum(c for bs, c in counts.items()
                      if tuple(int(x) for x in bs[:n]) == truth["bits"])
            rs.append(pay / t)
        print(f"  {p:>2} " + " ".join(f"{r*100:7.1f}%" for r in rs)
              + f"{np.mean(rs)*100:8.1f}%{min(rs)*100:8.1f}%")
    print("\n  => 시드 하나짜리 결과로 'p가 최적'이라고 쓰면 안 된다.")
    print("     반복 실행 + 신뢰구간이 의무인 이유.")