"""
Q-Settle 자원 추정 (Resource Estimation)
================================================================
모든 하드웨어 수치는 제조사 공식 자료 또는 제조사 논문에서 가져왔다.
추정치는 [추정] 표시를 달았다.

--- 출처 ---
[IonQ-1] IonQ 공식 Forte 사양 페이지 (ionq.com/quantum-systems/forte)
         큐빗 36개 / 1큐빗 게이트 오류 0.02% / 2큐빗 게이트 오류 0.4%
         / SPAM 오류 0.5% / all-to-all 연결
[IonQ-2] Chen et al., "Benchmarking a trapped-ion quantum computer with
         30 qubits", arXiv:2308.05071 (IonQ 저자진)
         2큐빗 게이트 평균 소요 900 마이크로초 / 1큐빗 게이트 110 마이크로초
         2큐빗 DRB 오류 중앙값 0.464%, 10분위 0.345%, 90분위 0.996%, 최량 0.278%
         #AQ 29 통과 = 2큐빗 게이트 841개(=29^2)까지 유의미한 결과
         회로 1개당 25개 변형(variant)으로 오류 완화
[Pasqal] Pulser 라이브러리 내 Pasqal 공식 장비 정의 (pulser.devices)
         AnalogDevice: 최대 원자 80개 / 최소 간격 5um / 최대 반경 38um
         / 상호작용 계수 C6 = 865723.02 / 개별 원자 조절 채널 0개
================================================================
"""
import math

# ---------- 공식 수치 (하드코딩 금지, 전부 출처 있음) ----------
IONQ = dict(
    name="IonQ Forte",
    qubits=36,                    # [IonQ-1]
    err_2q=0.004,                 # [IonQ-1] 0.4%
    err_2q_median=0.0464,         # [IonQ-2] DRB 중앙값 (사양표보다 보수적)
    err_2q_best=0.00278,          # [IonQ-2] 최량 관측
    err_1q=0.0002,                # [IonQ-1] 0.02%
    err_spam=0.005,               # [IonQ-1] 0.5%
    t_2q=900e-6,                  # [IonQ-2] 900 마이크로초
    t_1q=110e-6,                  # [IonQ-2] 110 마이크로초
    aq_2q_ceiling=841,            # [IonQ-2] #AQ 29 -> 29^2
    variants=25,                  # [IonQ-2] 오류 완화용 회로 변형 수
)

PASQAL = dict(
    name="Pasqal AnalogDevice",
    atoms=80,                     # [Pasqal]
    min_dist=5.0,                 # [Pasqal] 마이크로미터
    max_radius=38.0,              # [Pasqal]
    dmm_channels=0,               # [Pasqal] 개별 원자 조절 불가
)


# ---------- 우리 문제의 크기 공식 ----------
def problem_size(n_payments, n_banks, max_amount=10 ** 9, density=0.45):
    """결제 건수와 은행 수 -> 필요 큐빗 / 결합 수

    큐빗 = 결제 변수 + 슬랙 변수
      슬랙: 잔고>=0 이라는 부등식 제약 1개당 log2(최대잔고) 비트
    결합: 같은 은행을 거치는 결제끼리 전부 엮인다.
      density 0.45 는 토이 실측값 (평시 48%, 충격 44%)
    """
    slack = n_banks * math.ceil(math.log2(max_amount + 1))
    nq = n_payments + slack
    links = int(nq * (nq - 1) / 2 * density)
    return nq, links, slack


def circuit_cost(links, nq, p):
    """QAOA 회로 1개의 게이트 수"""
    two_q = links * p
    one_q = 2 * nq * p + nq          # RZ + RX 각 층마다, 시작 H
    return two_q, one_q


def runtime(two_q, one_q, shots, hw=IONQ, use_variants=True):
    """회로 1회 실행 시간 (초). 큐 대기·컴파일 시간은 제외."""
    per_circuit = two_q * hw["t_2q"] + one_q * hw["t_1q"]
    mult = hw["variants"] if use_variants else 1
    return per_circuit * shots * mult


def fidelity(two_q, one_q, nq, hw=IONQ, err_key="err_2q"):
    """오류 보정 없이 회로 전체가 성공할 확률"""
    return ((1 - hw[err_key]) ** two_q
            * (1 - hw["err_1q"]) ** one_q
            * (1 - hw["err_spam"]) ** nq)


def fmt_time(t):
    if t < 1: return f"{t*1000:.0f}ms"
    if t < 60: return f"{t:.1f}초"
    if t < 3600: return f"{t/60:.1f}분"
    if t < 86400: return f"{t/3600:.1f}시간"
    if t < 86400 * 365: return f"{t/86400:,.0f}일"
    return f"{t/86400/365:,.0f}년"


# =============================================================
if __name__ == "__main__":
    P = 3       # QAOA 층 수
    SHOTS = 1000

    print("=" * 74)
    print("1. 하드웨어 공식 사양")
    print("=" * 74)
    print(f"  IonQ Forte  : 큐빗 {IONQ['qubits']}개 / 2큐빗 오류 "
          f"{IONQ['err_2q']*100:.1f}% / 2큐빗 게이트 {IONQ['t_2q']*1e6:.0f}마이크로초")
    print(f"                all-to-all 연결 (SWAP 게이트 불필요)")
    print(f"                #AQ 29 = 2큐빗 게이트 {IONQ['aq_2q_ceiling']}개까지 유의미")
    print(f"  Pasqal Analog: 원자 {PASQAL['atoms']}개 / 2차원 평면 배치")
    print(f"                개별 원자 조절 채널 {PASQAL['dmm_channels']}개")

    print("\n" + "=" * 74)
    print("2. 문제 크기 -> 필요 자원")
    print("=" * 74)
    print(f"  (QAOA p={P}, 샷 {SHOTS}, 결합 밀도 45%는 토이 실측)")
    print(f"\n  {'결제':>8} {'은행':>5} {'큐빗':>8} {'2큐빗게이트':>12} "
          f"{'실행시간':>10} {'성공확률':>12}")
    cases = [(3, 2), (8, 4), (30, 5), (100, 10), (1000, 20),
             (10000, 30), (100000, 50)]
    for m, b in cases:
        nq, links, _ = problem_size(m, b)
        g2, g1 = circuit_cost(links, nq, P)
        t = runtime(g2, g1, SHOTS)
        f = fidelity(g2, g1, nq)
        fs = f"{f*100:.1f}%" if f > 1e-4 else f"{f:.1e}"
        print(f"  {m:>8,} {b:>5} {nq:>8,} {g2:>12,} {fmt_time(t):>10} {fs:>12}")

    print("\n" + "=" * 74)
    print("3. 세 개의 벽 - 어디서 먼저 막히나")
    print("=" * 74)

    # 벽 A: 큐빗 수
    print(f"\n  [벽 A] IonQ Forte 큐빗 {IONQ['qubits']}개")
    for b in [2, 5, 10, 20]:
        _, _, slack = problem_size(0, b)
        room = IONQ["qubits"] - slack
        print(f"    은행 {b:>2}개 -> 슬랙이 {slack:>2}개 차지 -> "
              f"결제 변수로 쓸 수 있는 건 {max(0,room):>2}개")

    # 벽 B: 회로 크기 (제조사 벤치마크 상한)
    print(f"\n  [벽 B] 2큐빗 게이트 {IONQ['aq_2q_ceiling']}개 (제조사 #AQ 벤치마크 상한)")
    for p in [1, 2, 3, 6]:
        lo, hi = 2, 2000
        while lo < hi:
            mid = (lo + hi) // 2
            links = int(mid * (mid - 1) / 2 * 0.45)
            if links * p > IONQ["aq_2q_ceiling"]:
                hi = mid
            else:
                lo = mid + 1
        print(f"    p={p}: 큐빗 {lo-1}개까지 (그 이상은 제조사도 "
              f"유의미한 결과를 보장 안 함)")

    # 벽 C: 결합 밀도 (Pasqal)
    print(f"\n  [벽 C] Pasqal 평면 배치 자유도")
    print(f"    원자 N개 배치 자유도 2N-3 vs 맞춰야 할 결합 N(N-1)/2")
    print(f"    N=4 부터 자유도 부족. 정확한 임베딩은 원자 3개가 마지막.")
    print(f"    + 우리 QUBO 음수 결합 약 40%는 밀어내는 힘으로 표현 불가.")

    print("\n" + "=" * 74)
    print("4. 결론 - 교차점")
    print("=" * 74)
    nq_lim = 36
    for b in [2, 3, 5]:
        _, _, slack = problem_size(0, b)
        m_lim = nq_lim - slack
        if m_lim > 0:
            nq, links, _ = problem_size(m_lim, b)
            g2, _ = circuit_cost(links, nq, P)
            print(f"  은행 {b}개 기준 현재 IonQ Forte 상한: 결제 약 {m_lim}건 "
                  f"(큐빗 {nq}, 2큐빗 게이트 {g2:,})")
    print(f"\n  실제 BOK-Wire+ 규모는 하루 수만~수십만 건 [수치 확인 필요].")
    print(f"  => 현재 하드웨어와 산업 규모 사이에 약 3~4자릿수 격차.")

    print("\n" + "=" * 74)
    print("5. 오류 보정을 넣으면 - 격차가 좁혀지나")
    print("=" * 74)
    print("  논리 큐빗 1개를 만드는 데 필요한 물리 큐빗 수는 오류율에 따라 다르다.")
    print("  IonQ는 오류율이 낮아 다른 방식보다 적게 든다고 주장 [IonQ-1].")
    print("  구체적 배수는 부호(code)와 목표 오류율에 따라 달라진다. 모르겠습니다.")
    print("  -> 이 자리는 멘토링에서 물어 채울 항목.")
    print(f"\n  참고: IonQ 로드맵은 2030년 물리 큐빗 200만 개를 목표로 제시 [기사].")
    print(f"        200만 물리 큐빗 / 논리 큐빗 1개당 물리 큐빗 X개")
    for x in [100, 1000, 10000]:
        logical = 2_000_000 // x
        print(f"          X={x:>6,} -> 논리 큐빗 {logical:>6,}개 "
              f"-> 결제 약 {max(0, logical-160):,}건 (은행 5개 기준)")

    print("\n" + "=" * 74)
    print("6. 【핵심 발견】 큐빗을 잡아먹는 건 결제 건수가 아니라 '금액 정밀도'")
    print("=" * 74)
    print("  슬랙 비트 = 은행 수 x log2(최대잔고 / 최소단위)")
    print("  즉 '얼마나 잘게 쪼개서 계산하느냐'가 큐빗 수를 결정한다.")
    print("\n  은행 5개, 최대잔고 1조원 가정:")
    print(f"  {'최소단위':>12} {'은행당 비트':>10} {'슬랙 총계':>10} "
          f"{'결제 30건일 때 큐빗':>18}")
    TOT = 10 ** 12
    for unit, label in [(1, "1원"), (10**4, "1만원"), (10**6, "100만원"),
                        (10**8, "1억원"), (10**9, "10억원"), (10**10, "100억원")]:
        bits = math.ceil(math.log2(TOT // unit + 1))
        slack = 5 * bits
        print(f"  {label:>12} {bits:>10} {slack:>10} {30+slack:>18}")
    print("\n  => 1원 단위로 풀면 큐빗 230개. 1억원 단위면 100개. 100억원 단위면 65개.")
    print("     결제 건수는 그대로인데 큐빗이 3배 넘게 차이난다.")
    print("     '정밀도를 얼마나 포기할 것인가'가 양자 실행 가능성을 좌우한다.")
    print("     이건 고전 컴퓨터에는 없는 제약이다. (고전은 그냥 float를 쓴다)")

    print("\n" + "=" * 74)
    print("7. 그래서 현재 하드웨어로 가능한 최대 문제")
    print("=" * 74)
    print(f"  IonQ Forte 큐빗 {IONQ['qubits']}개, p=3 기준 게이트 상한도 큐빗 35개")
    print(f"  => 실질 상한 35큐빗")
    print(f"\n  {'은행':>4} {'최소단위':>10} {'슬랙':>6} {'가능 결제건수':>14}")
    for b in [2, 3, 5]:
        for unit, label in [(10**8, "1억원"), (10**10, "100억원"),
                            (10**11, "1000억원")]:
            bits = math.ceil(math.log2(10**12 // unit + 1))
            slack = b * bits
            room = 35 - slack
            mark = f"{room}건" if room > 0 else "불가능"
            print(f"  {b:>4} {label:>10} {slack:>6} {mark:>14}")