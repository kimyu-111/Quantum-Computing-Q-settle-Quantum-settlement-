"""
Q-Settle 토이 문제 (스파이크 Step 1)
================================================================
목적: 양자를 만지기 전에, 문제 자체를 손으로 만져본다.
      여기서 나온 답이 앞으로 모든 양자 결과의 '정답지'가 된다.

읽는 순서: PART 1 -> 7. 각 PART 끝의 [인사이트] 주석이 핵심.
================================================================
"""
import itertools
import math
import random

# =============================================================
# PART 1. 문제 정의
# =============================================================
# 은행이 서로 돈을 보낸다. 각 은행은 시작 보유금(유동성)이 있다.
# 결제 1건마다 "지금 처리(1) / 대기(0)" 를 고른다.
# 규칙: 모든 처리를 동시에 반영했을 때, 어떤 은행도 잔고가 마이너스면 안 된다.
#
# 단위: 억원. 실제 규모는 나중에 곱하면 되므로 지금은 작은 수로.

SCENARIO_NORMAL = {
    "name": "평시",
    "banks": ["A", "B", "C"],
    "liquidity": {"A": 3, "B": 3, "C": 3},
    "payments": [
        ("A", "B", 5),   # p1
        ("B", "C", 3),   # p2
        ("C", "A", 4),   # p3
        ("A", "C", 2),   # p4
    ],
}

# 같은 결제망인데 보유금만 1억으로 쪼그라든 경우.
# 이 시나리오가 중요한 이유: '전부 처리'가 불가능해진다.
# 즉 제약이 실제로 답을 바꾼다 -> 벌점 실험이 의미를 갖는다.
SCENARIO_TIGHT = {
    "name": "유동성 부족",
    "banks": ["A", "B", "C"],
    "liquidity": {"A": 1, "B": 1, "C": 1},
    "payments": [
        ("A", "B", 5),
        ("B", "C", 3),
        ("C", "A", 4),
        ("A", "C", 2),
    ],
}

# 장애 복구 직후: 밀린 물량이 쌓였고, 큰 건과 작은 건이 섞여 있다.
# A는 순환거래에도 참여하면서 D에게 여러 건을 보내야 하는 병목 은행.
SCENARIO_SHOCK = {
    "name": "장애 복구 직후",
    "banks": ["A", "B", "C", "D"],
    "liquidity": {"A": 5, "B": 1, "C": 1, "D": 1},
    "payments": [
        ("A", "B", 5),   # p1  \
        ("B", "C", 5),   # p2   >  A->B->C->A 완전 순환
        ("C", "A", 5),   # p3  /
        ("A", "D", 5),   # p4     큰 건 1개
        ("A", "D", 1),   # p5  \
        ("A", "D", 1),   # p6   >  작은 건 4개
        ("A", "D", 1),   # p7  |
        ("A", "D", 1),   # p8  /
    ],
}


def settle(scn, bits):
    """선택된 결제를 동시에 반영하고 결과를 돌려준다."""
    bal = dict(scn["liquidity"])
    for x, (src, dst, val) in zip(bits, scn["payments"]):
        if x:
            bal[src] -= val
            bal[dst] += val
    feasible = all(v >= 0 for v in bal.values())
    settled_value = sum(x * p[2] for x, p in zip(bits, scn["payments"]))
    settled_count = sum(bits)
    # 유동성 사용량 = 각 은행이 실제로 까먹은 금액의 합 (순유출)
    liq_used = sum(max(0, scn["liquidity"][b] - bal[b]) for b in scn["banks"])
    return feasible, settled_value, settled_count, liq_used, bal


# =============================================================
# PART 2. 전수 탐색 = 정답지 만들기
# =============================================================
def brute_force(scn, verbose=True):
    n = len(scn["payments"])
    results = []
    for bits in itertools.product([0, 1], repeat=n):
        feas, val, cnt, liq, bal = settle(scn, bits)
        results.append(dict(bits=bits, feasible=feas, value=val,
                            count=cnt, liq=liq, bal=bal))
    ok = [r for r in results if r["feasible"]]

    if verbose:
        print(f"\n{'='*64}\n[{scn['name']}] 결제 {n}건 -> 조합 2^{n} = {2**n}가지")
        print(f"{'='*64}")
        print(f"  제약을 지키는 조합: {len(ok)}개 ({len(ok)/2**n*100:.0f}%)")
        best_v = max(ok, key=lambda r: (r["value"], r["count"]))
        best_c = max(ok, key=lambda r: (r["count"], r["value"]))
        print(f"  금액 최대: {best_v['bits']} -> {best_v['value']}억 / "
              f"{best_v['count']}건 / 유동성 {best_v['liq']}억")
        print(f"  건수 최대: {best_c['bits']} -> {best_c['value']}억 / "
              f"{best_c['count']}건 / 유동성 {best_c['liq']}억")
        if best_v["bits"] != best_c["bits"]:
            print("  >>> 두 목표의 정답이 다르다. 하나의 '최적해'는 존재하지 않는다.")
    return ok


# -------- 개별로는 안 되는데 묶으면 되는가? (넷팅 확인) --------
def check_netting(scn):
    n = len(scn["payments"])
    print("\n  [단독 처리 가능 여부]")
    for i, (s, d, v) in enumerate(scn["payments"]):
        bits = [0] * n
        bits[i] = 1
        feas, *_ = settle(scn, bits)
        print(f"    p{i+1} {s}->{d} {v}억 단독: {'가능' if feas else '불가능'}")
    # 순환 3건만
    if len(scn["payments"]) >= 3:
        bits = [1, 1, 1] + [0] * (n - 3)
        feas, val, cnt, liq, _ = settle(scn, bits)
        print(f"    p1+p2+p3 동시(순환): {'가능' if feas else '불가능'} "
              f"-> {val}억 이동, 유동성 {liq}억 사용")
        # [인사이트 1] 개별로는 막히는데 묶으면 뚫린다.
        #   이게 실제 중앙은행이 쓰는 유동성 절약 장치(LSM)의 원리.
        #   그리고 '어떤 묶음을 고를까'가 바로 조합 최적화 문제.


# =============================================================
# PART 3. 파레토 프론티어 = 목표가 둘일 때의 '균형선'
# =============================================================
def pareto(ok):
    """금액은 크게, 유동성은 적게. 둘 다 더 나은 해가 없는 점만 남긴다."""
    front = []
    for r in ok:
        dominated = any(
            (o["value"] >= r["value"] and o["liq"] <= r["liq"]) and
            (o["value"] > r["value"] or o["liq"] < r["liq"])
            for o in ok
        )
        if not dominated:
            front.append(r)
    front.sort(key=lambda r: r["liq"])
    seen, dedup = set(), []
    for r in front:
        key = (r["value"], r["liq"])
        if key not in seen:
            seen.add(key); dedup.append(r)
    front = dedup
    print("\n  [파레토 프론티어: 금액↑ / 유동성↓]  (동률 조합은 1개만 표시)")
    for r in front:
        print(f"    유동성 {r['liq']}억 투입 -> {r['value']}억 결제 "
              f"({r['count']}건)  x={r['bits']}")
    # [인사이트 2] 휴리스틱은 이 선 위의 '점 하나'만 준다.
    #   운영자가 "지금은 유동성을 아끼자"고 판단하려면 선 전체가 필요하다.
    return front


# =============================================================
# PART 4. QUBO 만들기 - 여기서 진짜 문제가 드러난다
# =============================================================
# QUBO = 0/1 변수들의 2차식 하나로 문제를 몽땅 바꾼 형태.
# 양자 컴퓨터(QAOA, 어닐링)는 이 형태만 먹는다.
#
# 문제: 우리 제약은 "잔고 >= 0" 이라는 부등식이다.
#       QUBO는 부등식을 직접 못 쓴다. 등식만 제곱해서 벌점으로 넣을 수 있다.
# 해법: 여유분(slack) 변수를 넣어 부등식을 등식으로 바꾼다.
#       잔고 >= 0   ->   잔고 - s = 0,  s >= 0
#       s는 정수라 이진수로 쪼갠다: s = y0*1 + y1*2 + y2*4 + ...
#       => 은행 1개당 추가 큐빗 여러 개. 이게 자원 추정의 핵심.

def build_qubo(scn, penalty):
    banks, pays = scn["banks"], scn["payments"]
    n = len(pays)

    # 각 은행이 가질 수 있는 최대 잔고 -> 슬랙에 필요한 비트 수
    max_bal = {b: scn["liquidity"][b] + sum(v for s, d, v in pays if d == b)
               for b in banks}
    slack_bits = {b: max(1, math.ceil(math.log2(max_bal[b] + 1))) for b in banks}

    # 변수 인덱스: 0..n-1 은 결제, 그 뒤가 슬랙
    idx, cur = {}, n
    for b in banks:
        for k in range(slack_bits[b]):
            idx[(b, k)] = cur
            cur += 1
    total_vars = cur

    Q = [[0.0] * total_vars for _ in range(total_vars)]
    const = 0.0

    # --- 목적항: 미결제 금액을 최소화 = sum v_i * (1 - x_i) ---
    for i, (s, d, v) in enumerate(pays):
        const += v
        Q[i][i] -= v

    # --- 제약항: penalty * (잔고_b - s_b)^2 ---
    # 잔고_b = L_b + sum(들어오는 v*x) - sum(나가는 v*x)
    for b in banks:
        terms = []                      # (변수인덱스, 계수)
        c0 = float(scn["liquidity"][b])  # 상수항
        for i, (s, d, v) in enumerate(pays):
            if d == b:
                terms.append((i, +v))
            if s == b:
                terms.append((i, -v))
        for k in range(slack_bits[b]):
            terms.append((idx[(b, k)], -(2 ** k)))

        # (c0 + sum a_j z_j)^2 를 전개
        const += penalty * c0 * c0
        for j, a in terms:
            Q[j][j] += penalty * (2 * c0 * a + a * a)   # z^2 = z 이므로
        for u in range(len(terms)):
            for w in range(u + 1, len(terms)):
                j1, a1 = terms[u]
                j2, a2 = terms[w]
                lo, hi = min(j1, j2), max(j1, j2)
                Q[lo][hi] += penalty * 2 * a1 * a2

    return Q, const, total_vars, n, slack_bits

def print_qubo_matrix(scn, penalty=1.0):
    Q, const, total_vars, n, slack_bits = build_qubo(scn, penalty)

    # 변수 이름 생성
    names = [f"x{i+1}" for i in range(n)]
    for b in scn["banks"]:
        for k in range(slack_bits[b]):
            names.append(f"s_{b}{k}")

    print("\n" + "=" * 80)
    print(f"[QUBO Matrix] {scn['name']}")
    print("=" * 80)
    print(f"Penalty      : {penalty}")
    print(f"Variables    : {total_vars}")
    print(f"Constant term: {const:.2f}")

    print("\nVariable Order")
    for i, name in enumerate(names):
        print(f"{i:2d} : {name}")

    print("\nQ Matrix")

    # Header
    print("      ", end="")
    for name in names:
        print(f"{name:>8}", end="")
    print()

    # Matrix
    for i in range(total_vars):
        print(f"{names[i]:>6}", end="")
        for j in range(total_vars):
            print(f"{Q[i][j]:8.1f}", end="")
        print()
def energy(Q, const, z):
    e = const
    m = len(z)
    for i in range(m):
        if z[i]:
            e += Q[i][i]
            for j in range(i + 1, m):
                if z[j]:
                    e += Q[i][j]
    return e

import networkx as nx
import matplotlib.pyplot as plt


def draw_qubo_graph(scn, penalty=1.0):

    Q, const, total_vars, n, slack_bits = build_qubo(scn, penalty)

    names = [f"x{i+1}" for i in range(n)]

    for b in scn["banks"]:
        for k in range(slack_bits[b]):
            names.append(f"s_{b}{k}")

    G = nx.Graph()

    # 노드 생성
    for name in names:
        G.add_node(name)

    # Edge 생성
    for i in range(total_vars):
        for j in range(i+1, total_vars):
            if abs(Q[i][j]) > 1e-9:
                G.add_edge(
                    names[i],
                    names[j],
                    weight=Q[i][j]
                )

    # 색상
    colors = []

    for name in names:
        if name.startswith("x"):
            colors.append("tomato")
        else:
            colors.append("skyblue")

    plt.figure(figsize=(14,10))

    pos = nx.spring_layout(
        G,
        seed=42,
        k=0.8
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=colors,
        node_size=700
    )

    nx.draw_networkx_labels(
        G,
        pos,
        font_size=10
    )

    nx.draw_networkx_edges(
        G,
        pos,
        width=1.5
    )

    plt.title(f"QUBO Interaction Graph ({scn['name']})")
    plt.axis("off")
    plt.show()
# =============================================================
# PART 5. QUBO가 원래 문제와 같은 답을 내는지 검증
# =============================================================
def verify_qubo(scn, penalty, quiet=False):
    Q, const, tot, n, sb = build_qubo(scn, penalty)
    best_e, best_z = float("inf"), None
    for z in itertools.product([0, 1], repeat=tot):
        e = energy(Q, const, z)
        if e < best_e:
            best_e, best_z = e, z
    x = best_z[:n]
    feas, val, cnt, liq, _ = settle(scn, x)
    if not quiet:
        print(f"    벌점 {penalty:6.1f} -> QUBO 최적 x={x} "
              f"{'가용' if feas else '★제약위반★'} 금액={val}억 (에너지 {best_e:.1f})")
    return x, feas, val, tot, n, sb


# =============================================================
# PART 6. 간이 시뮬레이티드 어닐링 (고전 기준선 예습)
# =============================================================
def anneal(Q, const, tot, iters=200000, seed=0):
    rng = random.Random(seed)
    z = [rng.randint(0, 1) for _ in range(tot)]
    e = energy(Q, const, z)
    best_e, best_z = e, z[:]
    T0, T1 = 50.0, 0.01
    for t in range(iters):
        T = T0 * (T1 / T0) ** (t / iters)
        i = rng.randrange(tot)
        z[i] ^= 1
        e2 = energy(Q, const, z)
        if e2 <= e or rng.random() < math.exp((e - e2) / T):
            e = e2
            if e < best_e:
                best_e, best_z = e, z[:]
        else:
            z[i] ^= 1
    return best_z, best_e


# =============================================================
# PART 7. 실행
# =============================================================
if __name__ == "__main__":

    # ---------- 평시 ----------
    ok_n = brute_force(SCENARIO_NORMAL)
    check_netting(SCENARIO_NORMAL)
    pareto(ok_n)

    # ---------- 유동성 부족 ----------
    ok_t = brute_force(SCENARIO_TIGHT)
    pareto(ok_t)

    # ---------- 충격 ----------
    ok_s = brute_force(SCENARIO_SHOCK)
    check_netting(SCENARIO_SHOCK)
    pareto(ok_s)

    # ---------- QUBO 변환 비용 ----------
    print(f"\n{'='*64}\n[QUBO 변환 비용] 부등식 제약의 대가\n{'='*64}")
    for scn in (SCENARIO_NORMAL, SCENARIO_TIGHT, SCENARIO_SHOCK):
        _, _, tot, n, sb = build_qubo(scn, 1.0)
        print(f"  {scn['name']:10s} 결제 {n}건 -> 큐빗 {tot}개 "
              f"(결제 {n} + 슬랙 {tot-n}), 배율 {tot/n:.1f}x   슬랙내역 {sb}")

    # ---------- 벌점 가중치 실험 ----------
    print(f"\n{'='*64}\n[벌점 가중치] 얼마나 세게 때려야 하나\n{'='*64}")
    print("  '유동성 부족' 시나리오. 원문제 정답 = (1,1,1,0), 금액 12억")
    print("  (전부 처리하면 규칙 위반이므로, 벌점이 답을 좌우한다)")
    for p_ in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 5.0]:
        verify_qubo(SCENARIO_TIGHT, p_)

    # ---------- 에너지 격차 ----------
    print(f"\n{'='*64}\n[에너지 격차] 벌점을 키우면 왜 곤란해지나\n{'='*64}")
    import itertools as it
    for p_ in [0.5, 5.0, 50.0, 500.0]:
        Q, const, tot, n, _ = build_qubo(SCENARIO_TIGHT, p_)
        es = sorted(energy(Q, const, z) for z in it.product([0,1], repeat=tot))
        span = es[-1] - es[0]
        gap = es[1] - es[0]
        print(f"    벌점 {p_:6.1f} | 전체 에너지 폭 {span:10.1f} | "
              f"1등-2등 격차 {gap:7.2f} | 비율 {gap/span*100:6.3f}%")

    # ---------- 어닐링 ----------
    print(f"\n{'='*64}\n[어닐링] 충격 시나리오를 전수탐색 없이 풀기\n{'='*64}")
    Q, const, tot, n, _ = build_qubo(SCENARIO_SHOCK, 2.0)
    for seed in range(5):
        z, e = anneal(Q, const, tot, seed=seed)
        x = z[:n]
        feas, val, cnt, liq, _ = settle(SCENARIO_SHOCK, x)
        print(f"    시드{seed}: x={x} {'가용' if feas else '★위반★'} "
              f"금액={val}억 건수={cnt}")
    print("  (전수탐색 정답: 금액최대 20억)")

    # ---------- QUBO 밀도 = 진짜 병목 ----------
    print(f"\n{'='*64}\n[QUBO 밀도] 큐빗 수보다 무서운 것\n{'='*64}")
    for scn in (SCENARIO_NORMAL, SCENARIO_SHOCK):
        Q, const, tot, n, _ = build_qubo(scn, 1.0)
        links = sum(1 for i in range(tot) for j in range(i+1, tot)
                    if abs(Q[i][j]) > 1e-9)
        possible = tot*(tot-1)//2
        deg = 2*links/tot
        print(f"  {scn['name']:10s} 큐빗 {tot}개 | 연결 {links}/{possible}개 "
              f"({links/possible*100:.0f}% 밀도) | 큐빗당 평균 연결 {deg:.1f}개")
    print_qubo_matrix(SCENARIO_TIGHT, penalty=1.0)

    print_qubo_matrix(SCENARIO_SHOCK, penalty=2.0)
    draw_qubo_graph(SCENARIO_SHOCK, penalty=2)