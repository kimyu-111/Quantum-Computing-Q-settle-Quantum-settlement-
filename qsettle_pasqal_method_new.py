"""
Q-Settle : Pasqal(중성원자) 벽 공략
================================================================
공략 대상 (실험 보고서의 벽 1~4):
  벽1. 원자는 밀어내기만 한다 -> 음수 결합을 표현 못 함  => 실험1 뒤집기
  벽3. 원자별 개별 세기 조절 불가                      => 실험2 뭉개기
  벽4. 반경 38마이크로미터에 안 들어감 (실행 중 크래시)   => 실험2 뭉개기

핵심 아이디어를 한 줄로:
  실험1 - 변수의 뜻을 뒤집으면 결합의 부호가 뒤집힌다. 공짜로 음수를 없앤다.
  실험2 - 세기 차이를 줄이면 필요한 거리 차이도 줄어 반경 벽이 풀린다.
          (거리비 = 세기비의 6제곱근)

실행법:
  python3 qsettle_pasqal_methods.py
  QSETTLE_QUICK=1 python3 qsettle_pasqal_methods.py    # 작은 문제만
================================================================
"""
import math
import os
import random

import numpy as np

from qsettle_common import (SCENARIO_MICRO, SCENARIO_NORMAL, SCENARIO_SHOCK,
                            SCENARIO_TIGHT, all_energies, bits_of, brute_force,
                            build_qubo, energy, make_instance, neg_stats,
                            offdiag_edges, score_bits, settle, truth_of)


# =============================================================
# 실험1. 이름표 뒤집기
# =============================================================
# 원리(초등 버전):
#   "보낸다=1"을 "안 보낸다=1"로 바꿔 부르면,
#   그 변수에 붙은 선들의 부호가 통째로 뒤집힌다. 답은 그대로다.
#   그래서 "몇 개를 뒤집으면 음수가 사라지나?"를 물을 수 있다.
#
# 확실한 수학:
#   전부 없앨 수 있는 조건 = 음수 선으로 만든 고리마다 음수가 짝수 개.
#   홀수 개인 고리가 하나라도 있으면 무슨 짓을 해도 불가능. 몇 초면 판정된다.

def check_balance(Q):
    """뒤집기만으로 음수를 '전부' 없앨 수 있는지 정확 판정.
       가능하면 뒤집을 변수 목록도 돌려준다."""
    n = len(Q)
    parent = list(range(n))
    par = [0] * n            # par[a] = a에서 parent[a]까지의 뒤집기 홀짝

    def find(a):
        if parent[a] == a:
            return a, 0
        root, p_up = find(parent[a])
        par[a] ^= p_up
        parent[a] = root
        return root, par[a]

    for i, j, w in offdiag_edges(Q):
        req = 1 if w < 0 else 0          # 음수면 두 변수의 뒤집기가 달라야 함
        ri, pi = find(i)
        rj, pj = find(j)
        if ri == rj:
            if (pi ^ pj) != req:
                return False, None       # 모순 -> 전부 제거 불가능
        else:
            parent[ri] = rj
            par[ri] = pi ^ pj ^ req
    return True, [i for i in range(n) if find(i)[1] == 1]


def minimize_negatives_by_flips(Q, restarts=40, seed=0):
    """전부는 안 될 때, 남는 음수 '무게'를 최소로 만드는 조합을 국소 탐색.
       휴리스틱이라 진짜 최소보다 클 수 있다 - 추측."""
    edges = offdiag_edges(Q)
    n = len(Q)
    rng = random.Random(seed)

    def negweight(f):
        s = 0.0
        for i, j, w in edges:
            w2 = -w if (f[i] ^ f[j]) else w
            if w2 < 0:
                s += -w2
        return s

    best_f, best = None, None
    for r in range(restarts):
        f = [0] * n if r == 0 else [rng.randint(0, 1) for _ in range(n)]
        cur = negweight(f)
        improved = True
        while improved:
            improved = False
            order = list(range(n))
            rng.shuffle(order)
            for v in order:
                f[v] ^= 1
                c2 = negweight(f)
                if c2 < cur - 1e-12:
                    cur, improved = c2, True
                else:
                    f[v] ^= 1
        if best is None or cur < best:
            best, best_f = cur, f[:]
    return best_f, best


def apply_flips(Q, const, flips):
    """뒤집기를 실제로 적용해 '같은 답을 내는 새 QUBO'를 만든다.
       에너지가 정확히 보존되는 변환. 근사가 아니다."""
    n = len(Q)
    F = set(flips)
    Q2 = [[0.0] * n for _ in range(n)]
    c2 = const
    for i in range(n):
        di = Q[i][i]
        if i in F:
            c2 += di
            Q2[i][i] += -di
        else:
            Q2[i][i] += di
    for i, j, q in offdiag_edges(Q):
        fi, fj = (i in F), (j in F)
        if not fi and not fj:
            Q2[i][j] += q
        elif fi and fj:
            c2 += q
            Q2[i][i] += -q
            Q2[j][j] += -q
            Q2[i][j] += q
        elif fi:
            Q2[j][j] += q
            Q2[i][j] += -q
        else:
            Q2[i][i] += q
            Q2[i][j] += -q
    return Q2, c2


def verify_flip_equivalence(Q, const, Q2, c2, flips, cap=14, samples=2000, seed=0):
    """변환 전후가 정말 같은 문제인지 검증.
       작으면 전 상태, 크면 무작위 표본으로 에너지 일치 확인."""
    n = len(Q)
    mask = 0
    for i in flips:
        mask |= (1 << i)
    if n <= cap:
        E1 = all_energies(Q, const, cap=cap)
        E2 = all_energies(Q2, c2, cap=cap)
        idx = np.arange(2 ** n, dtype=np.int64)
        return bool(np.allclose(E1[idx], E2[idx ^ mask], atol=1e-6)), 2 ** n
    rng = random.Random(seed)
    for _ in range(samples):
        s = rng.getrandbits(n)
        if abs(energy(Q, const, bits_of(s, n))
               - energy(Q2, c2, bits_of(s ^ mask, n))) > 1e-6:
            return False, samples
    return True, samples


def flip_qubo(Q, const, verbose=False):
    """뒤집기 한 번에 처리: 판정 -> 적용 -> 검증. 다른 실험에서 재사용."""
    ok, flips = check_balance(Q)
    exact = ok
    if not ok:
        flips, _ = minimize_negatives_by_flips(Q)
    Q2, c2 = apply_flips(Q, const, flips)
    same, checked = verify_flip_equivalence(Q, const, Q2, c2, flips)
    if verbose:
        print(f"    뒤집기 {len(flips)}개, 전부제거 {'가능' if exact else '불가'}, "
              f"검증 {'통과' if same else '★실패'}({checked}개 대조)")
    return Q2, c2, dict(flips=flips, exact=exact, verified=same)


def experiment_flip(scn, penalty=2.0):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    cnt0, r0, w0 = neg_stats(Q)
    print(f"\n[{scn['name']}] 큐빗 {tot}개, 결합 {len(offdiag_edges(Q))}개")
    print(f"  뒤집기 전: 음수 {cnt0}개 (개수 {r0*100:.0f}%, 무게 {w0*100:.0f}%)")

    Q2, c2, info = flip_qubo(Q, const)
    cnt1, r1, w1 = neg_stats(Q2)
    if info["exact"]:
        print(f"  >>> 뒤집기 {len(info['flips'])}개로 음수 전부 제거 가능! (정확 판정)")
    else:
        print("  전부 제거 불가 (음수 홀수 고리 존재, 정확 판정). 무게 최소화로 전환.")
    print(f"  뒤집기 후: 음수 {cnt1}개 (개수 {r1*100:.0f}%, 무게 {w1*100:.0f}%)"
          f"  [뒤집은 변수 {len(info['flips'])}개]")
    print(f"  같은 문제인지 검증: {'통과' if info['verified'] else '★실패'}")
    print(f"  [Pasqal 의미] 임베딩 때 버리는 손상 무게 "
          f"{w0*100:.0f}% -> {w1*100:.0f}%  (개선 {(w0-w1)*100:.0f}%p)")
    print("  (탐색 목표가 '무게'라서 음수 '개수'는 늘 수도 있다 - 정상)")
    return dict(before=w0, after=w1, **info)


# =============================================================
# 실험2. 결합 뭉개기 (솎아내기 + 반올림)
# =============================================================
# 원리(초등 버전):
#   - 솎아내기: 아주 약한 선을 지운다. 잔가지 치기.
#   - 반올림  : 남은 선의 세기를 몇 단계로 뭉갠다. 모든 선을 건드린다.
#   세기 차이(세기폭)가 줄면 필요한 거리 차이도 줄어 반경 벽이 풀린다.
#   거리비 = 세기비의 6제곱근 (원자 힘이 거리의 6제곱에 반비례하므로)
#
# [2026-07 실측 결과] 반올림이 솎아내기보다 훨씬 위험했다.
#   아무것도 안 버리고 3단계 반올림만 해도 두 문제 다 규칙 위반.
#   반면 약한 선 30% 솎아내기는 정답을 유지했다.
#   추정 이유: 반올림은 '규칙을 떠받치는 제일 굵은 선'까지 건드린다.
#              솎아내기는 굵은 선을 안 건드린다.

def coarsen_qubo(Q, drop_frac=0.0, n_levels=0, protect_top=0.0):
    """|세기| 약한 순으로 drop_frac 비율을 지우고,
       남은 |세기|를 n_levels 단계로 반올림(0이면 반올림 안 함).
       protect_top: 위쪽 이 비율의 굵은 선은 반올림에서 제외 (실측 대응).
       대각(변수 하나짜리)항은 손대지 않는다."""
    n = len(Q)
    edges = sorted(offdiag_edges(Q), key=lambda e: abs(e[2]))
    n_drop = int(len(edges) * drop_frac)
    kept = edges[n_drop:]

    if n_levels and kept:
        n_protect = int(len(kept) * protect_top)
        low = kept[:len(kept) - n_protect] if n_protect else kept
        high = kept[len(kept) - n_protect:] if n_protect else []
        if low:
            mags = [abs(w) for _, _, w in low]
            lv = np.linspace(min(mags), max(mags), n_levels)

            def snap(w):
                return math.copysign(lv[int(np.argmin(np.abs(lv - abs(w))))], w)
            low = [(i, j, snap(w)) for i, j, w in low]
        kept = low + high

    Q2 = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Q2[i][i] = Q[i][i]
    for i, j, w in kept:
        Q2[i][j] = w

    mags = [abs(w) for _, _, w in kept]
    dyn = (max(mags) / min(mags)) if mags else 1.0
    return Q2, dict(kept=len(kept), dropped=n_drop,
                    dyn_range=dyn, dist_ratio=dyn ** (1 / 6))


DEFAULT_GRID = (
    # (버릴 비율, 반올림 단계, 굵은선 보호 비율)
    (0.0, 0, 0.0),      # 원본
    (0.0, 3, 0.0),      # 반올림만  <- 실측에서 위험했던 조합
    (0.0, 3, 0.2),      # 반올림 + 굵은선 보호  <- 위 실패의 처방
    (0.3, 0, 0.0),      # 솎아내기만 <- 실측에서 안전했던 조합
    (0.3, 3, 0.2),      # 솎아내기 + 보호 반올림
    (0.5, 0, 0.0),
    (0.7, 0, 0.0),
)


def experiment_coarsen(scn, penalty=2.0, grid=DEFAULT_GRID, use_flip=False):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    tag = ""
    if use_flip:
        Q, const, _ = flip_qubo(Q, const)
        tag = " (뒤집기 적용본)"
    truth = truth_of(scn)
    e_star = float(all_energies(Q, const).min())
    edges0 = len(offdiag_edges(Q))

    print(f"\n[{scn['name']}]{tag} 큐빗 {tot}개, 결합 {edges0}개, "
          f"원문제 정답 {truth['value']}억")
    print(f"  {'버림%':>5} {'단계':>5} {'보호':>5} {'남은선':>7} {'세기폭':>8} "
          f"{'거리비':>7} {'에너지격차':>10} {'금액':>7} {'가용':>5}")
    rows = []
    for drop, levels, prot in grid:
        Q2, st = coarsen_qubo(Q, drop, levels, prot)
        s2 = int(np.argmin(all_energies(Q2, const)))
        gap = float(energy(Q, const, bits_of(s2, tot)) - e_star)  # 진짜 점수표로 채점
        sc = score_bits(scn, bits_of(s2, tot), n)
        print(f"  {drop*100:>4.0f}% {('원본' if levels == 0 else str(levels)):>5} "
              f"{(f'{prot*100:.0f}%' if levels else '-'):>5} {st['kept']:>7} "
              f"{st['dyn_range']:>7.1f}x {st['dist_ratio']:>6.2f}x "
              f"{gap:>10.2f} {sc['value']:>6}억 "
              f"{'O' if sc['feasible'] else '★위반':>5}")
        rows.append(dict(drop=drop, levels=levels, protect=prot, gap=gap, **st,
                         feasible=sc["feasible"], value=sc["value"]))
    print("  읽는 법: 세기폭↓ = 반경 벽 완화, 남은선↓ = IonQ 게이트 절감.")
    print("           에너지격차/금액이 그 대가. 공짜 점심 없음.")
    return rows


# =============================================================
# 실험2-B. 솎아내기가 '동네'를 갈라주는가 (IonQ 절단과 연결)
# =============================================================
# 실측에서 15큐빗 문제는 동네 사이 선이 개수로는 17개인데 무게로는 20%뿐이었다.
# = "선은 많은데 다 얇다". 그러면 약한 선을 솎으면 동네가 갈릴 수 있다.

def experiment_prune_then_split(scn, penalty=2.0, drops=(0.0, 0.3, 0.5, 0.7)):
    import networkx as nx
    from networkx.algorithms import community as nxc
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    print(f"\n[{scn['name']}] 큐빗 {tot}개 - 약한 선을 솎으면 동네가 갈리나")
    print(f"  {'버림%':>5} {'남은선':>7} {'동네수':>7} {'건너는선':>9} {'무게%':>7}")
    for drop in drops:
        Q2, st = coarsen_qubo(Q, drop, 0)
        G = nx.Graph()
        G.add_nodes_from(range(tot))
        for i, j, w in offdiag_edges(Q2):
            G.add_edge(i, j, weight=abs(w))
        comms = list(nxc.greedy_modularity_communities(G, weight="weight"))
        memb = {v: k for k, c in enumerate(comms) for v in c}
        edges = offdiag_edges(Q2)
        cross = [(i, j, w) for i, j, w in edges if memb[i] != memb[j]]
        tw = sum(abs(w) for _, _, w in edges) or 1.0
        cw = sum(abs(w) for _, _, w in cross)
        print(f"  {drop*100:>4.0f}% {st['kept']:>7} {len(comms):>7} "
              f"{len(cross):>9} {cw/tw*100:>6.0f}%")
    print("  읽는 법: 건너는선이 확 줄면 회로 절단이 다시 후보가 된다.")
    return None


# =============================================================
# 실행
# =============================================================
if __name__ == "__main__":
    QUICK = os.environ.get("QSETTLE_QUICK") == "1"
    scns = [SCENARIO_MICRO] if QUICK else [
        SCENARIO_MICRO, SCENARIO_TIGHT, make_instance(3, 6, seed=1)]

    print("=" * 72)
    print("실험1. 이름표 뒤집기 - 음수 결합이 뒤집기만으로 얼마나 없어지나")
    print("=" * 72)
    for scn in scns:
        experiment_flip(scn)

    print("\n" + "=" * 72)
    print("실험2. 결합 뭉개기 - 세기를 뭉개면 품질을 얼마나 잃나")
    print("=" * 72)
    for scn in scns:
        experiment_coarsen(scn)

    print("\n" + "=" * 72)
    print("실험2-B. 약한 선 솎기가 동네를 갈라주나 (절단 가능성 재검토)")
    print("=" * 72)
    for scn in scns:
        experiment_prune_then_split(scn)

    print("\n다음 단계: 뒤집은 QUBO를 qsettle_pasqal.py 의 embed()에 넣어")
    print("           원자 배치가 실제로 나아지는지 확인한다.")