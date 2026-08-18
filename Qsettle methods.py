"""
Q-Settle 방법론 실험 모듈 (병목 우회 트릭 모음)
================================================================
왜 이 파일이 있는가:
  실험 보고서에서 벽 7개를 확인했다. 이 파일은 그 벽을 "우회"하는
  트릭들을 하나씩 구현하고, 트릭마다 **무엇을 얼마나 내주는지**를
  숫자로 잰다. (원칙: 교차점은 계산의 산물, 실험은 비율을 재는 것)

들어있는 실험 5개:
  실험1. 이름표 뒤집기   - 음수 결합을 뒤집기만으로 얼마나 없앨 수 있나 (Pasqal 벽1)
  실험2. 결합 뭉개기     - 세기를 반올림/솎아내면 품질을 얼마나 잃나
                          (Pasqal 벽3·4 + IonQ 게이트 예산을 동시에 건드림)
  실험3. 동네 구조 측정  - 회로 절단이 말이 되는 문제인지 판정 (IonQ 벽3)
  실험4. QAOA 변형 비교  - 기본 vs 어닐링출발 vs 사다리 vs 꼬리평균
                          vs 워름스타트 vs 벌점이중화 (IonQ 벽1·2)
  실험5. 새 방법 꽂는 규격 - 팀원이 논문에서 찾은 방법을 끼우는 템플릿

실행법:
  같은 폴더에 qsettle_toy.py 가 있어야 한다.
  python3 qsettle_methods.py            # 전부 실행 (몇 분)
  QSETTLE_QUICK=1 python3 ...           # 빠른 축소판
  QSETTLE_SKIP_QAOA=1 python3 ...       # braket 없으면 실험4 건너뜀

작성: 팀 + Claude 공동. (대회의 생성형 AI 사용 규정 확인 후,
      제출물에 표기가 필요하면 표기할 것)
주의: 아래에 인용된 논문 방법(워름스타트, 꼬리평균, 사다리, 어닐링출발)은
      기획서에 쓰기 전에 반드시 원문을 읽는다. (운영 규칙 2번)
================================================================
"""
import itertools
import math
import os
import random
import time

import numpy as np
from scipy.optimize import minimize

# 토이 코드에서 함수만 가져온다 (compare 파일과 같은 방식)
_src = open("qsettle_toy.py", encoding="utf-8").read()
exec(compile(_src[:_src.index("if __name__")], "toy", "exec"))

# Pasqal/IonQ 스파이크에서 쓴 초미니 문제 (11큐빗) - 비교를 위해 동일
SCENARIO_MICRO = {
    "name": "초미니",
    "banks": ["A", "B"],
    "liquidity": {"A": 1, "B": 0},
    "payments": [("A", "B", 1), ("B", "A", 1), ("A", "B", 1)],
}


def make_instance(B, M, seed=0, maxamt=3, liq=2):
    """compare 파일과 동일한 무작위 인스턴스 생성기 (재현 가능하게 시드 고정)."""
    rng = random.Random(seed)
    banks = [chr(65 + i) for i in range(B)]
    pays = []
    for _ in range(M):
        s, d = rng.sample(banks, 2)
        pays.append((s, d, rng.randint(1, maxamt)))
    return {"name": f"B{B}M{M}s{seed}", "banks": banks,
            "liquidity": {b: liq for b in banks}, "payments": pays}


# =============================================================
# PART 0. 공용 도구
# =============================================================
def offdiag_edges(Q, eps=1e-9):
    """0이 아닌 결합(변수 두 개짜리 항) 목록: (i, j, 세기)."""
    n = len(Q)
    return [(i, j, Q[i][j]) for i in range(n)
            for j in range(i + 1, n) if abs(Q[i][j]) > eps]


def neg_stats(Q):
    """음수 결합의 개수 비율과 무게(절댓값 합) 비율."""
    edges = offdiag_edges(Q)
    if not edges:
        return 0, 0.0, 0.0
    neg = [w for _, _, w in edges if w < 0]
    tot_w = sum(abs(w) for _, _, w in edges)
    return len(neg), len(neg) / len(edges), sum(-w for w in neg) / tot_w


def all_energies(Q, const, cap=16):
    """모든 상태의 에너지를 numpy로 한 번에 계산 (정답지·검증용, 큐빗 cap개까지).
       상태 번호 s의 i번째 비트 = 변수 i의 값."""
    n = len(Q)
    if n > cap:
        raise ValueError(f"{n}큐빗은 전수 계산 상한({cap})을 넘음")
    d = np.array([Q[i][i] for i in range(n)], dtype=float)
    U = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            U[i, j] = Q[i][j]
    idx = np.arange(2 ** n, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
    E = const + X @ d + np.einsum("si,ij,sj->s", X, U, X)
    return E


def bits_of(state, n):
    return tuple((state >> k) & 1 for k in range(n))


def truth_of(scn):
    """원문제 정답 (금액 최대, 동률이면 건수 최대)."""
    ok = brute_force(scn, verbose=False)
    return max(ok, key=lambda r: (r["value"], r["count"]))


# =============================================================
# PART 1. 실험1 - 이름표 뒤집기 (스핀 뒤집기)
# =============================================================
# 원리(초등 버전):
#   변수의 뜻을 뒤집으면("보낸다=1" -> "안 보낸다=1"),
#   그 변수에 붙은 결합들의 부호가 함께 뒤집힌다.
#   그래서 "몇 개를 뒤집으면 음수가 전부/최소로 되나?"를 풀 수 있다.
#
# 확실한 수학:
#   전부 없앨 수 있는 조건 = 음수 선으로 만든 고리마다 음수가 짝수 개.
#   (홀수 개면 무슨 짓을 해도 불가능. 이 판정은 몇 초면 끝난다.)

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
                return False, None       # 모순 발견 -> 불가능
        else:
            parent[ri] = rj
            par[ri] = pi ^ pj ^ req
    flips = [i for i in range(n) if find(i)[1] == 1]
    return True, flips


def minimize_negatives_by_flips(Q, restarts=40, seed=0):
    """전부는 안 될 때, 남는 음수 '무게'를 최소로 만드는 뒤집기 조합을
       국소 탐색으로 찾는다. (휴리스틱이라 진짜 최소보다 클 수 있음 - 추측)"""
    edges = offdiag_edges(Q)
    n = len(Q)
    rng = random.Random(seed)
    inc = [[] for _ in range(n)]         # 변수별 붙어있는 결합 번호
    for k, (i, j, w) in enumerate(edges):
        inc[i].append(k)
        inc[j].append(k)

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
                    cur = c2
                    improved = True
                else:
                    f[v] ^= 1
        if best is None or cur < best:
            best, best_f = cur, f[:]
    return best_f, best


def apply_flips(Q, const, flips):
    """뒤집기를 실제로 적용해 '같은 답을 내는 새 QUBO'를 만든다.
       (에너지가 완전히 보존되는 정확한 변환. 근사가 아니다.)"""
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
        elif fi:                          # i만 뒤집힘 -> 부호 반전
            Q2[j][j] += q
            Q2[i][j] += -q
        else:                             # j만 뒤집힘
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
        x = bits_of(s, n)
        y = bits_of(s ^ mask, n)
        if abs(energy(Q, const, x) - energy(Q2, c2, y)) > 1e-6:
            return False, samples
    return True, samples


def experiment_flip(scn, penalty=2.0):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    cnt0, r0, w0 = neg_stats(Q)
    print(f"\n[{scn['name']}] 큐빗 {tot}개")
    print(f"  뒤집기 전: 음수 결합 {cnt0}개 "
          f"(개수 {r0*100:.0f}%, 무게 {w0*100:.0f}%)")

    ok, flips = check_balance(Q)
    if ok:
        print(f"  >>> 뒤집기 {len(flips)}개만으로 음수 전부 제거 가능! (정확 판정)")
    else:
        print("  전부 제거는 불가능 (음수 홀수 고리 존재, 정확 판정).")
        print("  -> 남는 음수 무게를 최소로 만드는 조합을 탐색한다...")
        flips, _ = minimize_negatives_by_flips(Q)

    Q2, c2 = apply_flips(Q, const, flips)
    cnt1, r1, w1 = neg_stats(Q2)
    same, checked = verify_flip_equivalence(Q, const, Q2, c2, flips)
    print(f"  뒤집기 후: 음수 결합 {cnt1}개 "
          f"(개수 {r1*100:.0f}%, 무게 {w1*100:.0f}%)  [뒤집은 변수 {len(flips)}개]")
    print(f"  같은 문제인지 검증: {'통과' if same else '★실패'} "
          f"(상태 {checked}개 대조)")
    print(f"  [Pasqal 의미] 임베딩 때 버리는 손상이 "
          f"무게 기준 {w0*100:.0f}% -> {w1*100:.0f}%로 줄어든다.")
    print(f"  (탐색 목표가 '무게'라서 음수 '개수'는 늘 수도 있다 - 정상)")
    # [인사이트] 전부 제거는 보통 안 된다(추측이었고 여기서 실측된다).
    #   하지만 '얼마나 줄었나'라는 숫자 자체가 기획서 재료다.
    return dict(before=w0, after=w1, flips=flips, verified=same)


# =============================================================
# PART 2. 실험2 - 결합 뭉개기 (양자화 + 솎아내기)
# =============================================================
# 원리(초등 버전):
#   결합 세기를 몇 단계로 반올림하고, 아주 약한 결합은 지운다.
#   - 세기 차이가 줄면 Pasqal의 거리 요구 폭이 줄어 반경 벽이 풀린다.
#     (세기 20배 차이 = 거리 1.65배. 거리비 = 세기비의 6제곱근)
#   - 결합 개수가 줄면 IonQ의 층당 게이트 수가 그만큼 준다.
#   대가(품질 손실)는 양자 없이 고전 전수 계산으로 잰다.

def coarsen_qubo(Q, drop_frac=0.0, n_levels=0):
    """|세기| 약한 순으로 drop_frac 비율을 지우고,
       남은 |세기|를 n_levels 단계로 반올림 (0이면 반올림 안 함).
       대각(변수 하나짜리)항은 손대지 않는다."""
    n = len(Q)
    edges = offdiag_edges(Q)
    edges_sorted = sorted(edges, key=lambda e: abs(e[2]))
    n_drop = int(len(edges) * drop_frac)
    kept = edges_sorted[n_drop:]

    if n_levels and kept:
        mags = [abs(w) for _, _, w in kept]
        lv = np.linspace(min(mags), max(mags), n_levels)
        def snap(w):
            return math.copysign(lv[int(np.argmin(np.abs(lv - abs(w))))], w)
        kept = [(i, j, snap(w)) for i, j, w in kept]

    Q2 = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Q2[i][i] = Q[i][i]
    for i, j, w in kept:
        Q2[i][j] = w

    mags = [abs(w) for _, _, w in kept]
    dyn = (max(mags) / min(mags)) if mags else 1.0
    return Q2, dict(kept=len(kept), dropped=n_drop,
                    dyn_range=dyn, dist_ratio=dyn ** (1 / 6))


def experiment_coarsen(scn, penalty=2.0,
                       grid=((0.0, 0), (0.0, 3), (0.3, 0), (0.3, 3),
                             (0.5, 0), (0.5, 2), (0.7, 2))):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    truth = truth_of(scn)
    E_true = all_energies(Q, const)
    e_star = float(E_true.min())
    edges0 = len(offdiag_edges(Q))

    print(f"\n[{scn['name']}] 큐빗 {tot}개, 결합 {edges0}개, "
          f"원문제 정답 금액 {truth['value']}억")
    print(f"  {'버림%':>5} {'단계':>4} {'남은결합':>8} {'세기폭':>8} "
          f"{'거리비':>6} {'에너지격차':>10} {'결제금액':>8} {'가용':>4}")
    rows = []
    for drop, levels in grid:
        Q2, st = coarsen_qubo(Q, drop, levels)
        E2 = all_energies(Q2, const)
        s2 = int(np.argmin(E2))               # 뭉갠 문제의 1등
        gap = float(energy(Q, const, bits_of(s2, tot)) - e_star)  # 진짜 점수표로 채점
        x = list(bits_of(s2, tot))[:n]
        feas, val, *_ = settle(scn, x)
        lv_txt = "원본" if levels == 0 else f"{levels}"
        print(f"  {drop*100:>4.0f}% {lv_txt:>4} {st['kept']:>8} "
              f"{st['dyn_range']:>7.1f}x {st['dist_ratio']:>5.2f}x "
              f"{gap:>10.2f} {(val if feas else 0):>7}억 "
              f"{'O' if feas else '★위반'}")
        rows.append((drop, levels, st, gap, feas, val))
    print("  읽는 법: 세기폭이 줄면 Pasqal 반경 벽이 풀리고,")
    print("           남은결합이 줄면 IonQ 층당 게이트가 준다.")
    print("           에너지격차/결제금액이 그 대가다. 공짜 점심 없음을 숫자로 확인.")
    return rows


# =============================================================
# PART 3. 실험3 - 동네 구조 측정 (회로 절단 타당성 판정)
# =============================================================
# 원리(초등 버전):
#   회로 절단은 "잘라야 하는 선 하나마다 되붙이는 비용이 몇 배씩 곱해진다".
#   그러니 자르기 전에, 점수표 그래프에 '동네'가 있는지부터 잰다.
#   동네 사이를 건너는 선이 적으면 절단 후보, 많으면 기획서 글감.

def experiment_communities(scn, penalty=2.0, cut_threshold=5):
    import networkx as nx
    from networkx.algorithms import community as nxc
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    G = nx.Graph()
    G.add_nodes_from(range(tot))
    for i, j, w in offdiag_edges(Q):
        G.add_edge(i, j, weight=abs(w))

    comms = list(nxc.greedy_modularity_communities(G, weight="weight"))
    memb = {}
    for c_id, c in enumerate(comms):
        for v in c:
            memb[v] = c_id
    cross = [(i, j, w) for i, j, w in offdiag_edges(Q) if memb[i] != memb[j]]
    tot_w = sum(abs(w) for _, _, w in offdiag_edges(Q))
    cross_w = sum(abs(w) for _, _, w in cross)

    print(f"\n[{scn['name']}] 큐빗 {tot}개, 결합 {len(offdiag_edges(Q))}개")
    print(f"  동네 수: {len(comms)}개, 크기: {[len(c) for c in comms]}")
    print(f"  동네 사이를 건너는 선: {len(cross)}개 "
          f"(무게 기준 {cross_w/tot_w*100:.0f}%)")
    if len(cross) <= cut_threshold:
        print(f"  판정: 건너는 선 {len(cross)}개 <= {cut_threshold} -> 절단 후보. "
              f"(그래도 되붙이기 비용 계산 후 결정)")
    else:
        print(f"  판정: 건너는 선이 너무 많다 -> 절단은 비용 폭발. "
              f"기획서에는 '측정해서 배제했다'로 쓴다.")
    return len(cross), cross_w / tot_w if tot_w else 0.0


# =============================================================
# PART 4. 실험4 - QAOA 변형 비교 (IonQ 벽1·2 공략)
# =============================================================
# 변형 6종 (한 번에 한 가지만 바꿔서, 뭐가 효과인지 분리한다):
#   기본       : 무작위 출발 + 표본 평균 (= 보고서의 요동 실험 그대로)
#   어닐링출발  : 천천히 데우는 모양의 출발 각도 (TQA, Sack & Serbyn 2021)
#   사다리     : 1층 각도를 늘려서 다음 층 출발점으로 (INTERP, Zhou 2020)
#   꼬리평균    : 상위 20% 좋은 표본만 평균해 각도 학습 (CVaR, Barkoutsos 2020)
#   워름스타트  : 고전이 느슨한 답을 먼저 풀고, 그만큼 기울여서 시작
#                + 믹서도 그 시작상태에 맞게 교체 (Egger 2021.
#                  주의: 믹서를 안 바꾸면 효과가 사라진다는 보고 있음)
#   벌점이중화  : 각도 학습은 순한 벌점으로, 최종 선별은 매운 벌점으로 (자체 추측)

def qubo_to_ising(Q, const):
    n = len(Q)
    h = np.zeros(n)
    J = {}
    off = const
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


def relax_qubo(Q, const, tries=20, seed=0):
    """느슨한 문제 풀기: 변수를 0~1 사이 소수로 허용하고 최소화.
       (일반 QUBO의 느슨판은 볼록이 아니라 지역해가 있어
        여러 시작점 중 최고를 쓴다 - 문헌의 표준 처리)"""
    n = len(Q)
    d = np.array([Q[i][i] for i in range(n)], dtype=float)
    U = np.zeros((n, n))
    for i, j, w in offdiag_edges(Q):
        U[i, j] = w
    S = U + U.T

    def f(x):
        return const + d @ x + x @ U @ x

    def g(x):
        return d + S @ x

    rng = np.random.default_rng(seed)
    best_x, best_v = None, None
    for t in range(tries):
        x0 = np.full(n, 0.5) if t == 0 else rng.uniform(0, 1, n)
        r = minimize(f, x0, jac=g, method="L-BFGS-B",
                     bounds=[(0.0, 1.0)] * n)
        if best_v is None or r.fun < best_v:
            best_v, best_x = r.fun, r.x
    return np.clip(best_x, 0.0, 1.0)


def _tqa_init(p, dt=0.75):
    k = np.arange(1, p + 1)
    gammas = dt * (k - 0.5) / p          # 점점 세게
    betas = dt * (1 - (k - 0.5) / p)     # 점점 약하게
    return np.concatenate([gammas, betas])


def run_qaoa_variant(Q, const, cfg):
    """공통 QAOA 러너. cfg 로 변형을 고른다.
       objective: 'mean' | 'cvar'   / init: 'random' | 'tqa' | 'ladder'
       warm: None 또는 0~1 배열(느슨한 답)  -> 시작상태 + 믹서 교체
       Q_sel, const_sel: 있으면 최종 선별만 이 점수표로 (벌점 이중화)"""
    from braket.circuits import Circuit
    from braket.devices import LocalSimulator
    sim = LocalSimulator("braket_sv")

    n = len(Q)
    h, J, off = qubo_to_ising(Q, const)
    p = cfg.get("p", 2)
    shots = cfg.get("shots", 1000)
    seed = cfg.get("seed", 0)
    maxiter = cfg.get("maxiter", 60)
    objective = cfg.get("objective", "mean")
    alpha = cfg.get("cvar_alpha", 0.2)
    init = cfg.get("init", "random")
    warm = cfg.get("warm", None)
    Q_sel = cfg.get("Q_sel", Q)
    const_sel = cfg.get("const_sel", const)

    if warm is not None:
        eps = cfg.get("warm_eps", 0.25)   # 0.25 근처가 무난하다는 보고 (원문 확인)
        c_star = np.clip(np.asarray(warm, dtype=float), eps, 1 - eps)
        thetas = 2 * np.arcsin(np.sqrt(c_star))

    def build(g, b):
        c = Circuit()
        for q in range(n):                       # 시작 상태
            if warm is None:
                c.h(q)
            else:
                c.ry(q, thetas[q])
        for gamma, beta in zip(g, b):
            for (i, j), w in J.items():          # 비용층
                c.zz(i, j, 2 * gamma * w)
            for q in range(n):
                if abs(h[q]) > 1e-12:
                    c.rz(q, 2 * gamma * h[q])
            for q in range(n):                   # 믹서층
                if warm is None:
                    c.rx(q, 2 * beta)
                else:                            # 시작상태에 축을 맞춘 믹서
                    c.ry(q, -thetas[q])
                    c.rz(q, 2 * beta)
                    c.ry(q, thetas[q])
        return c

    nfev = 0

    def loss_from_counts(counts):
        pairs = sorted((energy(Q, const, [int(x) for x in bs]), c)
                       for bs, c in counts.items())
        total = sum(c for _, c in pairs)
        if objective == "mean":
            return sum(e * c for e, c in pairs) / total
        k = max(1, int(math.ceil(alpha * total)))     # 꼬리평균(CVaR)
        s, acc = 0.0, 0
        for e, c in pairs:
            take = min(c, k - acc)
            s += e * take
            acc += take
            if acc >= k:
                break
        return s / k

    def expect(params, pp):
        nonlocal nfev
        nfev += 1
        counts = sim.run(build(params[:pp], params[pp:]),
                         shots=shots).result().measurement_counts
        return loss_from_counts(counts)

    rng = np.random.default_rng(seed)
    t0 = time.time()

    if init == "ladder":
        # 사다리: 1층부터 최적화하고, 그 각도를 늘려 다음 층 출발점으로.
        # (층마다 최적화를 다시 하므로 평가 횟수를 더 쓴다. evals 열로 공정 비교)
        prev = None
        for pp in range(1, p + 1):
            if prev is None:
                x0 = _tqa_init(1, dt=cfg.get("tqa_dt", 0.75))
            else:
                gp, bp = prev[:pp - 1], prev[pp - 1:]
                src = np.linspace(0, 1, pp - 1) if pp > 2 else np.array([0.5])
                dst = np.linspace(0, 1, pp)
                x0 = np.concatenate([np.interp(dst, src, gp),
                                     np.interp(dst, src, bp)])
            res = minimize(lambda t: expect(t, pp), x0, method="COBYLA",
                           options={"maxiter": maxiter, "rhobeg": 0.3})
            prev = res.x
        params = prev
    else:
        if init == "tqa":
            x0 = _tqa_init(p, dt=cfg.get("tqa_dt", 0.75))
        else:
            x0 = np.concatenate([rng.uniform(0, np.pi, p),
                                 rng.uniform(0, np.pi / 2, p)])
        res = minimize(lambda t: expect(t, p), x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.3})
        params = res.x

    counts = sim.run(build(params[:p], params[p:]),
                     shots=shots).result().measurement_counts
    samples = {tuple(int(x) for x in bs): c for bs, c in counts.items()}
    best = min(samples, key=lambda z: energy(Q_sel, const_sel, z))  # 선별 점수표
    return dict(samples=samples, best_bits=best, nfev=nfev,
                t=time.time() - t0)


def experiment_qaoa_variants(scn, penalty=2.0, seeds=(0, 1, 2, 3, 4),
                             p=2, shots=1000, maxiter=60,
                             train_penalty=0.5, select_penalty=5.0):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    truth = truth_of(scn)
    print(f"\n[{scn['name']}] 큐빗 {tot}개, p={p}, 시드 {len(seeds)}개 "
          f"(원문제 정답 x={truth['bits']}, {truth['value']}억)")

    # 워름스타트용 느슨한 답은 한 번만 계산해서 공유
    c_star = relax_qubo(Q, const)
    xr = tuple(int(v) for v in np.round(c_star[:n]))
    fr, vr, *_ = settle(scn, list(xr))
    print(f"  느슨한 답 반올림: x={xr} "
          f"{'가용' if fr else '★위반'} 금액={vr}억  (워름스타트의 밑그림)")

    Qt, ct, *_ = build_qubo(scn, train_penalty)   # 벌점이중화: 순한 학습용
    Qs, cs, *_ = build_qubo(scn, select_penalty)  # 매운 선별용

    variants = [
        ("기본",       dict(objective="mean", init="random"), Q, const),
        ("어닐링출발", dict(objective="mean", init="tqa"), Q, const),
        ("사다리",     dict(objective="mean", init="ladder"), Q, const),
        ("꼬리평균",   dict(objective="cvar", init="random"), Q, const),
        ("워름스타트", dict(objective="mean", init="random", warm=c_star), Q, const),
        ("벌점이중화", dict(objective="mean", init="random",
                            Q_sel=Qs, const_sel=cs), Qt, ct),
    ]

    print(f"  {'변형':<8}" + "".join(f"{'시드'+str(s):>8}" for s in seeds)
          + f"{'평균':>8}{'최악':>8}{'가용률':>8}{'평가수':>7}")
    out = {}
    for name, opt, Quse, cuse in variants:
        hits, feass, evs = [], [], []
        for s in seeds:
            cfg = dict(p=p, shots=shots, seed=s, maxiter=maxiter, **opt)
            r = run_qaoa_variant(Quse, cuse, cfg)
            total = sum(r["samples"].values())
            hit = sum(c for z, c in r["samples"].items()
                      if tuple(z[:n]) == truth["bits"]) / total
            feas = sum(c for z, c in r["samples"].items()
                       if settle(scn, list(z[:n]))[0]) / total
            hits.append(hit)
            feass.append(feas)
            evs.append(r["nfev"])
        print(f"  {name:<8}" + "".join(f"{v*100:7.1f}%" for v in hits)
              + f"{np.mean(hits)*100:7.1f}%{min(hits)*100:7.1f}%"
              + f"{np.mean(feass)*100:7.1f}%{np.mean(evs):>7.0f}")
        out[name] = dict(hits=hits, feas=feass, evals=evs)
    print("  읽는 법: '최악' 열이 요동 문제의 핵심 지표다.")
    print("           사다리는 평가수를 더 쓰므로, 공정 비교는 평가수 열까지 보고 한다.")
    return out


# =============================================================
# PART 5. 실험5 - 새 방법 꽂는 규격 (팀원 논문용 템플릿)
# =============================================================
def method_template(Q, const, cfg):
    """팀원이 논문에서 새 방법을 찾으면 이 모양으로 만들어 넣는다.

    규칙 4개 (스펙 동결 관문의 코드 버전):
      1) 입력 (Q, const, cfg) / 출력 dict - 기존 파이프라인과 같은 규격
      2) 토이 정답지(전수 탐색)와 반드시 대조한다
      3) '무엇을 얼마나 내줬는지'(큐빗/게이트/세기폭 절감 %, 품질 손실 %)를
         숫자 하나로 남긴다 - 이 비율이 자원 추정 절에 들어간다
      4) 논문 원문을 읽고 출처를 주석에 박은 뒤에만 편입
         (요약본/AI가 알려준 인용 그대로 쓰기 금지 - 운영 규칙 2번)
    """
    raise NotImplementedError("여기에 새 방법을 구현한다")


METHODS = {
    "flip": experiment_flip,
    "coarsen": experiment_coarsen,
    "community": experiment_communities,
    "qaoa_variants": experiment_qaoa_variants,
    # "새방법이름": method_template 모양의 함수,   <- 팀원이 여기에 등록
}


# =============================================================
# PART 6. 실행
# =============================================================
if __name__ == "__main__":
    QUICK = os.environ.get("QSETTLE_QUICK") == "1"
    SKIP_QAOA = os.environ.get("QSETTLE_SKIP_QAOA") == "1"
    MID = make_instance(3, 6, seed=1)      # compare와 같은 15큐빗 인스턴스

    print("=" * 70)
    print("실험1. 이름표 뒤집기 - 음수 결합, 뒤집기만으로 얼마나 없어지나")
    print("=" * 70)
    for scn in (SCENARIO_MICRO, SCENARIO_TIGHT, MID):
        experiment_flip(scn, penalty=2.0)

    print("\n" + "=" * 70)
    print("실험2. 결합 뭉개기 - 세기를 뭉개면 품질을 얼마나 잃나")
    print("=" * 70)
    for scn in (SCENARIO_TIGHT, MID):
        experiment_coarsen(scn, penalty=2.0)

    print("\n" + "=" * 70)
    print("실험3. 동네 구조 측정 - 회로 절단이 말이 되는 문제인가")
    print("=" * 70)
    for scn in (SCENARIO_TIGHT, MID):
        experiment_communities(scn, penalty=2.0)

    if SKIP_QAOA:
        print("\n(braket 미설치 - 실험4 건너뜀)")
    else:
        print("\n" + "=" * 70)
        print("실험4. QAOA 변형 비교 - 요동과 반칙율이 얼마나 잡히나")
        print("=" * 70)
        try:
            if QUICK:
                experiment_qaoa_variants(SCENARIO_MICRO, seeds=(0, 1),
                                         p=2, shots=400, maxiter=25)
            else:
                experiment_qaoa_variants(SCENARIO_MICRO, seeds=(0, 1, 2, 3, 4),
                                         p=2, shots=1000, maxiter=60)
        except ImportError:
            print("  braket이 없어 건너뜀. 설치: pip install amazon-braket-sdk")

    print("\n끝. 각 실험의 '읽는 법' 줄이 기획서에 들어갈 문장의 씨앗이다.")