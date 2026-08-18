"""
Q-Settle : IonQ(게이트) 벽 공략
================================================================
공략 대상 (실험 보고서의 벽 1~3):
  벽1. 각도 찾기가 시작점에 따라 요동친다        => 실험4 변형 비교
  벽2. 문제가 커질수록 규칙 위반이 85%까지 간다   => 실험4 가용률 열
  벽3. 게이트 수 폭증                          => 실험3 동네 측정(절단 판정)

[2026-07 실측에서 배운 것 - 코드에 반영했다]
  1) 평균이 튄 값 하나에 끌려다녔다 (시드1의 76% 하나가 평균을 올림).
     -> 중앙값 열을 추가했다. 중앙값이 진짜 실력에 가깝다.
  2) 무작위로 찍었을 때의 정답률을 표에 같이 찍는다.
     그래야 "찍기보다 나은가"를 바로 볼 수 있다.
  3) 변형마다 쓴 평가 횟수가 다르면 공정하지 않다.
     -> 평가 예산(budget)을 맞추는 옵션을 넣었다.

실행법:
  python3 qsettle_ionq_methods.py
  QSETTLE_QUICK=1 python3 qsettle_ionq_methods.py     # 시드 2개, 빠르게
필요: pip install amazon-braket-sdk amazon-braket-default-simulator
================================================================
"""
import math
import os
import time

import numpy as np
from scipy.optimize import minimize

from qsettle_common import (SCENARIO_MICRO, SCENARIO_NORMAL, SCENARIO_SHOCK,
                            SCENARIO_TIGHT, brute_force, build_qubo, energy,
                            make_instance, offdiag_edges, qubo_to_ising,
                            random_baseline, settle, truth_of)


# =============================================================
# 실험3. 동네 구조 측정 (회로 절단이 말이 되는가)
# =============================================================
# 원리(초등 버전):
#   회로 절단은 "자르는 선 하나마다 되붙이는 비용이 몇 배씩 곱해진다".
#   그러니 자르기 전에 그래프에 '동네'가 있는지부터 잰다.
#   동네 사이 선이 적으면 후보, 많으면 비용 폭발.

def experiment_communities(scn, penalty=2.0, cut_threshold=5):
    import networkx as nx
    from networkx.algorithms import community as nxc
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    edges = offdiag_edges(Q)
    G = nx.Graph()
    G.add_nodes_from(range(tot))
    for i, j, w in edges:
        G.add_edge(i, j, weight=abs(w))

    comms = list(nxc.greedy_modularity_communities(G, weight="weight"))
    memb = {v: k for k, c in enumerate(comms) for v in c}
    cross = [(i, j, w) for i, j, w in edges if memb[i] != memb[j]]
    tw = sum(abs(w) for _, _, w in edges) or 1.0
    cw = sum(abs(w) for _, _, w in cross)

    print(f"\n[{scn['name']}] 큐빗 {tot}개, 결합 {len(edges)}개")
    print(f"  동네 수 {len(comms)}개, 크기 {[len(c) for c in comms]}")
    print(f"  동네 사이 선: {len(cross)}개 (무게 기준 {cw/tw*100:.0f}%)")
    if len(cross) <= cut_threshold:
        print(f"  판정: {len(cross)}개 <= {cut_threshold} -> 절단 후보 "
              f"(되붙이기 비용 계산 후 결정)")
    else:
        print(f"  판정: 선이 너무 많다 -> 절단은 비용 폭발. "
              f"기획서에는 '측정해서 배제'로 쓴다.")
        if cw / tw < 0.25:
            print(f"  단, 무게가 {cw/tw*100:.0f}%뿐 = 얇은 선들이다. "
                  f"약한 선 솎기 후 재측정 권장 "
                  f"(qsettle_pasqal_methods.experiment_prune_then_split)")
    return dict(n_comms=len(comms), n_cross=len(cross), w_cross=cw / tw)


# =============================================================
# 실험4. QAOA 변형 비교
# =============================================================
# 변형 6종. 한 번에 한 가지만 바꿔서 뭐가 효과인지 분리한다.
#   기본       : 무작위 출발 + 표본 평균 (보고서의 요동 실험 그대로)
#   어닐링출발 : 천천히 데우는 모양의 출발 각도 (TQA, Sack & Serbyn 2021)
#   사다리     : 1층 각도를 늘려 다음 층 출발점으로 (INTERP, Zhou 2020)
#   꼬리평균   : 상위 몇 % 좋은 표본만 평균해 학습 (CVaR, Barkoutsos 2020)
#   워름스타트 : 고전이 푼 느슨한 답만큼 기울여 시작 + 믹서도 교체 (Egger 2021)
#   벌점이중화 : 학습은 순한 벌점, 최종 선별은 매운 벌점 (자체 발상 - 추측)
#
# ※ 위 논문들은 기획서에 쓰기 전 반드시 원문 확인. (운영 규칙 2번)

def relax_qubo(Q, const, tries=20, seed=0):
    """느슨한 문제 풀기: 변수를 0~1 소수로 허용하고 최소화.
       일반 QUBO의 느슨판은 볼록이 아니라 여러 시작점 중 최고를 쓴다."""
    n = len(Q)
    d = np.array([Q[i][i] for i in range(n)], dtype=float)
    U = np.zeros((n, n))
    for i, j, w in offdiag_edges(Q):
        U[i, j] = w
    S = U + U.T
    rng = np.random.default_rng(seed)
    best_x, best_v = None, None
    for t in range(tries):
        x0 = np.full(n, 0.5) if t == 0 else rng.uniform(0, 1, n)
        r = minimize(lambda x: const + d @ x + x @ U @ x, x0,
                     jac=lambda x: d + S @ x, method="L-BFGS-B",
                     bounds=[(0.0, 1.0)] * n)
        if best_v is None or r.fun < best_v:
            best_v, best_x = r.fun, r.x
    return np.clip(best_x, 0.0, 1.0)


def _tqa_init(p, dt=0.75):
    k = np.arange(1, p + 1)
    return np.concatenate([dt * (k - 0.5) / p,            # 점점 세게
                           dt * (1 - (k - 0.5) / p)])     # 점점 약하게


def run_qaoa_variant(Q, const, cfg):
    """공통 QAOA 러너. cfg로 변형을 고른다.
       objective 'mean'|'cvar' / init 'random'|'tqa'|'ladder'
       warm: 0~1 배열이면 워름스타트 + 믹서 교체
       Q_sel, const_sel: 최종 선별만 다른 점수표로 (벌점 이중화)"""
    from braket.circuits import Circuit
    from braket.devices import LocalSimulator
    sim = LocalSimulator("braket_sv")

    n = len(Q)
    h, J, off = qubo_to_ising(Q, const)
    p = cfg.get("p", 2)
    shots = cfg.get("shots", 1000)
    seed = cfg.get("seed", 0)
    budget = cfg.get("budget", 60)          # 총 평가 횟수 예산 (공정 비교용)
    objective = cfg.get("objective", "mean")
    alpha = cfg.get("cvar_alpha", 0.2)
    init = cfg.get("init", "random")
    warm = cfg.get("warm", None)
    Q_sel = cfg.get("Q_sel", Q)
    const_sel = cfg.get("const_sel", const)

    if warm is not None:
        eps = cfg.get("warm_eps", 0.25)     # 0.25 근처 권장 보고 - 원문 확인 대상
        c_star = np.clip(np.asarray(warm, dtype=float), eps, 1 - eps)
        thetas = 2 * np.arcsin(np.sqrt(c_star))

    def build(g, b):
        c = Circuit()
        for q in range(n):                              # 시작 상태
            if warm is None:
                c.h(q)
            else:
                c.ry(q, thetas[q])
        for gamma, beta in zip(g, b):
            for (i, j), w in J.items():                 # 비용층
                c.zz(i, j, 2 * gamma * w)
            for q in range(n):
                if abs(h[q]) > 1e-12:
                    c.rz(q, 2 * gamma * h[q])
            for q in range(n):                          # 믹서층
                if warm is None:
                    c.rx(q, 2 * beta)
                else:                                   # 시작상태에 축을 맞춘 믹서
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
        k = max(1, int(math.ceil(alpha * total)))       # 꼬리평균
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
        # 사다리: 층마다 최적화하므로 예산을 층 수로 나눠 쓴다 (공정 비교)
        per = max(10, budget // p)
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
            prev = minimize(lambda t: expect(t, pp), x0, method="COBYLA",
                            options={"maxiter": per, "rhobeg": 0.3}).x
        params = prev
    else:
        x0 = (_tqa_init(p, dt=cfg.get("tqa_dt", 0.75)) if init == "tqa"
              else np.concatenate([rng.uniform(0, np.pi, p),
                                   rng.uniform(0, np.pi / 2, p)]))
        params = minimize(lambda t: expect(t, p), x0, method="COBYLA",
                          options={"maxiter": budget, "rhobeg": 0.3}).x

    counts = sim.run(build(params[:p], params[p:]),
                     shots=shots).result().measurement_counts
    samples = {tuple(int(x) for x in bs): c for bs, c in counts.items()}
    best = min(samples, key=lambda z: energy(Q_sel, const_sel, z))
    return dict(samples=samples, best_bits=best, nfev=nfev, t=time.time() - t0)


def make_variants(scn, Q, const, c_star, train_penalty=0.5, select_penalty=5.0):
    """비교할 변형 목록. 새 방법을 여기 한 줄 추가하면 표에 자동으로 들어간다."""
    Qt, ct, *_ = build_qubo(scn, train_penalty)     # 순한 학습용
    Qs, cs, *_ = build_qubo(scn, select_penalty)    # 매운 선별용
    return [
        ("기본",       dict(objective="mean", init="random"), Q, const),
        ("어닐링출발", dict(objective="mean", init="tqa"), Q, const),
        ("사다리",     dict(objective="mean", init="ladder"), Q, const),
        ("꼬리평균",   dict(objective="cvar", init="random"), Q, const),
        ("워름스타트", dict(objective="mean", init="random", warm=c_star), Q, const),
        ("워름0.10",   dict(objective="mean", init="random", warm=c_star,
                            warm_eps=0.10), Q, const),
        ("벌점이중화", dict(objective="mean", init="random",
                            Q_sel=Qs, const_sel=cs), Qt, ct),
    ]


def experiment_qaoa_variants(scn, penalty=2.0, seeds=(0, 1, 2, 3, 4),
                             p=2, shots=1000, budget=60, variants=None):
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    truth = truth_of(scn)
    base = random_baseline(scn)
    print(f"\n[{scn['name']}] 큐빗 {tot}개, p={p}, 시드 {len(seeds)}개, "
          f"예산 {budget}회")
    print(f"  정답 x={truth['bits']} ({truth['value']}억) | "
          f"찍기 정답률 {base*100:.1f}%  <- 이 선을 넘어야 의미가 있다")

    c_star = relax_qubo(Q, const)
    xr = tuple(int(v) for v in np.round(c_star[:n]))
    fr, vr, *_ = settle(scn, list(xr))
    print(f"  느슨한 답 반올림: x={xr} {'가용' if fr else '★위반'} {vr}억")

    if variants is None:
        variants = make_variants(scn, Q, const, c_star)

    print(f"\n  {'변형':<11}{'중앙값':>8}{'평균':>8}{'최악':>8}{'최고':>8}"
          f"{'찍기대비':>9}{'가용률':>8}{'평가수':>7}")
    out = {}
    for name, opt, Quse, cuse in variants:
        hits, feass, evs = [], [], []
        for s in seeds:
            r = run_qaoa_variant(Quse, cuse,
                                 dict(p=p, shots=shots, seed=s,
                                      budget=budget, **opt))
            total = sum(r["samples"].values())
            hits.append(sum(c for z, c in r["samples"].items()
                            if tuple(z[:n]) == truth["bits"]) / total)
            feass.append(sum(c for z, c in r["samples"].items()
                             if settle(scn, list(z[:n]))[0]) / total)
            evs.append(r["nfev"])
        med = float(np.median(hits))
        print(f"  {name:<11}{med*100:7.1f}%{np.mean(hits)*100:7.1f}%"
              f"{min(hits)*100:7.1f}%{max(hits)*100:7.1f}%"
              f"{med/base:8.2f}x{np.mean(feass)*100:7.1f}%{np.mean(evs):>7.0f}")
        out[name] = dict(hits=hits, feas=feass, evals=evs, median=med)

    print("\n  읽는 법:")
    print("   - 중앙값을 먼저 본다. 평균은 튄 값 하나에 끌려다닌다(실측 확인).")
    print("   - 찍기대비가 1.0x 근처면 그 변형은 아무 효과가 없다는 뜻.")
    print("   - 가용률은 규칙을 지킨 비율. 수선기 부담이 줄어드는 지표라 따로 본다.")
    print("   - 시드 5개는 판정에 부족하다. 결론을 낼 땐 10개 이상 권장.")
    return out


# =============================================================
# 실행
# =============================================================
if __name__ == "__main__":
    QUICK = os.environ.get("QSETTLE_QUICK") == "1"

    print("=" * 72)
    print("실험3. 동네 구조 측정 - 회로 절단이 말이 되는 문제인가")
    print("=" * 72)
    for scn in ([SCENARIO_MICRO] if QUICK else
                [SCENARIO_MICRO, SCENARIO_TIGHT, make_instance(3, 6, seed=1)]):
        experiment_communities(scn)

    print("\n" + "=" * 72)
    print("실험4. QAOA 변형 비교 - 요동과 반칙율이 잡히나")
    print("=" * 72)
    try:
        if QUICK:
            experiment_qaoa_variants(SCENARIO_MICRO, seeds=(0, 1),
                                     p=2, shots=400, budget=25)
        else:
            experiment_qaoa_variants(SCENARIO_MICRO, seeds=tuple(range(5)),
                                     p=2, shots=1000, budget=60)
    except ImportError:
        print("  braket 미설치. pip install amazon-braket-sdk "
              "amazon-braket-default-simulator")