"""
Q-Settle 공용 도구
================================================================
이 파일은 혼자 실행하는 파일이 아니다. 다른 파일들이 불러 쓴다.

  qsettle_common.py        <- 지금 이 파일 (공용 도구)
  qsettle_pasqal_methods.py   Pasqal 벽 공략 (뒤집기, 뭉개기)
  qsettle_ionq_methods.py     IonQ 벽 공략 (동네 측정, QAOA 변형)
  qsettle_compare_methods.py  전부 한 번에 돌리고 요약

같은 폴더에 qsettle_toy.py 가 있어야 한다.
================================================================
"""
import itertools
import math
import random
import time

import numpy as np

# 토이 코드에서 함수만 가져온다 (팀 코드와 같은 방식)
_src = open("qsettle_toy.py", encoding="utf-8").read()
exec(compile(_src[:_src.index("if __name__")], "toy", "exec"))
# 이제 이 모듈에 settle, brute_force, build_qubo, energy, pareto 등이 들어왔다.

# Pasqal/IonQ 스파이크에서 쓴 초미니 문제 (7큐빗) - 비교를 위해 동일하게
SCENARIO_MICRO = {
    "name": "초미니",
    "banks": ["A", "B"],
    "liquidity": {"A": 1, "B": 0},
    "payments": [("A", "B", 1), ("B", "A", 1), ("A", "B", 1)],
}


def make_instance(B, M, seed=0, maxamt=3, liq=2):
    """compare 파일과 동일한 무작위 인스턴스 생성기 (시드 고정 = 재현 가능)."""
    rng = random.Random(seed)
    banks = [chr(65 + i) for i in range(B)]
    pays = []
    for _ in range(M):
        s, d = rng.sample(banks, 2)
        pays.append((s, d, rng.randint(1, maxamt)))
    return {"name": f"B{B}M{M}s{seed}", "banks": banks,
            "liquidity": {b: liq for b in banks}, "payments": pays}


def offdiag_edges(Q, eps=1e-9):
    """0이 아닌 결합(변수 두 개짜리 항) 목록: (i, j, 세기)."""
    n = len(Q)
    return [(i, j, Q[i][j]) for i in range(n)
            for j in range(i + 1, n) if abs(Q[i][j]) > eps]


def neg_stats(Q):
    """음수 결합의 개수 비율과 무게(절댓값 합) 비율.
       개수보다 무게가 중요하다: 굵은 선 하나가 얇은 선 열 개보다 아프다."""
    edges = offdiag_edges(Q)
    if not edges:
        return 0, 0.0, 0.0
    neg = [w for _, _, w in edges if w < 0]
    tot_w = sum(abs(w) for _, _, w in edges)
    return len(neg), len(neg) / len(edges), sum(-w for w in neg) / tot_w


def all_energies(Q, const, cap=16):
    """모든 상태의 에너지를 한 번에 계산 (정답지·검증용).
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
    return const + X @ d + np.einsum("si,ij,sj->s", X, U, X)


def bits_of(state, n):
    return tuple((state >> k) & 1 for k in range(n))


def truth_of(scn):
    """원문제 정답 (금액 최대, 동률이면 건수 최대)."""
    ok = brute_force(scn, verbose=False)
    return max(ok, key=lambda r: (r["value"], r["count"]))


def random_baseline(scn):
    """결제 결정만 무작위로 찍었을 때 정답률. QAOA 성적의 기준선."""
    n = len(scn["payments"])
    return 1.0 / (2 ** n)


def qubo_to_ising(Q, const):
    """0/1 변수를 +1/-1 로 바꾼 형태. 게이트 회로가 이걸 먹는다."""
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


def score_bits(scn, bits, n_pay):
    """비트열을 원문제 잣대로 채점. 모든 실험이 같은 잣대를 쓴다."""
    x = list(bits[:n_pay])
    feas, val, cnt, liq, _ = settle(scn, x)
    return dict(x=tuple(x), feasible=feas, value=val if feas else 0,
                count=cnt, liq=liq)