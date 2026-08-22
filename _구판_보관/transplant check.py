# -*- coding: utf-8 -*-
"""
transplant_check.py — 심사평 3 실험 ② "절차 무수정 이식" 예비 검증

  cd C:\\Users\\kimyo\\Desktop\\qsettle
  C:/Users/kimyo/miniconda3/envs/qsettle/python.exe transplant_check.py

주장 수위(합의됨): "판정 절차가 수정 없이 이식된다"까지만. 성능 일반화 금지.

여기서 '절차'란 측정 파이프라인이다:
  QUBO 대각(qubo_diag) -> 어닐링(anneal 동일 구현) -> P0/P1 -> 걸음 반응
이식 대상 두 개를 결제 문제와 똑같은 절차에 통과시킨다.
  ① 수 분할 (number partitioning) — QUBO 사상이 자명한 표준 문제
  ② MaxCut — 그래프 표준 문제
둘 다 우리 코드의 함수(qs_ionq.qubo_diag, apply_phase, apply_rx_all,
plus_state)를 '그대로' 쓴다. 한 줄도 수정하지 않는 것이 요점이다.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

from qs_ionq import apply_phase, apply_rx_all, plus_state, qubo_diag

DT = 1.5
LADDER = [2000, 3200, 5120]


def anneal_probs(diag, n, steps, dt=DT):
    """qs_probe2_v3.anneal 과 동일 구현 (측정 절차의 심장)."""
    lo = diag.min()
    dnorm = (diag - lo) / max(diag.max() - lo, 1e-12)
    psi = plus_state(n)
    for k in range(steps):
        s = (k + 0.5) / steps
        apply_phase(psi, dnorm, dt * s)
        apply_rx_all(psi, n, -dt * (1 - s))
    return np.abs(psi) ** 2


def measure(name, Q, const):
    n = Q.shape[0]
    diag = qubo_diag(Q, const, n)
    idx = np.arange(2 ** n, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.float64)
    E = const + np.einsum("si,ij,sj->s", X, Q, X)
    ground = E <= E.min() + 1e-9
    u = np.unique(np.round(E, 9))
    near1 = E <= (u[1] if len(u) > 1 else E.min()) + 1e-9

    print(f"\n[{name}] {n}큐빗 / 최적E {E.min():.3f} / 축퇴 {int(ground.sum())} "
          f"/ 무작위 P0 {ground.mean():.4f}")
    print(f"  {'걸음':>7}{'P0':>9}{'P1':>9}")
    rows = []
    for m in LADDER:
        t0 = time.perf_counter()
        p = anneal_probs(diag, n, m)
        P0, P1 = float(p[ground].sum()), float(p[near1].sum())
        rows.append((m, P0))
        print(f"  {m:>7}{P0:>9.4f}{P1:>9.4f}   ({time.perf_counter()-t0:.0f}초)")
    trend = ("상승" if rows[-1][1] > rows[0][1] + 1e-4 else
             ("정체" if abs(rows[-1][1] - rows[0][1]) <= 1e-4 else "하락"))
    print(f"  걸음 반응: {trend} / 무작위 대비 {rows[-1][1] / max(ground.mean(), 1e-12):.1f}배")
    return rows


# ── ① 수 분할: 숫자들을 두 묶음으로 나눠 합의 차를 최소화 ──────────────
# QUBO: (sum_i a_i s_i)^2, s in {-1,+1} -> x in {0,1} 변환
rng = np.random.default_rng(7)
a = rng.integers(3, 20, size=10).astype(float)          # 10큐빗
n = len(a)
Q = np.zeros((n, n))
for i in range(n):
    Q[i, i] = a[i] * a[i] - a[i] * a.sum()
    for j in range(i + 1, n):
        Q[i, j] = Q[j, i] = a[i] * a[j]
Q = Q * 4.0
const = float(a.sum() ** 2) / 1.0
print("=" * 66)
print(" 이식 검증 — 같은 측정 절차, 다른 문제 (코드 수정 0줄)")
print("=" * 66)
print(f"수 분할 대상: {a.astype(int).tolist()} (합 {int(a.sum())})")
measure("수 분할", Q, const)

# ── ② MaxCut: 무작위 그래프의 최대 절단 ────────────────────────────────
m_nodes = 10
G = (rng.random((m_nodes, m_nodes)) < 0.35)
G = np.triu(G, 1)
Q2 = np.zeros((m_nodes, m_nodes))
for i in range(m_nodes):
    for j in range(i + 1, m_nodes):
        if G[i, j]:
            Q2[i, i] -= 1
            Q2[j, j] -= 1
            Q2[i, j] += 2
edges = int(G.sum())
print(f"\nMaxCut 대상: 노드 {m_nodes}, 간선 {edges}")
measure("MaxCut", Q2, 0.0)

print("\n" + "=" * 66)
print(" 판독 기준")
print("  · 두 문제 모두에서 P0/P1/걸음반응이 산출되면 '절차 이식' 성립.")
print("  · 결과의 좋고 나쁨은 주장에 쓰지 않는다 (성능 일반화 금지).")
print("  · 8/19 본실험은 이 스크립트에 문제 크기·걸음만 늘려서 진행.")
print("=" * 66)