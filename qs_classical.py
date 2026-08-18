"""
qs_classical — 고전 솔버들
================================================================
네 가지가 들어 있다.

  1. sa_qubo    : 양자와 똑같은 문제지(QUBO)를 받는 담금질.
                  작은 문제의 공정 비교 상대. (팀원 코드 이식)
  2. sa_direct  : 대규모용 담금질. QUBO를 안 거치고 원문제를 바로 푼다.
                  결제 수천 건도 돌아간다. (대규모 = 고전 전용 약속)
  3. greedy     : 실제 은행이 하는 것과 닮은 어림법 2개.
                  value = 큰 결제부터 / fifo = 들어온 순서대로.
  4. 실험 2개   : ① 충격 품질저하 — "평시에 맞춘 어림법이 충격 상황에서
                    얼마나 못하게 되나" (예전 문서의 '구멍 2'를 푸는 실험)
                  ② 크기 곡선 — 결제 수를 키우며 시간·품질 측정
================================================================
"""
import time

import numpy as np

import qs_core as C


# =============================================================
# 1. QUBO 담금질 (작은 문제, 공정 비교용)
# =============================================================
def sa_qubo(inst, weights=(1.0, 0.0, 0.0), iters=20000, restarts=8, seed=0,
            ref=None):
    t0 = time.perf_counter()
    Q, const, npay, n, _ = C.build_qubo(inst, weights)
    rng = np.random.default_rng(seed)
    best_v, best_e = None, np.inf
    for r in range(restarts):
        v = rng.integers(0, 2, n).astype(float)
        e = C.energy(Q, const, v)
        T0, T1 = 50.0, 0.02
        for t in range(iters):
            T = T0 * (T1 / T0) ** (t / iters)
            i = rng.integers(n)
            v[i] = 1 - v[i]
            e2 = C.energy(Q, const, v)
            if e2 <= e or rng.random() < np.exp(min(0.0, (e - e2) / T)):
                e = e2
                if e < best_e:
                    best_e, best_v = e, v.copy()
            else:
                v[i] = 1 - v[i]
    dt = time.perf_counter() - t0
    bits = tuple(int(b) for b in best_v)
    fixed, _ = C.repair(inst, bits)
    ref = ref or C.exact_reference(inst, weights)
    val = C.raw_objectives(inst, fixed)["settle"]

    # 양자 쪽과 같은 잣대(에너지점수)로도 채점한다.
    # ★ 이게 없으면 f1 그래프에서 고전 선이 안 그려져 3자 비교가 안 된다.
    #   담금질은 답 하나만 내므로 '뽑힌 표본의 평균 점수' = 그 답의 점수.
    e_score = None
    if ref.get("e_best") is not None:
        span = ref["e_rand"] - ref["e_best"]
        if abs(span) > 1e-12:
            e_score = round((ref["e_rand"] - best_e) / span, 4)

    return dict(variant="고전SA(QUBO)", seed=seed, qubits=n, npay=npay,
                value_ratio=round(val / max(ref["best_settle"], 1e-9), 4),
                energy_score=e_score,
                best_settle=val, ref_settle=ref["best_settle"],
                feas_rate=1.0 if C.feasible(inst, bits) else 0.0,
                nfev=iters * restarts, t_setup=0.0, t_opt=round(dt, 4),
                t_run=0.0)


# =============================================================
# 2. 대규모 담금질 (원문제 직접, 결제 수천 건)
# =============================================================
def sa_direct(inst, iters=40000, restarts=4, seed=0, pen=1000.0):
    """결제 스위치만 뒤집는 담금질. 점수 갱신을 증분으로 해서 빠르다."""
    t0 = time.perf_counter()
    amounts = np.array(inst.amounts, dtype=float)
    A = C.coeff_matrix(inst)                       # (은행, 결제)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    npay = len(amounts)
    rng = np.random.default_rng(seed)

    best_x, best_e = None, np.inf
    for r in range(restarts):
        x = rng.integers(0, 2, npay).astype(float)
        net = A @ x
        viol = np.maximum(net - bal, 0).sum()
        e = -amounts @ x + pen * viol
        T0, T1 = float(amounts.max()), 0.05
        for t in range(iters):
            T = T0 * (T1 / T0) ** (t / iters)
            i = rng.integers(npay)
            delta = 1.0 - 2.0 * x[i]
            net2 = net + delta * A[:, i]
            viol2 = np.maximum(net2 - bal, 0).sum()
            e2 = -amounts @ x - amounts[i] * delta + pen * viol2
            if e2 <= e or rng.random() < np.exp(min(0.0, (e - e2) / T)):
                x[i] += delta
                net, viol, e = net2, viol2, e2
                if e < best_e:
                    best_e, best_x = e, x.copy()
    bits = tuple(int(b) for b in best_x)
    fixed, _ = C.repair(inst, bits)
    dt = time.perf_counter() - t0
    return fixed, dict(time=dt, evals=iters * restarts)


# =============================================================
# 3. 어림법 (실제 시스템 흉내)
# =============================================================
def greedy(inst, order="value"):
    """켤 수 있으면 켠다. order='value' 큰 것부터 / 'fifo' 들어온 순서."""
    t0 = time.perf_counter()
    amounts = inst.amounts
    npay = len(amounts)
    idxs = (sorted(range(npay), key=lambda k: -amounts[k])
            if order == "value" else list(range(npay)))
    x = [0] * npay
    for k in idxs:
        x[k] = 1
        if not C.feasible(inst, x):
            x[k] = 0
    return tuple(x), dict(time=time.perf_counter() - t0)


# =============================================================
# 4-①. 충격 품질저하 실험 (구멍 2를 푸는 실험)
# =============================================================
def shock_degradation(seeds=range(6), n_banks=6, budget_iters=15000,
                      verbose=True):
    """질문: 평시 물량에 맞춰둔 방법이, 장애 복구 직후의 비정형 상황에서
       품질이 얼마나 떨어지나?  (같은 예산, 같은 방법, 상황만 바꿈)
       속도 주장이 아니라 품질 주장 — 측정 가능해서 방어 가능하다."""
    rows = []
    for s in seeds:
        for mode, shock in (("평시", None), ("충격", C.SHOCK)):
            inst = C.gen_instance(n_banks=n_banks, seed=s, shock=shock)
            if not inst.payments:
                continue
            truth = C.milp_best_settle(inst)
            if not truth:
                continue
            g, _ = greedy(inst, "value")
            gv = C.raw_objectives(inst, g)["settle"]
            f, _ = greedy(inst, "fifo")
            fv = C.raw_objectives(inst, f)["settle"]
            xs, _ = sa_direct(inst, iters=budget_iters, restarts=2, seed=s)
            sv = C.raw_objectives(inst, xs)["settle"]
            rows.append(dict(seed=s, mode=mode, truth=truth,
                             greedy=gv / truth, fifo=fv / truth,
                             sa=sv / truth))
    out = {}
    for m in ("평시", "충격"):
        sub = [r for r in rows if r["mode"] == m]
        out[m] = {k: float(np.mean([r[k] for r in sub]))
                  for k in ("greedy", "fifo", "sa")}
    if verbose:
        print("  같은 예산, 상황만 바꿨을 때의 품질 (정답 대비, 1.0이 만점)")
        print(f"  {'방법':<10}{'평시':>8}{'충격':>8}{'하락폭':>9}")
        for k, name in (("greedy", "큰것부터"), ("fifo", "순서대로"),
                        ("sa", "담금질")):
            a, b = out["평시"][k], out["충격"][k]
            print(f"  {name:<10}{a*100:>7.1f}%{b*100:>7.1f}%{(b-a)*100:>+8.1f}%p")
    return dict(rows=rows, summary=out)


# =============================================================
# 4-②. 크기 곡선 (대규모 = 고전 전용)
# =============================================================
def scaling_curve(instances, sa_iters=30000, verbose=True):
    """결제 수를 키우며: 정확솔버 시간 / 어림법·담금질의 품질 격차."""
    rows = []
    if verbose:
        print(f"  {'결제':>6}{'은행':>5}{'MILP시간':>9}{'큰것부터':>9}"
              f"{'순서대로':>9}{'담금질':>8}{'담금질시간':>10}")
    for inst in instances:
        npay = len(inst.payments)
        t0 = time.perf_counter()
        truth = C.milp_best_settle(inst)
        t_milp = time.perf_counter() - t0
        if not truth:
            continue
        g, _ = greedy(inst, "value")
        f, _ = greedy(inst, "fifo")
        xs, info = sa_direct(inst, iters=sa_iters, restarts=2, seed=0)
        gv = C.raw_objectives(inst, g)["settle"] / truth
        fv = C.raw_objectives(inst, f)["settle"] / truth
        sv = C.raw_objectives(inst, xs)["settle"] / truth
        rows.append(dict(npay=npay, n_banks=len(inst.banks), truth=truth,
                         t_milp=t_milp, greedy=gv, fifo=fv, sa=sv,
                         t_sa=info["time"]))
        if verbose:
            print(f"  {npay:>6}{len(inst.banks):>5}{t_milp:>8.2f}s"
                  f"{gv*100:>8.1f}%{fv*100:>8.1f}%{sv*100:>7.1f}%"
                  f"{info['time']:>9.1f}s")
    return rows