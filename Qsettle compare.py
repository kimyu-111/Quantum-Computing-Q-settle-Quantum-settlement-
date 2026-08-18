"""
Q-Settle 교차 플랫폼 비교 (어댑터 통합판)
================================================================
설계 원칙 (핸드오프 문서 L-1 결정 1의 첫 구현):

  모든 솔버를  solve(Q, config) -> SolveResult  로 감싼다.
  같은 QUBO 행렬 하나를 4개 솔버에 그대로 넣고,
  같은 지표로 결과를 받는다.

  이게 "공정 비교"의 물적 증거다.
  본선에서 "입력이 다르잖아요" 공격을 막는 것도 이 구조다.

솔버 4종:
  brute  - 전수 탐색. 정답지. 큐빗 18개까지만.
  sa     - 시뮬레이티드 어닐링. 고전 휴리스틱 기준선.
  ionq   - 게이트 방식 QAOA. Braket 로컬 시뮬레이터.
  pasqal - 중성원자 아날로그 QAA. Pulser 에뮬레이터.
================================================================
"""
import itertools
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize

# 토이 코드에서 QUBO 빌더 등을 가져온다
_src = open("qsettle_toy.py",encoding="utf-8").read()
exec(compile(_src[:_src.index("if __name__")], "toy", "exec"))


# =============================================================
# PART 1. 공통 결과 규격 (SolveResult)
# =============================================================
@dataclass
class SolveResult:
    backend: str                      # 어느 솔버인가
    best_bits: tuple                  # 가장 좋은 비트열
    best_energy: float                # 그 에너지
    samples: dict = field(default_factory=dict)   # 비트열 -> 횟수
    shots: int = 0
    seed: int = 0
    # 시간 분해
    t_setup: float = 0.0              # 준비 (임베딩, 컴파일)
    t_run: float = 0.0                # 실행
    t_total: float = 0.0
    # 백엔드 고유 메타
    meta: dict = field(default_factory=dict)


# =============================================================
# PART 2. QUBO <-> 이징 변환 (게이트 방식이 쓴다)
# =============================================================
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


# =============================================================
# PART 3. 솔버 어댑터 4종
# =============================================================
def solve_brute(Q, const, cfg):
    """전수 탐색. 정답지 생성용."""
    t0 = time.time()
    n = len(Q)
    best_e, best_z = float("inf"), None
    for z in itertools.product([0, 1], repeat=n):
        e = energy(Q, const, z)
        if e < best_e:
            best_e, best_z = e, z
    t = time.time() - t0
    return SolveResult("brute", best_z, best_e, {best_z: 1}, 1, 0,
                       0.0, t, t, {"states": 2 ** n})


def solve_sa(Q, const, cfg):
    """시뮬레이티드 어닐링. 고전 휴리스틱 기준선."""
    t0 = time.time()
    n = len(Q)
    seed = cfg.get("seed", 0)
    iters = cfg.get("sa_iters", 60000)
    restarts = cfg.get("sa_restarts", 20)
    rng = random.Random(seed)
    counts = {}
    best_e, best_z = float("inf"), None
    for r in range(restarts):
        z = [rng.randint(0, 1) for _ in range(n)]
        e = energy(Q, const, z)
        T0, T1 = 50.0, 0.01
        for t in range(iters):
            T = T0 * (T1 / T0) ** (t / iters)
            i = rng.randrange(n)
            z[i] ^= 1
            e2 = energy(Q, const, z)
            if e2 <= e or rng.random() < math.exp(min(0, (e - e2) / T)):
                e = e2
            else:
                z[i] ^= 1
        key = tuple(z)
        counts[key] = counts.get(key, 0) + 1
        if e < best_e:
            best_e, best_z = e, key
    t = time.time() - t0
    return SolveResult("sa", best_z, best_e, counts, restarts, seed,
                       0.0, t, t, {"iters": iters, "restarts": restarts})


def solve_ionq(Q, const, cfg):
    """게이트 방식 QAOA (Braket 로컬 시뮬레이터, IonQ 게이트셋)."""
    from braket.circuits import Circuit
    from braket.devices import LocalSimulator
    sim = LocalSimulator("braket_sv")

    t0 = time.time()
    n = len(Q)
    h, J, off = qubo_to_ising(Q, const)
    p = cfg.get("p", 2)
    shots = cfg.get("shots", 1500)
    seed = cfg.get("seed", 0)
    maxiter = cfg.get("maxiter", 80)

    def build(g, b):
        c = Circuit()
        for q in range(n):
            c.h(q)
        for gamma, beta in zip(g, b):
            for (i, j), w in J.items():
                c.zz(i, j, 2 * gamma * w)
            for q in range(n):
                if abs(h[q]) > 1e-12:
                    c.rz(q, 2 * gamma * h[q])
            for q in range(n):
                c.rx(q, 2 * beta)
        return c

    def expect(params):
        counts = sim.run(build(params[:p], params[p:]),
                         shots=shots).result().measurement_counts
        tot = sum(counts.values())
        return sum(energy(Q, const, [int(x) for x in bs]) * c
                   for bs, c in counts.items()) / tot

    t_setup = time.time() - t0
    t1 = time.time()
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.uniform(0, np.pi, p),
                         rng.uniform(0, np.pi / 2, p)])
    res = minimize(expect, x0, method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": 0.3})
    circ = build(res.x[:p], res.x[p:])
    counts = sim.run(circ, shots=shots).result().measurement_counts
    t_run = time.time() - t1

    samples = {tuple(int(x) for x in bs): c for bs, c in counts.items()}
    best = min(samples, key=lambda z: energy(Q, const, z))
    return SolveResult("ionq", best, energy(Q, const, best), samples,
                       shots, seed, t_setup, t_run, t_setup + t_run,
                       {"p": p, "two_q_gates": len(J) * p,
                        "depth": circ.depth, "cobyla_evals": res.nfev})


def solve_pasqal(Q, const, cfg):
    """중성원자 아날로그 QAA (Pulser 에뮬레이터)."""
    from pulser import Pulse, Sequence, Register
    from pulser.devices import AnalogDevice
    from pulser.waveforms import InterpolatedWaveform
    from pulser_simulation import QutipEmulator

    t0 = time.time()
    n = len(Q)
    seed = cfg.get("seed", 0)
    shots = cfg.get("shots", 1500)
    C6 = AnalogDevice.interaction_coeff
    rmin, rmax = AnalogDevice.min_atom_distance, AnalogDevice.max_radial_distance

    # 목표 결합 행렬. 음수는 물리적으로 못 만들어서 0으로 자른다.
    target = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            target[i, j] = target[j, i] = Q[i][j]
    n_neg = int((target < -1e-9).sum() // 2)
    clipped = np.clip(target, 0, None)
    scale = clipped.max()
    if scale > 0:
        clipped = clipped / scale * 20.0

    def loss(flat):
        pos = flat.reshape(n, 2)
        d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(n)
        inter = C6 / d ** 6
        np.fill_diagonal(inter, 0)
        err = np.sum((inter - clipped) ** 2)
        close = np.sum(np.clip(rmin - (d + np.eye(n) * 999), 0, None) ** 2)
        far = np.sum(np.clip(np.linalg.norm(pos, axis=1) - rmax, 0, None) ** 2)
        return err + 1e6 * close + 1e6 * far

    rng = np.random.default_rng(seed)
    best_fit = None
    for _ in range(cfg.get("embed_tries", 15)):
        x0 = rng.uniform(-rmax / 2, rmax / 2, size=2 * n)
        r = minimize(loss, x0, method="Nelder-Mead",
                     options={"maxiter": 15000, "fatol": 1e-8})
        if best_fit is None or r.fun < best_fit.fun:
            best_fit = r
    pos = best_fit.x.reshape(n, 2)

    d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(n)
    achieved = C6 / d ** 6
    np.fill_diagonal(achieved, 0)
    iu = np.triu_indices(n, 1)
    fit20 = int((np.abs(achieved[iu] - clipped[iu]) < 0.2 * 20.0).sum())
    t_setup = time.time() - t0

    # 단열 통과
    t1 = time.time()
    reg = Register.from_coordinates(pos, prefix="q")
    seq = Sequence(reg, AnalogDevice)
    seq.declare_channel("ising", "rydberg_global")
    ch = AnalogDevice.channels["rydberg_global"]
    omega = min(ch.max_amp * 0.9, 12.0)
    delta = min(ch.max_abs_detuning * 0.5, 20.0)
    dur = cfg.get("duration", 4000)
    seq.add(Pulse(InterpolatedWaveform(dur, [1e-9, omega, 1e-9]),
                  InterpolatedWaveform(dur, [-delta, 0, delta]), 0), "ising")
    counts = QutipEmulator.from_sequence(seq).run().sample_final_state(
        N_samples=shots)
    t_run = time.time() - t1

    samples = {tuple(int(x) for x in bs): c for bs, c in counts.items()}
    best = min(samples, key=lambda z: energy(Q, const, z))
    return SolveResult("pasqal", best, energy(Q, const, best), samples,
                       shots, seed, t_setup, t_run, t_setup + t_run,
                       {"neg_links_dropped": n_neg,
                        "links_fit_within_20pct": fit20,
                        "total_links": len(iu[0])})


SOLVERS = {"brute": solve_brute, "sa": solve_sa,
           "ionq": solve_ionq, "pasqal": solve_pasqal}


# =============================================================
# PART 4. 공통 채점
# =============================================================
def score(res: SolveResult, scn, n_pay, truth_bits, truth_val):
    """모든 솔버를 같은 잣대로 평가한다."""
    tot = sum(res.samples.values())
    exact = sum(c for z, c in res.samples.items()
                if tuple(z[:n_pay]) == truth_bits)
    feas = sum(c for z, c in res.samples.items()
               if settle(scn, list(z[:n_pay]))[0])
    # 최량해의 결제 품질
    bx = list(res.best_bits[:n_pay])
    bf, bval, bcnt, bliq, _ = settle(scn, bx)
    return dict(
        backend=res.backend,
        best_x=tuple(bx),
        best_feasible=bf,
        best_value=bval if bf else 0,
        gap=(truth_val - (bval if bf else 0)),
        hit_rate=exact / tot if tot else 0,
        feas_rate=feas / tot if tot else 0,
        t_setup=res.t_setup, t_run=res.t_run, t_total=res.t_total,
        meta=res.meta,
    )


# =============================================================
# PART 5. 인스턴스 생성기
# =============================================================
def make_instance(B, M, seed=0, maxamt=3, liq=2):
    rng = random.Random(seed)
    banks = [chr(65 + i) for i in range(B)]
    pays = []
    for _ in range(M):
        s, d = rng.sample(banks, 2)
        pays.append((s, d, rng.randint(1, maxamt)))
    return {"name": f"B{B}M{M}s{seed}", "banks": banks,
            "liquidity": {b: liq for b in banks}, "payments": pays}


# =============================================================
# PART 6. 실행
# =============================================================
if __name__ == "__main__":
    PENALTY = 2.0

    print("=" * 78)
    print("교차 플랫폼 비교 - 같은 QUBO, 4개 솔버, 같은 지표")
    print("=" * 78)

    rows = []
    for M in [3, 4, 5, 6, 7]:
        scn = make_instance(3, M, seed=1)
        Q, const, tot, n, sb = build_qubo(scn, PENALTY)
        links = sum(1 for i in range(tot) for j in range(i + 1, tot)
                    if abs(Q[i][j]) > 1e-9)

        ok = brute_force(scn, verbose=False)
        truth = max(ok, key=lambda r: (r["value"], r["count"]))

        print(f"\n{'-'*78}")
        print(f"[결제 {M}건 / 은행 3개]  큐빗 {tot}개 (결제 {n} + 슬랙 {tot-n}), "
              f"결합 {links}개")
        print(f"  고전 정답: x={truth['bits']} 금액={truth['value']}")
        print(f"  {'솔버':<8}{'최량해':<14}{'금액':>5}{'격차':>5}"
              f"{'정답률':>8}{'가용률':>8}{'준비':>8}{'실행':>8}")

        for name in ["brute", "sa", "ionq", "pasqal"]:
            cfg = dict(seed=1, shots=1500, p=2, maxiter=70,
                       sa_iters=40000, sa_restarts=15, embed_tries=12)
            try:
                r = SOLVERS[name](Q, const, cfg)
                s = score(r, scn, n, truth["bits"], truth["value"])
                mark = "" if s["best_feasible"] else " ★위반"
                print(f"  {name:<8}{str(s['best_x']):<14}"
                      f"{s['best_value']:>5}{s['gap']:>5}"
                      f"{s['hit_rate']*100:>7.1f}%{s['feas_rate']*100:>7.1f}%"
                      f"{s['t_setup']:>7.1f}s{s['t_run']:>7.1f}s{mark}")
                rows.append((M, tot, links, name, s))
            except Exception as e:
                print(f"  {name:<8}실패: {type(e).__name__}: {str(e)[:45]}")
                rows.append((M, tot, links, name, None))

    # ---------- 요약 ----------
    print("\n" + "=" * 78)
    print("스케일링 요약 - 크기가 커지면 누가 먼저 무너지나")
    print("=" * 78)
    print(f"  {'결제':>4}{'큐빗':>5}{'결합':>5}"
          f"{'SA격차':>8}{'IonQ격차':>9}{'Pasqal격차':>11}"
          f"{'IonQ시간':>9}{'Pasqal시간':>11}")
    for M in [3, 4, 5, 6, 7]:
        d = {n: s for (m, t, l, n, s) in rows if m == M}
        meta = [(t, l) for (m, t, l, n, s) in rows if m == M][0]
        def g(k):
            return f"{d[k]['gap']}" if d.get(k) else "-"
        def tt(k):
            return f"{d[k]['t_total']:.1f}s" if d.get(k) else "-"
        print(f"  {M:>4}{meta[0]:>5}{meta[1]:>5}"
              f"{g('sa'):>8}{g('ionq'):>9}{g('pasqal'):>11}"
              f"{tt('ionq'):>9}{tt('pasqal'):>11}")
    print("\n  격차 = 고전 정답 금액 - 그 솔버가 찾은 금액 (0이면 정답)")


# =============================================================
# PART 7. 슬랙 없는 정식화 (부록: 병목 해소 시도 기록)
# =============================================================
# 슬랙 변수가 큐빗의 60~70%를 잡아먹는다는 게 최대 병목이었다.
# 슬랙 없이 부등식을 넣는 방법(unbalanced penalization)을 시도했다.
#   h >= 0  ->  벌점 = -l1*h + l2*h^2
# 결과: 큐빗은 대폭 줄지만 해가 지나치게 보수적으로 변한다.
#       -l1*h 항이 "잔고를 많이 남겨라"로 작동해서 결제를 안 하는 쪽으로 쏠린다.
# 결론: 큐빗과 해 품질의 맞바꿈. 공짜 점심 없음. (실측 기록 있음)

def build_qubo_unbalanced(scn, l1, l2):
    banks, pays = scn["banks"], scn["payments"]
    n = len(pays)
    Q = [[0.0] * n for _ in range(n)]
    const = 0.0
    for i, (s, d, v) in enumerate(pays):
        const += v
        Q[i][i] -= v
    for b in banks:
        terms, c0 = [], float(scn["liquidity"][b])
        for i, (s, d, v) in enumerate(pays):
            if d == b: terms.append((i, +v))
            if s == b: terms.append((i, -v))
        const += -l1 * c0
        for j, a in terms:
            Q[j][j] += -l1 * a
        const += l2 * c0 * c0
        for j, a in terms:
            Q[j][j] += l2 * (2 * c0 * a + a * a)
        for u in range(len(terms)):
            for w in range(u + 1, len(terms)):
                j1, a1 = terms[u]; j2, a2 = terms[w]
                lo, hi = min(j1, j2), max(j1, j2)
                Q[lo][hi] += l2 * 2 * a1 * a2
    return Q, const, n