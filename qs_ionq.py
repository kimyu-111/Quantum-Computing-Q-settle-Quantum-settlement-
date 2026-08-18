"""
qs_ionq — 게이트(IonQ) 경로
================================================================
[이 파일이 푸는 문제들 — 실측으로 확인된 벽 3개와 해결책]

벽 1. 각도 요동: 시작점(시드)에 따라 정답률이 2.9%~83.3%까지 널뜀.
      게다가 같은 시드로 두 번 돌려도 결과가 뒤집힘(측정 무작위성).
  해결 ①  변형 9종을 같은 조건에서 시드 여러 개로 비교해 "진짜 이기는
          방법"을 가려낸다. 평균 대신 중앙값으로 판정(튄 값 방지).
  해결 ②  파라미터 전이: 각도를 작은 문제에서 한 번 배워두고,
          큰 문제에서는 다시 찾지 않고 갖다 쓴다.
          -> 요동의 원인(매번 새로 찾기)이 아예 사라지고,
             시간도 수십 배 줄어든다. (통하는지는 4단계 관문에서 검증)

벽 2. 규칙 위반: 문제가 커질수록 반칙 답이 85%까지.
  해결   수선기(qs_core.repair)가 반칙 답을 최소 수정 + 다시 켜기.
        여기서는 위반율을 그대로 기록해 "수선기가 왜 필수인가"의 증거로.

벽 3. 게이트 수 폭증(실기 예측): 오류 없는 시뮬레이터라 직접 겪지는
      않지만, 층수·결합수를 기록해 자원 추정의 재료로 남긴다.

[엔진에 대해 — 왜 상태벡터인가]
  실기 회로를 게이트 단위로 흉내내는 대신, 수학적으로 같은 결과를 주는
  상태벡터 계산을 쓴다. 24큐빗까지 한 대의 컴퓨터로 가능하고,
  이전에 쓰던 braket 로컬 시뮬레이터보다 수십 배 빠르다.
  (같은 수학이라는 것은 자가검사 13번이 확인한다)
================================================================
"""
import math
import time

import numpy as np
from scipy.optimize import minimize

import qs_core as C

CHUNK = 1 << 18          # 점수표를 만들 때 한 번에 처리하는 상태 수


# =============================================================
# PART 1. 상태벡터 엔진
# =============================================================
def qubo_diag(Q, const, n):
    """모든 상태의 점수를 담은 표 (길이 2의 n제곱).
       메모리가 터지지 않게 덩어리로 나눠 계산한다."""
    Q = np.asarray(Q, dtype=np.float64)
    total = 1 << n
    diag = np.empty(total, dtype=np.float64)
    for s0 in range(0, total, CHUNK):
        s1 = min(s0 + CHUNK, total)
        idx = np.arange(s0, s1, dtype=np.int64)
        X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.float64)
        diag[s0:s1] = const + np.einsum("si,si->s", X @ Q, X)
    return diag


def plus_state(n):
    return np.full(1 << n, 1.0 / math.sqrt(1 << n), dtype=np.complex128)


def warm_state(c_star, eps):
    """느슨한 답(0~1)만큼 기울인 시작 상태.
       0.8이면 '1일 확률 80%'로 기울여서 출발한다."""
    c = np.clip(np.asarray(c_star, dtype=float), eps, 1 - eps)
    thetas = 2 * np.arcsin(np.sqrt(c))
    psi = np.array([1.0 + 0j])
    for q in range(len(c)):                      # 큐빗 q = 오른쪽에서 q번째
        amp = np.array([math.cos(thetas[q] / 2), math.sin(thetas[q] / 2)],
                       dtype=np.complex128)
        psi = np.kron(amp, psi)
    return psi, thetas


def apply_phase(psi, dnorm, gamma):
    psi *= np.exp(-1j * gamma * dnorm)
    return psi


def _apply_1q(psi, n, q, M):
    """큐빗 q 하나에 2x2 게이트 M을 적용.
       ★ 복사를 한 번만 한다(예전엔 두 번). 20큐빗에서 두 배 빨라진다."""
    s = 1 << q
    v = psi.reshape(-1, 2, s)
    a = v[:, 0, :].copy()
    b = v[:, 1, :]
    v[:, 0, :] = M[0, 0] * a + M[0, 1] * b
    v[:, 1, :] = M[1, 0] * a + M[1, 1] * b
    return psi


def apply_rx_all(psi, n, beta):
    """모든 큐빗에 X 회전(믹서)."""
    c, s = math.cos(beta), math.sin(beta)
    M = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    for q in range(n):
        _apply_1q(psi, n, q, M)
    return psi


def apply_warm_mixer(psi, n, beta, thetas):
    """워름스타트용 믹서: 시작 상태에 축을 맞춘 회전.
       (시작만 바꾸고 믹서를 안 바꾸면 효과가 사라진다는 보고에 따름)"""
    for q in range(n):
        th = thetas[q]
        Ry = lambda t: np.array([[math.cos(t / 2), -math.sin(t / 2)],
                                 [math.sin(t / 2), math.cos(t / 2)]],
                                dtype=np.complex128)
        Rz = np.array([[np.exp(-1j * beta), 0], [0, np.exp(1j * beta)]],
                      dtype=np.complex128)
        M = Ry(th) @ Rz @ Ry(-th)
        _apply_1q(psi, n, q, M)
    return psi


def run_circuit(n, dnorm, gammas, betas, warm=None):
    if warm is None:
        psi = plus_state(n)
        for g, b in zip(gammas, betas):
            apply_phase(psi, dnorm, g)
            apply_rx_all(psi, n, b)
    else:
        psi, thetas = warm
        psi = psi.copy()
        for g, b in zip(gammas, betas):
            apply_phase(psi, dnorm, g)
            apply_warm_mixer(psi, n, b, thetas)
    return psi


def sample(psi, shots, rng):
    """실기처럼 측정을 흉내: 확률에 따라 shots번 뽑는다."""
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    cum = np.cumsum(probs)
    states = np.searchsorted(cum, rng.random(shots))
    uniq, cnt = np.unique(states, return_counts=True)
    return {int(s): int(c) for s, c in zip(uniq, cnt)}


# =============================================================
# PART 2. 목표함수 (평균 / 꼬리평균)
# =============================================================
def expectation(psi, diag, objective="mean", alpha=0.2, order=None):
    probs = np.abs(psi) ** 2
    if objective == "mean":
        return float(probs @ diag)
    # 꼬리평균: 점수 좋은 쪽 상위 alpha 확률만 평균
    if order is None:
        order = np.argsort(diag)
    p = probs[order]
    cp = np.cumsum(p)
    k = np.searchsorted(cp, alpha)
    take = p[:k + 1].copy()
    take[-1] -= max(0.0, cp[k] - alpha)
    return float((diag[order][:k + 1] * take).sum() / max(take.sum(), 1e-15))


# =============================================================
# PART 3. 변형 9종
# =============================================================
def tqa_init(p, dt=0.75):
    k = np.arange(1, p + 1)
    return np.concatenate([dt * (k - 0.5) / p, dt * (1 - (k - 0.5) / p)])


VARIANTS = {
    #  이름:        (목표,   출발,     워름eps, 벌점배수(학습, 선별))
    "기본":        ("mean", "random", None,   (1.0, 1.0)),
    "어닐링출발":  ("mean", "tqa",    None,   (1.0, 1.0)),
    "사다리":      ("mean", "ladder", None,   (1.0, 1.0)),
    "꼬리평균":    ("cvar", "random", None,   (1.0, 1.0)),
    "워름스타트":  ("mean", "random", 0.25,   (1.0, 1.0)),
    "워름0.10":    ("mean", "random", 0.10,   (1.0, 1.0)),
    "워름+꼬리":   ("cvar", "random", 0.10,   (1.0, 1.0)),
    "벌점이중화":  ("mean", "random", None,   (0.5, 5.0)),
    "전이":        ("mean", "bank",   None,   (1.0, 1.0)),   # 각도 재사용
}


def solve_qaoa(inst, variant="기본", p=2, seed=0, budget=60, shots=512,
               weights=(1.0, 0.0, 0.0), angle_bank=None, refine=0, ref=None):
    """한 번 풀기. 반환: 채점 결과 + 사용한 각도 + 평가 횟수 + 시간분해."""
    obj, init, warm_eps, (pen_tr, pen_sel) = VARIANTS[variant]
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    Q_sel, c_sel, npay, n, _ = C.build_qubo(inst, weights,
                                            penalty=C.PENALTY * pen_sel)
    if pen_tr == pen_sel:
        Q_tr, c_tr = Q_sel, c_sel
    else:
        Q_tr, c_tr, *_ = C.build_qubo(inst, weights,
                                      penalty=C.PENALTY * pen_tr)
    diag_tr = qubo_diag(Q_tr, c_tr, n)
    lo, span = diag_tr.min(), max(diag_tr.max() - diag_tr.min(), 1e-12)
    dnorm = (diag_tr - lo) / span            # 각도 이식이 되게 [0,1] 정규화
    order = np.argsort(diag_tr) if obj == "cvar" else None

    warm = None
    if warm_eps is not None:
        c_star = C.relax_qubo(Q_tr, c_tr)
        warm = warm_state(c_star, warm_eps)
    t_setup = time.perf_counter() - t0

    nfev = 0

    def loss(params, pp):
        nonlocal nfev
        nfev += 1
        psi = run_circuit(n, dnorm, params[:pp], params[pp:], warm=warm)
        return expectation(psi, diag_tr, obj, order=order)

    t1 = time.perf_counter()
    if init == "bank":                        # ★ 파라미터 전이
        if angle_bank is None:
            raise ValueError("전이 변형은 angle_bank 가 필요합니다")
        params = np.asarray(angle_bank, dtype=float)
        if refine > 0:
            params = minimize(lambda t: loss(t, p), params, method="COBYLA",
                              options={"maxiter": refine, "rhobeg": 0.1}).x
    elif init == "ladder":
        per = max(8, budget // p)
        prev = None
        for pp in range(1, p + 1):
            if prev is None:
                x0 = tqa_init(1)
            else:
                gp, bp = prev[:pp - 1], prev[pp - 1:]
                src = np.linspace(0, 1, pp - 1) if pp > 2 else np.array([0.5])
                dst = np.linspace(0, 1, pp)
                x0 = np.concatenate([np.interp(dst, src, gp),
                                     np.interp(dst, src, bp)])
            prev = minimize(lambda t: loss(t, pp), x0, method="COBYLA",
                            options={"maxiter": per, "rhobeg": 0.3}).x
        params = prev
    else:
        x0 = tqa_init(p) if init == "tqa" else \
            np.concatenate([rng.uniform(0, np.pi, p),
                            rng.uniform(0, np.pi / 2, p)])
        params = minimize(lambda t: loss(t, p), x0, method="COBYLA",
                          options={"maxiter": budget, "rhobeg": 0.3}).x
    t_opt = time.perf_counter() - t1

    t2 = time.perf_counter()
    psi = run_circuit(n, dnorm, params[:p], params[p:], warm=warm)
    counts = sample(psi, shots, rng)
    t_run = time.perf_counter() - t2

    sc = score_counts(inst, counts, npay, n, ref=ref, weights=weights,
                      Q=Q_sel, const=c_sel)
    sc.update(variant=variant, seed=seed, qubits=n, npay=npay,
              angles=[float(v) for v in params], nfev=nfev,
              t_setup=round(t_setup, 4), t_opt=round(t_opt, 4),
              t_run=round(t_run, 4))
    return sc


def score_counts(inst, counts, npay, n, ref=None, weights=(1.0, 0.0, 0.0),
                 top_repair=60, Q=None, const=None):
    """측정 결과를 채점. 세 가지를 함께 낸다.

    금액비     : 수선까지 마친 뒤의 최고 금액 / 최적 금액
                 ★ 이 지표는 방법을 못 가른다. 무작위 비트를 수선기에
                   넣어도 전 크기에서 1.00 이 나오기 때문이다(실측).
                   보고할 때는 반드시 C.random_repair_baseline() 과 나란히.
    수선전금액비: 수선을 안 거친, 가용한 표본만의 최고 금액 / 최적 금액
                 ★ 양자가 직접 낸 몫. 이게 진짜 비교 대상이다.
    에너지점수 : 뽑힌 표본들의 평균 점수가 얼마나 좋은가.
                 1.0 = 최적만큼 / 0.0 = 찍기와 같음 / 음수 = 찍기보다 못함.
                 ★ 표본 운이 아니라 <양자 상태 자체의 품질>을 재므로
                   작은 문제에서도 방법 간 차이가 드러난다. 예선의 주 지표.
    가용률     : 규칙을 지킨 표본 비율 (수선기 부담 지표)
    """
    ref = ref or C.exact_reference(inst, weights)
    total = sum(counts.values())
    feas_shots, best_val, best_bits = 0, -1.0, None
    best_raw = 0.0                       # 수선을 안 거친 값 (양자가 직접 낸 몫)
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    for st, cnt in items:
        bits = C.bits_of(st, n)
        if C.feasible(inst, bits):
            feas_shots += cnt
            best_raw = max(best_raw, C.raw_objectives(inst, bits)["settle"])
    for st, cnt in items[:top_repair]:
        bits = C.bits_of(st, n)
        fixed, _ = C.repair(inst, bits)
        val = C.raw_objectives(inst, fixed)["settle"]
        if val > best_val:
            best_val, best_bits = val, fixed
    denom = max(ref["best_settle"], 1e-9)

    e_score = None
    if Q is not None and ref.get("e_best") is not None:
        states = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
        w = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        Xs = ((states[:, None] >> np.arange(n)) & 1).astype(np.float64)
        Es = const + np.einsum("si,si->s", Xs @ Q, Xs)
        e_mean = float((Es * w).sum() / w.sum())
        span = ref["e_rand"] - ref["e_best"]
        if abs(span) > 1e-12:
            e_score = round((ref["e_rand"] - e_mean) / span, 4)

    return dict(value_ratio=round(best_val / denom, 4),
                value_ratio_raw=round(best_raw / denom, 4),   # 수선 전
                energy_score=e_score,
                best_settle=best_val, ref_settle=ref["best_settle"],
                feas_rate=round(feas_shots / total, 4),
                best_bits=list(best_bits[: len(inst.payments)]) if best_bits else None)


# =============================================================
# PART 4. 각도 은행 (전이의 재료)
# =============================================================
def rank_key(rows_of_variant):
    """변형 하나의 성적을 하나의 값으로. 에너지점수 우선, 없으면 금액비.
       ★ 금액비는 작은 문제에서 전부 1.00 이 되어 못 가른다(실측).
         에너지점수는 양자 상태 자체의 품질이라 크기와 무관하게 갈린다."""
    es = [r["energy_score"] for r in rows_of_variant
          if r.get("energy_score") is not None]
    if es:
        return float(np.median(es))
    return float(np.median([r["value_ratio"] for r in rows_of_variant]))


def build_angle_bank(results, variant_pool=("기본", "어닐링출발", "꼬리평균")):
    """예선 결과에서, 최적화형 변형들의 각도 중앙값을 은행으로 만든다."""
    rows = [r for r in results if r["variant"] in variant_pool]
    if not rows:
        return None
    best_var = max(sorted(set(r["variant"] for r in rows)),
                   key=lambda v: rank_key([r for r in rows
                                           if r["variant"] == v]))
    A = np.array([r["angles"] for r in rows if r["variant"] == best_var])
    return dict(source=best_var, angles=np.median(A, axis=0).tolist(),
                n_samples=len(A))