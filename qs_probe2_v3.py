"""
qs_probe2_v3 — 탐침 2 원인 분해판

v2 는 그대로 둔다. v3 는 v2 의 관측을 '원인 후보 제거'로 바꾸기 위한 판이다.

v2 에서 확인된 것 (스모크 4개 인스턴스)
  · P0(최적 적중)는 정체하는데 P1(최적-1양자 이내)은 계속 오른다 — 전 인스턴스
  · p6-half 는 P0 가 0.2023 -> 0.2174 -> 0.2032 로 비단조
  · 총 진화시간 T = 걸음 x dt 를 고정하면 dt 를 30배 미세하게 해도 P0 불변
  · 9큐빗 직접 대각화: 최소 간격 0.0181, 위치 s = 0.99 (끝점)

v3 에서 고친 것 다섯

  ① 모드 분리
     v2 는 시간 예산이 끝나면 잘랐다. 그러면 큐빗이 커질수록 걸음을 적게 받아
     'P0 하락 = 문제가 어려워서'와 'P0 하락 = 걸음을 덜 줘서'가 뒤섞인다(교락).
     v3 : fixed_steps(모든 크기에 같은 걸음 사다리 — Q1 판정 전용)
          time_budget(실제 실행 가능성 평가 전용)
     ★ Q1 판정은 fixed_steps 결과만 쓴다.

  ② Q2 집계 필터
     v2 는 slope 가 있기만 하면 비를 계산했다. 실제로 R² 0.145 에 slope 가
     양수인 잡음 적합이 집계에 들어갔다. 오류 없이 답만 조용히 틀리는 종류다.
     v3 : slope < 0, R² >= 0.9, hardness > 0, 양쪽 모두 같은 구간 — 넷 다 만족해야 집계.

  ③ 직접 스펙트럼 간격 측정
     H(s) = s·diag(dnorm) - (1-s)·Σ X_i 를 직접 대각화해 최소 간격과 그 위치를 잰다.
     n <= 12 는 조밀 행렬, 13~14 는 성긴 행렬, 그 이상은 건너뛴다.
     s 전 구간 균일 스캔이 아니라 거칠게 훑고 최솟값 주변만 조인다.

  ④ 부족분 분포 (에너지 거리)
     P0/P1 은 같은 곡선의 두 점일 뿐이다. v3 는 곡선 전체를 저장한다.
     P(최적에서 q양자 이내) 를 q = 0,1,2,3,5,10 에 대해 낸다.

  ⑤ 서술 규율
     · P0 의 비단조성을 '단열 정리 위반'이라 부르지 않는다.
       단열 정리는 이상적 연속 진화의 충분조건이지, 유한 시간·유한 분해능·
       특정 측정집합에서 P0(T) 가 T 에 대해 단조여야 한다는 주장이 아니다.
     · T ~ 1/간격^2 을 '필요 시간'으로 쓰지 않는다. 규모 기준일 뿐이며,
       특히 최소 간격이 끝점에 있으면 단일 간격 공식으로 시간을 단정할 수 없다.
     · 출력은 관측 / 해석 / 미증명 세 층으로 나눈다.

실행
  Q1 (크기 효과):
    python qs_probe2_v3.py --csv 합성데이터_은행거래_202606.csv \
        --mode fixed_steps --ladder 6 8 10 --max-qubits 14 --out probe2_v3_q1.json
  실행 가능성:
    python qs_probe2_v3.py --csv ... --mode time_budget --ladder 8 10 12 14 \
        --max-qubits 20 --time-budget 300 --out probe2_v3_feas.json
"""
import argparse
import json
import time

import numpy as np

import qs_core as C
from qs_classical import greedy
from qs_ionq import apply_phase, apply_rx_all, plus_state, qubo_diag

# ★ 버전 표시 — 실행 첫 줄에 찍힌다.
#   옛 파일을 돌리고 있는지 눈으로 확인할 수 있어야 한다(실제로 두 번 겪었다).
__version__ = "v3.4"
FEATURES = ("ARPACK방어 / 조밀12큐빗 / 난이도목표 / 조각선택큐빗필터 / "
            "Q1직접 / 채널개폐 / 적응형e / 예외격리")

# ── 걸음 사다리 ─────────────────────────────────────────────────────────────
STEP_START = 2000          # 예선에서 상한이었던 값을 하한으로
STEP_GROWTH = 1.6
STEP_POINTS = 8            # fixed_steps 모드의 기본 점 개수
SUCCESS_TARGET = 0.5
DT = 1.5
CHUNK = 1 << 18
SAT_FLOOR = 1e-9

# ── 직접 대각화 상한 ────────────────────────────────────────────────────────
GAP_DENSE_MAX = 12         # 이하: 조밀 행렬.
                           # 12큐빗 = 4096x4096 = 134MB, eigh 로 수십 초.
                           # ARPACK 이 뭉친 고유값에서 죽는 것보다 훨씬 안전하다.
                           # 13큐빗(8192) 부터는 조밀이 O(N^3) 로 감당 불가라 성긴 유지.
                           # 14큐빗 조밀은 2GB·수십 분이라 현실적이지 않다.
GAP_SPARSE_MAX = 16        # 이하: 성긴 행렬. 초과: 측정 안 함
DENSE_FALLBACK_MAX = 8192  # 성긴 solver 실패 시 이 크기까지는 조밀로 재시도
K_LEVELS_CAP = 48          # 요청 고유값 상한. 축퇴가 크면 여기서 자른다
SHORTFALL_Q = (0, 1, 2, 3, 5, 10)


def step_ladder(points=STEP_POINTS):
    return [int(round(STEP_START * STEP_GROWTH ** k)) for k in range(points)]


# ============================================================================
# 목표집합과 부족분 (④)
# ============================================================================
def settle_values(inst, n, npay):
    """모든 상태의 결제 금액. 규칙 위반 상태는 -1 로 표시한다."""
    A = C.coeff_matrix(inst)
    bal = np.array([inst.balances[b] for b in inst.banks], float)
    amt = np.array(inst.amounts, float)
    total = 1 << n
    fs = np.full(total, -1.0, dtype=np.float64)
    for s0 in range(0, total, CHUNK):
        idx = np.arange(s0, min(s0 + CHUNK, total), dtype=np.int64)
        Xp = ((idx[:, None] >> np.arange(npay)) & 1).astype(np.float64)
        ok = np.all(Xp @ A.T <= bal[None, :] + 1e-9, axis=1)
        fs[idx] = np.where(ok, Xp @ amt, -1.0)
    return fs


def shortfall_profile(probs, fs, best, dn=None, u_levels=None):
    """
    질량이 어디에 실렸는가. 두 축으로 잰다.

    (가) 결제 금액 축 — 부족분(양자 단위)
      feasible_mass : 규칙을 지킨 상태에 실린 확률
      cum[q]        : P(최적에서 q양자 이내)   q=0 이 P0, q=1 이 P1
      mean_shortfall: 가용 상태만의 평균 부족분

    (나) QUBO 에너지 축 — 최적 에너지로부터의 거리 (검토 반영으로 추가)
      dE_mean/median/quantiles : ΔE = (E - E_best) / 전체 에너지 폭
      level_rank_cum[r]        : 질량의 몇 %가 하위 r번째 준위 안에 있는가
      ★ (가)는 평가함수 기준, (나)는 해밀토니안 기준이다.
        둘이 같은 그림을 주면 P0/P1 분리가 평가함수의 우연이 아니라
        에너지 지형과 연결된 것이라고 말할 수 있다.

    participation : 1 / Σp²  — 전체 계산 기저 분포 위에서 계산한다.
                    (가용 상태만으로 재정규화한 값이 아님. 정의를 고정한다)
    """
    feas = fs >= 0
    fmass = float(probs[feas].sum())
    cum = {q: float(probs[feas & (fs >= best - q - 1e-9)].sum())
           for q in SHORTFALL_Q}
    if fmass > 1e-15:
        w = probs[feas] / fmass
        mean_sf = float((w * (best - fs[feas])).sum())
    else:
        mean_sf = float("nan")
    out = dict(feasible_mass=round(fmass, 6),
               cum={str(k): round(v, 6) for k, v in cum.items()},
               mean_shortfall=round(mean_sf, 4),
               participation=round(float(1.0 / max((probs ** 2).sum(), 1e-300)), 2),
               participation_def="1/sum(p^2) over ALL computational basis states")

    if dn is not None:
        dE = dn - dn.min()                       # 정규화된 에너지 거리
        order = np.argsort(dE)
        cw = np.cumsum(probs[order])
        qs = {}
        for qq in (0.1, 0.25, 0.5, 0.75, 0.9):
            i = int(np.searchsorted(cw, qq))
            qs[str(qq)] = round(float(dE[order][min(i, len(dE) - 1)]), 8)
        rank_cum = {}
        if u_levels is not None:
            for r in (1, 2, 3, 5, 10, 20):
                if r <= len(u_levels):
                    thr = u_levels[r - 1] - u_levels[0]
                    rank_cum[str(r)] = round(float(probs[dE <= thr + 1e-12].sum()), 6)
        out.update(dE_mean=round(float((probs * dE).sum()), 8),
                   dE_quantiles=qs,
                   dE_at_ground=round(float(probs[dE <= 1e-12].sum()), 6),
                   level_rank_cum=rank_cum)
    return out


# ============================================================================
# 어닐링
# ============================================================================
def anneal(diag, n, steps, dt=DT):
    """이산 단열 진화. 확률 분포를 그대로 돌려준다 (표본 추출 없음)."""
    lo = diag.min()
    dnorm = (diag - lo) / max(diag.max() - lo, 1e-12)
    psi = plus_state(n)
    for k in range(steps):
        s = (k + 0.5) / steps
        apply_phase(psi, dnorm, dt * s)
        apply_rx_all(psi, n, -dt * (1 - s))
    return np.abs(psi) ** 2


# ============================================================================
# ③ 직접 스펙트럼 간격
# ============================================================================
def classical_spectrum(diag, top_bands=(0.001, 0.01, 0.05)):
    """
    ★ v3 의 주 측정. 대각화가 필요 없고 정확하다.

    ★★ 명명 주의 (검토 반영)
      여기서 재는 값은 'annealing 최소 spectral gap' 이 아니다.
      정확한 이름은
        "최종 문제 해밀토니안(QUBO)의 바닥상태 축퇴 다발과
         그 바깥 첫 준위 사이의 고전적 에너지 간격"
      이다. H(s) 전 구간의 최소 간격과는 다른 양이므로 섞어 쓰면 안 된다.

    재는 것:
      ground_degeneracy    : 바닥 다발 크기
      classical_gap        : 위 정의의 간격 (전체 에너지 폭으로 정규화)
      hamming_to_excited   : 바닥 다발 -> 첫 들뜸 준위의 최소 해밍 거리
                             1 이면 횡자기장과 1차로 결합, 3 이면 3차라
                             섞이는 세기가 (1-s)^k 로 훨씬 약하다.
                             (실측: 해밍 3 이었고, 이 때문에 1차 섭동으로
                              분리 지점을 추정한 초기 계산이 빗나갔다)
      levels_in_band       : 바닥에서 x% 띠 안 준위 수 (저준위 밀집도)

    ※ '(1-s) 가 간격보다 작아지는 s' 같은 손계산 추정치는 여기서 내지 않는다.
      해밍 거리가 1 이 아니면 그 유도가 성립하지 않으며,
      실제 교차 지점은 manifold_crossing() 으로 '측정'한다.
    """
    lo, hi = float(diag.min()), float(diag.max())
    width = max(hi - lo, 1e-300)
    dn = (diag - lo) / width
    u = np.unique(np.round(dn, 12))
    G = np.flatnonzero(dn <= dn.min() + 1e-9)
    d = int(len(G))
    gap = float(u[1] - u[0]) if len(u) > 1 else 0.0

    hd = None
    if len(u) > 1:
        E1 = np.flatnonzero(np.abs(dn - u[1]) < 1e-12)
        hd = int(min(bin(int(a) ^ int(b)).count("1")
                     for a in G[:64] for b in E1[:64]))
    return dict(measured=True,
                ground_degeneracy=d,
                n_distinct_levels=int(len(u)),
                classical_gap=gap,
                hamming_to_excited=hd,
                spectral_width=width,
                levels_in_band={str(b): int((u <= b).sum()) for b in top_bands})


def manifold_crossing(diag, n, n_points=14, lo_exp=-5.0, hi_exp=-1.0):
    """
    바닥 다발이 '가장 낮은 d개'이기를 멈추는 지점을 측정한다.

    (1-s) 를 로그 간격으로 키우며 s=1 쪽에서 내려온다. 두 사건을 따로 잡는다.
      s_order_break : 다발 바깥 준위가 다발 안쪽 아래로 내려오는 첫 지점
                      (간격이 음수가 되는 지점)
      s_track_break : 겹침 추적이 깨지는 첫 지점
    둘 다 '측정값'이며, 손계산 추정치를 대체한다.
    """
    if n > GAP_SPARSE_MAX:
        return dict(measured=False, reason=f"{n}큐빗 > 상한 {GAP_SPARSE_MAX}")
    N = 1 << n
    lo = diag.min()
    dn = (diag - lo) / max(diag.max() - lo, 1e-12)
    G = np.flatnonzero(dn <= dn.min() + 1e-9)
    d = len(G)
    if d >= N - 2:
        return dict(measured=False, reason="바닥 다발이 전체와 같다")
    k = int(min(d + 8, K_LEVELS_CAP, N - 2))
    if k < d + 1:
        return dict(measured=False,
                    reason=f"바닥 축퇴 {d}겹이 고유값 상한 {K_LEVELS_CAP} 을 넘음")
    # 축퇴가 크면 성긴 solver 가 뭉친 고유값에서 수렴하지 못한다 -> 조밀로
    sparse = (n > GAP_DENSE_MAX) and (k <= 24 or N > DENSE_FALLBACK_MAX)

    t0 = time.perf_counter()
    prev = np.zeros((N, d))
    prev[G, np.arange(d)] = 1.0
    s_order, s_track, pts = None, None, []
    for e in np.linspace(lo_exp, hi_exp, n_points):
        sv = 1.0 - 10.0 ** e
        w, V = _levels_at(dn, n, float(sv), k, sparse)
        ov = (np.abs(prev.T @ V) ** 2).sum(axis=0)
        ins = np.zeros(len(w), dtype=bool)
        ins[np.argsort(-ov)[:d]] = True
        conf = float(ov[ins].min())
        gap = float(w[~ins].min() - w[ins].max())
        pts.append([round(float(sv), 6), round(gap, 8), round(conf, 4)])
        if gap < 0 and s_order is None:
            s_order = float(sv)
        if conf < 0.5:
            s_track = float(sv)
            break
        prev = V[:, ins]

    pos = [p[1] for p in pts if p[1] > 0]
    return dict(measured=True, method="sparse" if sparse else "dense",
                k_requested=k,
                ground_degeneracy=d,
                s_order_break=s_order, s_track_break=s_track,
                min_positive_gap=(float(min(pos)) if pos else None),
                scan=pts, seconds=round(time.perf_counter() - t0, 1))


def tracked_gap(diag, n, coarse=24, track_cut=0.5):
    """
    참고용 — 단열 연속 추적으로 최소 간격을 재려는 시도.
    s=1 의 바닥 다발에서 거꾸로 내려오며 겹침으로 준위를 따라간다.
    추적이 깨지면 그 사실과 지점을 그대로 기록한다 (실패도 결과다).
    """
    if n > GAP_SPARSE_MAX:
        return dict(measured=False,
                    reason=f"{n}큐빗은 직접 대각화 상한({GAP_SPARSE_MAX}) 초과")
    sparse = n > GAP_DENSE_MAX
    N = 1 << n
    lo = diag.min()
    dnorm = (diag - lo) / max(diag.max() - lo, 1e-12)
    G = np.flatnonzero(dnorm <= dnorm.min() + 1e-9)
    d = len(G)
    if d >= N - 2:
        return dict(measured=False, reason="바닥 다발이 전체와 같다")
    k = min(d + 8, N - 2)

    t0 = time.perf_counter()
    prev = np.zeros((N, d))
    prev[G, np.arange(d)] = 1.0
    pts, ok, broke, min_conf = [], True, None, 1.0
    for sv in np.linspace(0.9999, 0.05, coarse):
        w, V = _levels_at(dnorm, n, float(sv), k, sparse)
        ov = (np.abs(prev.T @ V) ** 2).sum(axis=0)
        inside = np.zeros(len(w), dtype=bool)
        inside[np.argsort(-ov)[:d]] = True
        conf = float(ov[inside].min())
        min_conf = min(min_conf, conf)
        if inside.all():
            break
        pts.append((float(sv), float(max(w[~inside].min() - w[inside].max(), 0.0)), conf))
        if conf < track_cut:
            ok, broke = False, float(sv)
            break
        prev = V[:, inside]

    if not pts:
        return dict(measured=False, reason="추적 지점 없음")
    gs = np.array([p[1] for p in pts])
    j = int(gs.argmin())
    return dict(measured=True, method="sparse" if sparse else "dense",
                tracking_ok=ok, tracking_broke_at=broke,
                min_track_overlap=round(min_conf, 4),
                min_gap_tracked=float(gs[j]), s_at_min=float(pts[j][0]),
                scan_points=len(pts), seconds=round(time.perf_counter() - t0, 1),
                note=("추적 성공" if ok else
                      "추적 실패 — 고전 준위 간격이 그 지점의 횡자기장보다 작다"))


def _levels_at(dnorm, n, s, k, sparse):
    """
    H(s) = s·diag(dnorm) - (1-s)·ΣX_i 의 낮은 쪽 고유값·고유벡터.

    ★ 성긴 solver 는 고유값이 뭉쳐 있을 때 수렴에 실패한다.
      실제로 바닥 축퇴 64겹 인스턴스에서 k=72 를 요청해 ARPACK 이 죽었다.
      그래서 여유 벡터(ncv)와 반복수를 키우고, 그래도 안 되면 조밀로 넘긴다.
    """
    N = 1 << n
    k = int(min(k, N - 2))
    if sparse:
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import eigsh, ArpackNoConvergence
        rows = np.repeat(np.arange(N), n)
        cols = (np.arange(N)[:, None] ^ (1 << np.arange(n))[None, :]).ravel()
        X = coo_matrix((np.ones(N * n), (rows, cols)), shape=(N, N)).tocsr()
        H = diags(s * dnorm) - (1 - s) * X
        ncv = int(min(max(4 * k + 10, 60), N - 1))
        try:
            w, V = eigsh(H, k=k, which="SA", ncv=ncv, maxiter=20000, tol=1e-9)
            o = np.argsort(w)
            return w[o], V[:, o]
        except ArpackNoConvergence as e:
            got = len(getattr(e, "eigenvalues", []) or [])
            if got >= k and getattr(e, "eigenvectors", None) is not None:
                w, V = e.eigenvalues, e.eigenvectors
                o = np.argsort(w)
                return w[o][:k], V[:, o][:, :k]
            if N > DENSE_FALLBACK_MAX:
                raise
            # 조밀로 대체 — 느리지만 확실하다
        except Exception:
            if N > DENSE_FALLBACK_MAX:
                raise
    X = np.zeros((N, N))
    idx = np.arange(N)
    for q in range(n):
        X[idx, idx ^ (1 << q)] += 1.0
    H = s * np.diag(dnorm) - (1 - s) * X
    w, V = np.linalg.eigh(H)
    return w[:k], V[:, :k]


# ============================================================================
# 적합
# ============================================================================
def failure_fit(points):
    xs, ys, sat = [], [], 0
    for steps, P in points:
        f = 1.0 - P
        if f < SAT_FLOOR:
            sat += 1
            continue
        xs.append(float(steps))
        ys.append(float(np.log(f)))
    if len(xs) < 4:
        return dict(usable=len(xs), saturated=sat, verdict="포화·부적합",
                    valid=False)
    xs, ys = np.array(xs), np.array(ys)
    b, a = np.polyfit(xs, ys, 1)
    yhat = b * xs + a
    sst = ((ys - ys.mean()) ** 2).sum()
    r2 = 1.0 - ((ys - yhat) ** 2).sum() / max(sst, 1e-300)
    # ② 유효 적합의 정의를 한 곳에 못 박는다
    valid = bool(b < 0 and r2 >= 0.9)
    return dict(slope=float(b), r2=float(r2), usable=len(xs), saturated=sat,
                verdict="적합" if valid else "적합 부적격", valid=valid)


# ============================================================================
# 인스턴스 실행
# ============================================================================
def run_instance(label, inst, args, hardness_gate=True, verbose=True):
    Q, const, npay, n, _ = C.build_qubo(inst)
    if npay == 0 or n > args.max_qubits:
        if verbose:
            print(f"  {label:<14} 건너뜀 (큐빗 {n} > 상한 {args.max_qubits})")
        return None

    t0 = time.perf_counter()
    diag = qubo_diag(Q, const, n)
    dn_full = (diag - diag.min()) / max(diag.max() - diag.min(), 1e-12)
    u_levels = np.unique(np.round(dn_full, 12))
    fs = settle_values(inst, n, npay)
    best = float(fs.max())
    n_opt = int((fs >= best - 1e-9).sum())

    # ★ 적응형 e — 최적 '다음으로 달성 가능한' 금액까지 몇 양자인가.
    #   실측: 어떤 인스턴스는 이 값이 4~5 라, 'q=1 이내'로 정의하면 목표집합이
    #   최적과 완전히 같아져 P0==P1 이 되고 채널이 닫힌다.
    #   (예선의 e=0.01 이 양자화로 비었던 것과 같은 실패가 단위만 바꿔 재발)
    feas_vals = np.unique(fs[fs >= 0])
    next_gap = (float(feas_vals[-1] - feas_vals[-2]) if len(feas_vals) > 1
                else float("inf"))

    g, _ = greedy(inst, "value")
    gv = C.raw_objectives(inst, g)["settle"]
    hardness = 1.0 - gv / max(best, 1e-9)
    if hardness_gate and hardness <= 1e-9:
        if verbose:
            print(f"  {label:<14} {n:>2}큐빗 — 제외 (난이도 0, 어림법이 이미 최적)")
        return dict(label=label, qubits=n, npay=npay, hardness=0.0,
                    excluded="난이도 0")

    # ── 걸음 스윕 ─────────────────────────────────────────────────────────
    ladder = step_ladder(args.steps_points)
    rows = []
    stop_reason = "사다리 소진"
    t_sweep = time.perf_counter()
    for m in ladder:
        probs = anneal(diag, n, m, dt=args.dt)
        prof = shortfall_profile(probs, fs, best, dn=dn_full, u_levels=u_levels)
        rows.append(dict(steps=m, P0=prof["cum"]["0"], P1=prof["cum"]["1"],
                         profile=prof))
        if args.mode == "time_budget":
            if prof["cum"]["0"] >= SUCCESS_TARGET:
                stop_reason = "성공확률 도달"
                break
            if time.perf_counter() - t_sweep > args.time_budget:
                stop_reason = "시간 예산 소진"
                break
        # fixed_steps 모드는 자르지 않는다. 크기 비교의 공정성이 먼저다.

    fit0 = failure_fit([(r["steps"], r["P0"]) for r in rows])
    fit1 = failure_fit([(r["steps"], r["P1"]) for r in rows])

    # ── 비단조성 (해석은 붙이지 않고 사실만 기록) ─────────────────────────
    p0s = [r["P0"] for r in rows]
    nonmono = bool(any(p0s[k + 1] < p0s[k] - 1e-6 for k in range(len(p0s) - 1)))
    p0_drop = float(max(p0s) - p0s[-1])

    # ── ③ 직접 간격 ───────────────────────────────────────────────────────
    spec = classical_spectrum(diag)          # 항상 잰다 (대각화 불필요)
    if args.gap:
        try:
            cross = manifold_crossing(diag, n, n_points=args.gap_coarse)
        except Exception as e:                     # 간격 측정 실패가 실행을 죽이면 안 된다
            cross = dict(measured=False,
                         reason=f"측정 실패: {type(e).__name__}: {e}")
            print(f"      [경고] 간격 측정 실패 — {type(e).__name__} (계속 진행)")
    else:
        cross = dict(measured=False, reason="--no-gap")

    dt_total = time.perf_counter() - t0
    out = dict(label=label, qubits=n, npay=npay, hardness=round(hardness, 3),
               best_settle=best, n_opt_states=n_opt,
               mode=args.mode, ladder=ladder[:len(rows)],
               stop_reason=stop_reason,
               P0_first=p0s[0], P0_last=p0s[-1],
               P0_delta=round(p0s[-1] - p0s[0], 5),
               P1_first=rows[0]["P1"], P1_last=rows[-1]["P1"],
               P1_delta=round(rows[-1]["P1"] - rows[0]["P1"], 5),
               P0_nonmonotonic=nonmono, P0_max_drop=round(p0_drop, 5),
               channel_open=bool(abs(rows[-1]["P1"] - rows[-1]["P0"]) > 1e-12),
               next_achievable_gap=next_gap,
               n_feasible_levels=int(len(feas_vals)),
               curve=rows, fit_P0=fit0, fit_P1=fit1,
               classical_spectrum=spec, manifold_crossing=cross,
               seconds=round(dt_total, 1))

    if verbose:
        gt = (f"고전간격 {spec['classical_gap']:.2e} "
              f"(해밍 {spec['hamming_to_excited']}) 준위 {spec['n_distinct_levels']}개")
        ft = (f"기울기 {fit0['slope']:+.2e} R²{fit0['r2']:.3f}"
              f"{'' if fit0['valid'] else ' (부적격)'}"
              if fit0.get("slope") is not None else fit0["verdict"])
        print(f"  {label:<14} {n:>2}큐빗 결제{npay:>3} 난이도{hardness*100:>3.0f}% "
              f"최적{n_opt:>4}개")
        print(f"      P0 {p0s[0]:.4f}->{p0s[-1]:.4f} ({p0s[-1]-p0s[0]:+.4f})"
              f"{'  [비단조]' if nonmono else ''}"
              f" | P1 {rows[0]['P1']:.4f}->{rows[-1]['P1']:.4f} "
              f"({rows[-1]['P1']-rows[0]['P1']:+.4f})")
        ch = ("열림" if abs(rows[-1]["P1"] - rows[-1]["P0"]) > 1e-12
              else f"닫힘(다음 달성값이 {next_gap:.0f}양자 아래)")
        print(f"      {ft} | {gt} | e채널 {ch} | {dt_total:.0f}초")
    return out


# ============================================================================
# ② 쌍 만들기 — 조각 고정 후 알파만 변경
# ============================================================================
def pick_slice_df(df, n_pay_target, alpha, max_levels, trials, min_banks=5,
                  hardness_target=None, max_qubits=None):
    """
    조각을 고른다.

    hardness_target=None : 가장 어려운 조각 (기존 동작)
    hardness_target=0.3  : 난이도가 0.3 에 가장 가까운 조각

    ★ 왜 이 선택지가 필요한가
      Q1 은 '크기만 바꾸고 나머지는 같은 규칙'이어야 한다. 그런데 '가장 어려운
      조각'을 고르면 크기마다 난이도가 제멋대로 달라진다(실측: 결제 6건에서
      trials 12 -> 난이도 20%, trials 30 -> 난이도 44%). 그러면 기울기 차이가
      크기 때문인지 난이도 때문인지 갈리지 않는다.
      난이도를 맞춰 고르면 그 교락을 줄일 수 있다.
    """
    import qs_data as D
    day = sorted(df["date"].unique())[0]
    dfd = df[df["date"] == day]
    base_order = list(D.sinkrank(dfd).keys())

    best = (-1e18, None, None, 0.0)
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        order = base_order.copy()
        topk = min(max(min_banks * 3, 20), len(order))
        head = order[:topk]
        rng.shuffle(head)
        order = head + order[topk:]

        chosen, cand = [], None
        for b in order:
            chosen.append(b)
            cand = dfd[dfd["Sender"].isin(chosen) & dfd["Receiver"].isin(chosen)]
            pairs_now = set(zip(cand["Sender"], cand["Receiver"]))
            if (len(chosen) >= min_banks and len(cand) >= n_pay_target * 3
                    and len(pairs_now) >= min(8, n_pay_target * 2)):
                break
        if cand is None or len(cand) < n_pay_target:
            continue

        cand = cand.copy()
        cand["conflict_score"] = (
            cand.groupby("Sender")["Sender"].transform("count")
            + cand.groupby("Receiver")["Receiver"].transform("count"))
        cand = cand.sort_values(["conflict_score", "Amount_KRW"],
                                ascending=[False, False])
        top = min(len(cand), max(n_pay_target * 4, 30))
        sample = cand.iloc[:top].sample(n=n_pay_target, random_state=seed,
                                        replace=False)
        inst = D.df_to_instance(sample, alpha=alpha, max_levels=max_levels,
                                name=f"hard_{seed}")
        # ★ 큐빗 상한을 조각 선택 단계에서 건다.
        #   안 그러면 고른 뒤에 '건너뜀'이 되어 사다리에 구멍이 난다(실측).
        #   절반 알파는 슬랙이 줄어드니 기본 알파 기준으로만 검사한다.
        if max_qubits is not None:
            _, _, _, n_q, _ = C.build_qubo(inst)
            if n_q > max_qubits:
                continue
        g, _ = greedy(inst, "value")
        ref = C.exact_reference(inst)
        if ref["best_settle"] is None:
            continue
        hardness = 1.0 - C.raw_objectives(inst, g)["settle"] / max(ref["best_settle"], 1e-9)
        score = (hardness if hardness_target is None
                 else -abs(hardness - hardness_target))
        if score > best[0]:
            best = (score, sample, inst, hardness)
    if best[1] is None:
        raise RuntimeError("조각 생성 실패")
    return best[1], best[2], best[3]


def csv_ladder(args):
    import qs_data as D
    df = D.load_csv(args.csv)
    results, pairs = [], []
    print("=" * 78)
    print(f"탐침 2 {__version__} — 모드 {args.mode}")
    print(f"기능: {FEATURES}")
    print(f"걸음 사다리: {step_ladder(args.steps_points)}")
    if args.mode == "fixed_steps":
        print("  (모든 크기에 같은 사다리를 적용한다 — Q1 판정 전용, 중간에 자르지 않음)")
    else:
        print(f"  (성공확률 {SUCCESS_TARGET} 도달 또는 예산 {args.time_budget}초에서 정지"
              " — 실행 가능성 평가 전용, Q1 판정에는 쓰지 않음)")
    print(f"직접 간격 측정: {'켬' if args.gap else '끔'} "
          f"(조밀 <= {GAP_DENSE_MAX}큐빗 / 성긴 <= {GAP_SPARSE_MAX}큐빗)")
    print("=" * 78)

    for npt in args.ladder:
        try:
            sample_df, inst_base, hard = pick_slice_df(
                df, npt, args.alpha, args.levels, args.trials,
                hardness_target=args.hardness_target,
                max_qubits=args.max_qubits)
        except RuntimeError as e:
            print(f"\n[결제 {npt}건] 조각 생성 실패 — {e}")
            continue
        print(f"\n[결제 {npt}건] 조각 확정 (난이도 {hard*100:.0f}%) "
              "— 이 묶음을 고정하고 알파만 바꾼다")

        pair = {}
        for tag, al in (("base", args.alpha), ("half", args.alpha / 2)):
            inst = (inst_base if tag == "base" else
                    D.df_to_instance(sample_df, alpha=al, max_levels=args.levels,
                                     name=f"p{npt}-{tag}"))
            # ② half 에도 난이도를 기록한다. 게이트는 걸지 않되 Q2 집계에서 뺀다
            try:
                r = run_instance(f"p{npt}-{tag}", inst, args,
                                 hardness_gate=(tag == "base"))
            except Exception as e:
                print(f"  p{npt}-{tag}: 실행 실패 — {type(e).__name__}: {e}")
                print("    (이 인스턴스만 건너뛰고 계속한다)")
                r = None
            if r and not r.get("excluded"):
                r.update(alpha=al, n_pay_target=npt, slice_hardness=hard, tag=tag)
                results.append(r)
                pair[tag] = r
        if "base" in pair and "half" in pair:
            pair["same_qubits"] = (pair["base"]["qubits"] == pair["half"]["qubits"])
            pairs.append(pair)
    return results, pairs


# ============================================================================
# Q1 / Q2 판정
# ============================================================================
def q1_direct(results, mode):
    """
    Q1-직접 — 적합에 의존하지 않는 크기 판정.

    ★ 왜 필요한가
      Q1-적합(q1_trend)은 ln(1-P0) 가 걸음 수에 선형이라는 단일 간격 모형을
      전제한다. 그런데 실측에서 R² 가 일관되게 0.9 미만이었다(0.67~0.85).
      기획서 4-5 의 사전 규율에 따르면 이는 '좁은 틈이 여럿'이라는 판정이며,
      그렇다면 기울기 자체가 정의되지 않으므로 크기 의존을 기울기로 볼 수 없다.
      그래서 고정 걸음에서의 P0 를 크기에 대해 직접 회귀한다. 적합 가정이 없다.

    난이도 0(어림법이 이미 최적) 인스턴스와 half 쪽은 제외한다.
    """
    if mode != "fixed_steps":
        return None, "Q1 은 fixed_steps 모드에서만 판정한다 (시간 예산 교락)"
    use = [r for r in results
           if r.get("tag") == "base" and r["hardness"] > 1e-9
           and not r.get("excluded")]
    if len(use) < 3:
        return None, (f"쓸 수 있는 base 인스턴스 {len(use)}개 (3개 필요). "
                      "난이도 0 과 half 는 제외됨")
    ns = np.array([r["qubits"] for r in use], float)
    out = {"n_points": len(use), "n_range": [int(ns.min()), int(ns.max())],
           "instances": [{"label": r["label"], "qubits": r["qubits"],
                          "npay": r["npay"], "hardness": r["hardness"],
                          "P0_last": r["P0_last"], "P1_last": r["P1_last"],
                          "n_opt": r["n_opt_states"]} for r in use],
           "hardness_spread": [round(min(r["hardness"] for r in use), 3),
                               round(max(r["hardness"] for r in use), 3)]}
    for key in ("P0_last", "P1_last"):
        y = np.array([r[key] for r in use], float)
        if (y > 0).all():
            b, a = np.polyfit(ns, np.log(y), 1)
            yh = b * ns + a
            r2 = float(1 - ((np.log(y) - yh) ** 2).sum()
                       / max(((np.log(y) - np.log(y).mean()) ** 2).sum(), 1e-300))
            out[key] = dict(log_slope_per_qubit=float(b), r2=r2,
                            halving_qubits=(float(-np.log(2) / b) if b < 0 else None))
        else:
            out[key] = dict(reason="0 이 있어 로그 회귀 불가")
    return out, None


def q1_trend(results, mode):
    if mode != "fixed_steps":
        return None, "Q1 은 fixed_steps 모드에서만 판정한다 (시간 예산 교락)"
    pts = [(r["qubits"], abs(r["fit_P0"]["slope"]))
           for r in results
           if r["fit_P0"].get("valid") and r.get("tag") == "base"
           and r["hardness"] > 1e-9]
    if len(pts) < 4:
        return None, f"유효 적합 {len(pts)}개 (4개 필요) — 크기 판정 불가"
    ns = np.array([p[0] for p in pts], float)
    ls = np.log(np.array([p[1] for p in pts], float))

    def lin(x, y):
        b, a = np.polyfit(x, y, 1)
        yh = b * x + a
        return (float(1 - ((y - yh) ** 2).sum()
                      / max(((y - y.mean()) ** 2).sum(), 1e-300)), float(b))

    r2e, be = lin(ns, ls)
    r2p, bp = lin(np.log(ns), ls)
    return dict(n_points=len(pts), n_range=[int(ns.min()), int(ns.max())],
                exp_model_r2=r2e, exp_slope_per_qubit=be,
                pow_model_r2=r2p, pow_exponent=bp), None


def q2_report(pairs):
    """② 네 조건을 모두 만족한 쌍만 집계한다."""
    rows, wins, valid = [], 0, 0
    for p in pairs:
        b, h = p["base"], p["half"]
        reasons = []
        if not b["fit_P0"].get("valid"):
            reasons.append("기본 적합 부적격")
        if not h["fit_P0"].get("valid"):
            reasons.append("절반 적합 부적격")
        if b["hardness"] <= 1e-9:
            reasons.append("기본 난이도 0")
        if h["hardness"] <= 1e-9:
            reasons.append("절반 난이도 0")
        if reasons:
            rows.append(dict(npt=b["n_pay_target"], counted=False,
                             reason=" / ".join(reasons)))
            continue
        ratio = abs(h["fit_P0"]["slope"]) / max(abs(b["fit_P0"]["slope"]), 1e-300)
        valid += 1
        wins += ratio > 1.0
        rows.append(dict(npt=b["n_pay_target"], counted=True, ratio=float(ratio),
                         qubits_base=b["qubits"], qubits_half=h["qubits"],
                         same_qubits=p["same_qubits"]))
    verdict = "표본 없음"
    if valid:
        verdict = ("H1 유동성 성분 지지" if wins >= max(valid - 1, 1) and wins > valid / 2
                   else ("불지지 방향" if wins < valid / 2 else "미결"))
    return dict(rows=rows, wins=wins, valid=valid, verdict=verdict)


# ============================================================================
# 출력 — 관측 / 해석 / 미증명 세 층
# ============================================================================
def summarize(results, pairs, args):
    print("\n" + "=" * 78)
    print("【관측】 — 측정된 사실만")
    print("=" * 78)
    print(f"{'인스턴스':<13}{'결제':>5}{'큐빗':>5}{'난이도':>7}{'축퇴':>5}{'준위':>6}"
          f"{'해밍':>5}{'채널':>5}{'P0증분':>9}{'P1증분':>9}{'고전간격':>11}")
    for r in results:
        sp = r["classical_spectrum"]
        cr = r["manifold_crossing"]
        sb = (f"{cr['s_order_break']:.5f}"
              if cr.get("measured") and cr.get("s_order_break") else "-")
        print(f"{r['label']:<13}{r['npay']:>5}{r['qubits']:>5}"
              f"{r['hardness']*100:>6.0f}%{sp['ground_degeneracy']:>5}"
              f"{sp['n_distinct_levels']:>6}{str(sp['hamming_to_excited']):>5}"
              f"{'열림' if r.get('channel_open') else '닫힘':>5}"
              f"{r['P0_delta']:>+9.4f}{r['P1_delta']:>+9.4f}"
              f"{sp['classical_gap']:>11.2e}")
    # 질량이 어느 준위까지에 실렸는가 (검토 반영)
    print(f"\n{'인스턴스':<13}{'ΔE평균':>11}{'바닥질량':>10}"
          f"{'1준위':>8}{'2준위':>8}{'3준위':>8}{'5준위':>8}{'10준위':>8}")
    for r in results:
        pr = r["curve"][-1]["profile"]
        lr = pr.get("level_rank_cum", {})
        print(f"{r['label']:<13}{pr.get('dE_mean', 0):>11.2e}"
              f"{pr.get('dE_at_ground', 0):>10.4f}"
              + "".join(f"{lr.get(str(k), float('nan')):>8.4f}"
                        for k in (1, 2, 3, 5, 10)))

    n_p1_faster = sum(1 for r in results if r["P1_delta"] > r["P0_delta"] * 1.5)
    n_nonmono = sum(1 for r in results if r["P0_nonmonotonic"])
    n_trackfail = sum(1 for r in results
                      if r["manifold_crossing"].get("measured")
                      and r["manifold_crossing"].get("s_order_break"))
    n_track = sum(1 for r in results if r["manifold_crossing"].get("measured"))
    n_trivial_half = sum(1 for r in results
                         if r.get("tag") == "half" and r["hardness"] <= 1e-9)
    n_half = sum(1 for r in results if r.get("tag") == "half")
    print(f"\n  P1 증분이 P0 의 1.5배 이상: {n_p1_faster}/{len(results)}")
    print(f"  P0 비단조: {n_nonmono}/{len(results)}")
    print(f"  s<1 에서 준위 교차가 관측된 인스턴스: {n_trackfail}/{n_track}")
    n_closed = sum(1 for r in results if not r.get("channel_open"))
    print(f"  e 채널이 닫힌 인스턴스: {n_closed}/{len(results)}"
          " (최적 다음 달성값이 1양자보다 멀어 P0==P1)")
    print(f"  알파 절반에서 난이도가 0이 된 인스턴스: {n_trivial_half}/{n_half}")
    print("    (유동성을 줄이면 가능해가 줄어 어림법이 최적에 닿는다 —"
          " 3-6 유동성 스윕의 '난이도 최대가 중간에 있을 수 있다'와 관련)")

    print("\n" + "=" * 78)
    print("【판정】 — 사전 확정한 기준에 따른 결과")
    print("=" * 78)
    trend, why = q1_trend(results, args.mode)
    if trend:
        d = abs(trend["exp_model_r2"] - trend["pow_model_r2"])
        print(f"[Q1] 크기 의존 ({trend['n_points']}개, "
              f"{trend['n_range'][0]}~{trend['n_range'][1]}큐빗, fixed_steps)")
        print(f"  지수 모형 R² {trend['exp_model_r2']:.3f} / "
              f"다항 모형 R² {trend['pow_model_r2']:.3f}")
        print(f"  판정: {'유보 (R² 차 %.3f < 0.05)' % d if d < 0.05 else ('지수 감소 쪽' if trend['exp_model_r2'] > trend['pow_model_r2'] else '다항 감소 쪽')}")
    else:
        print(f"[Q1-적합] {why}")

    # ★ 기획서 4-5 의 사전 규율: R² 0.9 미만 = '좁은 틈이 여럿' (판정 불가 아님)
    fits = [(r["label"], r["fit_P0"]) for r in results
            if r["fit_P0"].get("r2") is not None]
    if fits:
        below = [(l, f) for l, f in fits if f["r2"] < 0.9]
        print(f"\n[단일 간격 모형] 적합 {len(fits)}개 중 R² 0.9 미만 {len(below)}개")
        for l, f in fits:
            print(f"  {l:<12} R² {f['r2']:.3f}  기울기 {f['slope']:+.2e}"
                  f"  {'단일 간격으로 설명 안 됨' if f['r2'] < 0.9 else '단일 간격과 부합'}")
        if len(below) == len(fits):
            print("  → 기획서 4-5 규율에 따라 '좁은 틈이 여럿'으로 보고한다.")
            print("     (판정 실패가 아니라 사전 확정한 두 결과 중 하나다)")

    d1, why1 = q1_direct(results, args.mode)
    if d1:
        print(f"\n[Q1-직접] 고정 걸음에서의 P0/P1 대 큐빗 수 "
              f"({d1['n_points']}개, {d1['n_range'][0]}~{d1['n_range'][1]}큐빗)")
        print(f"  난이도 범위 {d1['hardness_spread']} "
              "— 여기가 넓으면 크기 효과와 난이도 효과가 섞인다")
        for it in d1["instances"]:
            print(f"    {it['label']:<12} 결제{it['npay']:>3} {it['qubits']:>3}큐빗 "
                  f"난이도{it['hardness']*100:>5.1f}% 최적{it['n_opt']:>5}개 "
                  f"P0 {it['P0_last']:.4f} P1 {it['P1_last']:.4f}")
        for key, nm in (("P0_last", "P0"), ("P1_last", "P1")):
            v = d1[key]
            if "log_slope_per_qubit" in v:
                hv = v["halving_qubits"]
                print(f"  ln({nm}) 회귀: 큐빗당 {v['log_slope_per_qubit']:+.3f} "
                      f"(R² {v['r2']:.3f})"
                      + (f" — 큐빗 {hv:.1f}개마다 절반" if hv else ""))
    else:
        print(f"\n[Q1-직접] {why1}")

    q2 = q2_report(pairs)
    print(f"\n[Q2] 유동성 절반 (조각 고정, 알파만 변경) — 유효 쌍 {q2['valid']}개")
    for row in q2["rows"]:
        if row["counted"]:
            mark = "같음" if row["same_qubits"] else "다름(병기)"
            print(f"  p{row['npt']}: 기본 {row['qubits_base']}큐빗 vs "
                  f"절반 {row['qubits_half']}큐빗 [{mark}] | 비 {row['ratio']:.2f}")
        else:
            print(f"  p{row['npt']}: 집계 제외 — {row['reason']}")
    if q2["valid"]:
        print(f"  비 > 1: {q2['wins']}/{q2['valid']} → {q2['verdict']}"
              "  (백로그 성분 미재현 · 큐빗 수 차이 병기)")

    print("\n" + "=" * 78)
    print("【해석 후보】 — 위 관측과 양립하는 설명. 확정 아님")
    print("=" * 78)
    print("  · P1 이 P0 보다 빠르게 오르면, 확률이 최적 근처 띠로는 모이되")
    print("    그 안에서 최적을 골라내지 못하는 것과 양립한다.")
    print("  · 최종 QUBO 의 바닥 다발과 첫 준위 간격이 작고, s 를 1 에서 조금만")
    print("    내려도 준위 교차가 일어난다면, 바닥 다발이 '가장 낮은 d개'로")
    print("    유지되는 구간이 좁다는 뜻이며, 관측된 정체와 양립한다.")
    print("    ※ 이 값은 H(s) 전 구간의 최소 spectral gap 이 아니다.")
    print("  · P0 의 비단조성은 모형·구현을 점검할 신호이지,")
    print("    그 자체로 단열 정리에 반하는 것은 아니다.")
    print("    (단열 정리는 이상적 연속 진화의 충분조건이며,")
    print("     유한 시간·유한 분해능에서 P0(T) 의 단조성을 보장하지 않는다)")

    print("\n" + "=" * 78)
    print("【미증명】 — 이 실행으로 말할 수 없는 것")
    print("=" * 78)
    print("  · '간격이 원인이다' — 상관은 보이나 인과는 아직 아니다.")
    print("  · '양자 우위가 없다' — 고전 기준선과의 엄밀 비교가 여기 없다.")
    print("  · '모든 인스턴스에서 같은 기제다' — 표본이 부족하다.")
    print("  · 크기 효과와 난이도 효과가 갈리지 않는다. 조각 선택이 '가장 어려운 것'")
    print("    이면 크기마다 난이도가 달라지므로, 기울기 차이의 원인을 크기 하나로")
    print("    돌릴 수 없다. 위 표의 난이도 열을 함께 볼 것.")
    print("    (--hardness-target 으로 난이도를 맞춰 고르면 이 교락이 줄어든다)")
    print("  · 고전 간격 값을 'annealing 최소 spectral gap' 이라고 부르지 않는다.")
    print("    최종 문제 해밀토니안의 바닥 다발-첫 준위 간격이며 다른 양이다.")
    print("  · T ~ 1/간격^2 을 필요 시간으로 쓰지 않는다. 규모 기준일 뿐이며,")
    print("    최소 간격이 끝점에 있으면 단일 간격 공식이 성립하지 않는다.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--mode", choices=["fixed_steps", "time_budget"],
                    default="fixed_steps")
    ap.add_argument("--ladder", type=int, nargs="+", default=[6, 8, 10])
    ap.add_argument("--max-qubits", type=int, default=14)
    ap.add_argument("--steps-points", type=int, default=STEP_POINTS)
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--time-budget", type=float, default=300.0)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--hardness-target", type=float, default=None,
                    help="이 난이도에 가장 가까운 조각을 고른다. "
                         "생략하면 가장 어려운 조각 (크기 간 난이도 교락 주의)")
    ap.add_argument("--gap", dest="gap", action="store_true", default=True)
    ap.add_argument("--no-gap", dest="gap", action="store_false")
    ap.add_argument("--gap-coarse", type=int, default=16)
    ap.add_argument("--out", default="probe2_v3.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    results, pairs = csv_ladder(args)
    summarize(results, pairs, args)

    trend, _ = q1_trend(results, args.mode)
    direct, _ = q1_direct(results, args.mode)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(version=__version__, mode=args.mode,
                       ladder=step_ladder(args.steps_points),
                       hardness_target=args.hardness_target,
                       dt=args.dt, success_target=SUCCESS_TARGET,
                       sat_floor=SAT_FLOOR, shortfall_q=list(SHORTFALL_Q),
                       e_definition="q양자 이내 (q=0 이 P0, q=1 이 P1)",
                       results=results, pairs=pairs,
                       q1=trend, q1_direct=direct, q2=q2_report(pairs)),
                  f, ensure_ascii=False, indent=1)
    print(f"\n저장: {args.out}  (총 {time.perf_counter()-t0:.0f}초)")


if __name__ == "__main__":
    main()