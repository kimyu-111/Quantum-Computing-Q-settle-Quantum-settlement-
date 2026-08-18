"""
qs_pasqal — 아날로그(Pasqal) 경로
================================================================
[이 파일이 다루는 문제들 — 실측으로 확인된 벽 4개와 대응]

벽 1. 원자는 밀어내기만 한다 → 음수 결합(약 40~50%)을 표현 못 함.
  대응   이름표 뒤집기(qs_core.flip_qubo)로 음수를 최대한 없앤 뒤,
        "뒤집기 후에도 남는 음수 무게"를 크기별로 기록한다.
        (작은 문제는 0%까지 갔고, 큰 문제는 4~5%p만 줄었다 — 그 자체가 결과)

벽 2. 평면 배치의 자유도 부족 → 원자 4개부터 정확한 배치는 수학적 불가.
  대응   고칠 수 없는 벽. 배치 오차(NRMSE)를 크기별로 재서 지도에 적는다.

벽 3. 원자별 개별 세기 조절 불가.
벽 4. 반경 38마이크로미터 초과 → 실행 중 크래시.
  대응   결합 세기의 폭(최대/최소)에서 필요한 거리 배율을 계산해
        (거리 배율 = 세기 배율의 6제곱근) 반경에 들어가는지 판정한다.

[중요한 구분 — 팀원 코드와의 차이]
  팀원의 brain_pasqal_qaa.py 는 위 4개 벽을 전부 건너뛴 "이상적" 계산이다.
  틀린 게 아니라 역할이 다르다. 그래서 여기서는 둘을 나란히 둔다:
    ideal_qaa()      = 이상적 상한선. 물리 제약이 없다면 아날로그가 낼 최고 성적
    hardware_diag()  = 실기 경로 진단. 실제로 올리면 어디서 막히는지
  둘의 격차 = "하드웨어가 따라와야 할 거리" — 그 자체가 기획서 그림이 된다.
================================================================
"""
import math
import time

import numpy as np

import qs_core as C
from qs_ionq import (apply_phase, apply_rx_all, plus_state, qubo_diag,
                     sample, score_counts)

# Pasqal AnalogDevice 실측 사양 (스파이크에서 확인한 값. pulser 있으면 갱신)
SPEC = dict(max_atoms=80, min_dist_um=5.0, max_radius_um=38.0)
try:                                            # 실기 사양이 있으면 그걸로
    from pulser.devices import AnalogDevice as _AD
    SPEC = dict(max_atoms=_AD.max_atom_num,
                min_dist_um=float(_AD.min_atom_distance),
                max_radius_um=float(_AD.max_radial_distance))
except Exception:
    pass


# =============================================================
# PART 1. 이상적 상한선 — 천천히 기울이기(단열)를 잘게 쪼개 계산
# =============================================================
ANNEAL_STEPS = 1200      # 모든 크기에서 같은 걸음 수 (공정 비교의 전제)
_QAA_CACHE = {}


def ideal_qaa(inst, seed=0, steps=None, dt=1.5, shots=512,
              weights=(1.0, 0.0, 0.0), ref=None, time_budget_s=60.0):
    """물리 제약이 전혀 없다고 가정한 아날로그 방식의 최고 성적(상한선).

    원리: 처음엔 골고루 섞기(믹서)만 켜고, 점수표(문제)를 천천히 키워가면
    좋은 답에 확률이 모인다. 이를 잘게 쪼개 계산한다.

    ★ 고친 것 두 가지 (2026-07-26)
      1) 믹서 부호가 뒤집혀 있었다. 섞기 항의 바닥상태는 |+> 인데
         부호가 반대면 |+> 가 <꼭대기>가 되어, 천천히 기울일수록
         <최악의 답>으로 정확히 수렴한다. 실제로 7큐빗에서 에너지점수
         -0.96(거의 완벽한 반대 정답)이 나왔다. 상한선이 아니라 하한선을
         재고 있었던 셈.
      2) 어닐링에는 무작위가 없다. 그런데 시드마다 진화를 처음부터
         다시 돌고 있었다. 이제 인스턴스당 한 번만 계산하고 측정만
         다시 한다(시드 8개면 8배 절약).

    steps 를 안 주면 시간 예산 안에서 자동으로 정한다.
    걸음이 많을수록 상한선이 올라가므로, 실제 쓴 걸음 수를 함께 보고한다.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    Q, const, npay, n, _ = C.build_qubo(inst, weights)

    key = (id(inst), n, float(dt), steps, weights)
    hit = _QAA_CACHE.get(key)
    if hit is not None:
        psi, diag, steps_used, t_setup, t_run = hit
    else:
        diag = qubo_diag(Q, const, n)
        lo = diag.min()
        span = max(diag.max() - lo, 1e-12)
        dnorm = (diag - lo) / span
        t_setup = time.perf_counter() - t0

        # ★ 걸음 수는 크기와 무관하게 <고정>해야 한다 (2026-07-26 실측)
        #   크기마다 시간 예산에 맞춰 걸음을 줄이면, 곡선이 내려가는 것이
        #   "문제가 어려워서"가 아니라 "걸음이 줄어서"가 된다.
        #   검증: 같은 15큐빗 문제를 1200/984/148/60 걸음으로 돌리면
        #        0.918/0.911/0.749/0.597 이 나와, 사다리의 15/18/20/22큐빗
        #        결과(0.921/0.908/0.692/0.567)와 거의 그대로 겹친다.
        #        즉 하락은 전부 걸음 수 탓이었다.
        if steps is None:
            steps_used = ANNEAL_STEPS          # 고정값
            t1 = time.perf_counter()           # 시간만 미리 알려준다
            probe = plus_state(n)
            for k in range(3):
                apply_phase(probe, dnorm, dt * 0.5)
                apply_rx_all(probe, n, -dt * 0.5)
            per = max((time.perf_counter() - t1) / 3, 1e-6)
            est = per * steps_used
            if est > time_budget_s:
                print(f"      [주의] {n}큐빗 어닐링 예상 {est/60:.1f}분 "
                      f"(걸음 {steps_used} 고정). 예산 {time_budget_s/60:.1f}분 초과.")
        else:
            steps_used = steps

        t1 = time.perf_counter()
        psi = plus_state(n)
        for k in range(steps_used):
            s = (k + 0.5) / steps_used
            apply_phase(psi, dnorm, dt * s)          # 문제를 점점 세게
            apply_rx_all(psi, n, -dt * (1 - s))      # 섞기를 점점 약하게 (부호 주의)
        t_run = time.perf_counter() - t1
        _QAA_CACHE[key] = (psi, diag, steps_used, t_setup, t_run)

    counts = sample(psi, shots, rng)
    sc = score_counts(inst, counts, npay, n, ref=ref, weights=weights,
                      Q=Q, const=const)
    sc.update(variant="이상적QAA(상한선)", seed=seed, qubits=n, npay=npay,
              nfev=0, anneal_steps=steps_used, anneal_dt=dt,
              t_setup=round(t_setup, 4), t_opt=0.0, t_run=round(t_run, 4))
    return sc


# =============================================================
# PART 2. 실기 경로 진단 — 어디서 막히는지 숫자로
# =============================================================
def hardware_diag(inst, weights=(1.0, 0.0, 0.0), do_embed=False,
                  embed_tries=6, seed=0):
    """이 문제를 실제 원자 배치에 올린다면 무슨 일이 생기는지 진단.
       (실제로 올리지는 않는다 — 스파이크에서 이미 크래시를 확인했고,
        여기서는 그 원인을 크기별 숫자로 만든다)"""
    Q, const, npay, n, _ = C.build_qubo(inst, weights)
    U = C.sym_to_upper(Q)
    edges = C.offdiag(U)

    neg_before = C.neg_weight_ratio(Q)
    Q2, c2, finfo = C.flip_qubo(Q, const)               # 벽1 대응: 뒤집기
    neg_after = C.neg_weight_ratio(Q2)

    U2 = C.sym_to_upper(Q2)
    pos = [abs(w) for _, _, w in C.offdiag(U2) if w > 0]
    dyn = (max(pos) / min(pos)) if pos else 1.0
    dist_ratio = dyn ** (1 / 6)                          # 벽4: 거리 배율
    max_span = SPEC["max_radius_um"] * 2 / SPEC["min_dist_um"]
    radius_ok = dist_ratio <= max_span
    atoms_ok = n <= SPEC["max_atoms"]

    out = dict(qubits=n, npay=npay, n_edges=len(edges),
               neg_before=round(neg_before, 3), neg_after=round(neg_after, 3),
               all_neg_removed=bool(finfo["all_removed"]),
               dyn_range=round(dyn, 1), dist_ratio=round(dist_ratio, 2),
               radius_ok=bool(radius_ok), atoms_ok=bool(atoms_ok),
               spec=SPEC)

    if do_embed and n <= 10:                             # 벽2: 배치 오차 실측
        out["embed_nrmse"] = _embed_nrmse(Q2, n, tries=embed_tries, seed=seed)
    return out


def _embed_nrmse(Q, n, tries=6, seed=0, C6=5420158.53, rmin=5.0, rmax=38.0):
    """원자 좌표를 최대한 맞춰봤을 때의 오차(작을수록 좋음).
       벽2(자유도 부족) 때문에 0이 될 수 없다 — 얼마나 못 맞추는지를 잰다."""
    from scipy.optimize import minimize
    U = C.sym_to_upper(Q)
    target = np.zeros((n, n))
    for i, j, w in C.offdiag(U):
        target[i, j] = target[j, i] = max(w, 0.0)
    scale = target.max()
    if scale <= 0:
        return 0.0
    target = target / scale * 20.0

    def loss(flat):
        pos = flat.reshape(n, 2)
        d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(n)
        inter = C6 / d ** 6
        np.fill_diagonal(inter, 0)
        err = np.sum((inter - target) ** 2)
        close = np.sum(np.clip(rmin - (d + np.eye(n) * 999), 0, None) ** 2)
        far = np.sum(np.clip(np.linalg.norm(pos, axis=1) - rmax, 0, None) ** 2)
        return err + 1e6 * (close + far)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        x0 = rng.uniform(-rmax / 2, rmax / 2, size=2 * n)
        r = minimize(loss, x0, method="Nelder-Mead",
                     options={"maxiter": 6000, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    pos = best.x.reshape(n, 2)
    d = np.sqrt(((pos[:, None] - pos[None, :]) ** 2).sum(-1)) + np.eye(n)
    ach = C6 / d ** 6
    np.fill_diagonal(ach, 0)
    iu = np.triu_indices(n, 1)
    return float(np.sqrt(np.mean((ach[iu] - target[iu]) ** 2)) / 20.0)


def diag_report_row(d):
    """진단 결과 한 줄 요약 (표 출력용)."""
    return (f"  {d['qubits']:>4}큐빗  음수 {d['neg_before']*100:3.0f}%→"
            f"{d['neg_after']*100:3.0f}%{'(전부제거)' if d['all_neg_removed'] else '        '}"
            f"  세기폭 {d['dyn_range']:>7.1f}x  거리 {d['dist_ratio']:.2f}x"
            f"  반경 {'OK' if d['radius_ok'] else '★초과'}"
            f"  원자수 {'OK' if d['atoms_ok'] else '★초과'}")