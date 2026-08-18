"""
qs_layout.py — 원자를 '정해진 격자 구멍'에 붙인다

★ 왜 필요한가 (2026-08-14 에뮬레이터 리허설에서 발견)
  실기 제출이 이 오류로 거부됐다:
      ValueError: 'FRESNEL_CAN1' requires the sequence's register to be
                  defined from a `RegisterLayout`.

  즉 Fresnel 은 원자를 임의의 좌표에 놓을 수 없다.
  미리 보정된 격자(RegisterLayout)의 구멍 중 일부를 고르는 것만 가능하다.
  실측: AnalogDevice 의 보정 레이아웃은 삼각격자 61구멍, 간격 5.0um.
        device.requires_layout = True

  이것은 기획서가 정리한 제약 1~4 에 없던 항목이다.
  제약 1(음수 결합 불가)·제약 2(평면 배치)에 이어,
  '평면 위 아무 데나'도 아니고 '격자 위에만' 이라는 한 단계 더 좁은 제약이다.

★ 그래서 무엇이 달라지나
  결합 세기는 U_ij = C6 / r_ij^6 인데, r 이 격자 거리로 양자화되므로
  실현 가능한 결합도 이산 집합이 된다. 목표 결합을 정확히 맞출 수 없고
  '가장 가까운 격자 배치'로 근사할 수밖에 없다. 그 오차를 여기서 잰다.

담고 있는 것
  snap_to_layout()   : 자유 좌표 -> 격자 트랩 번호 (충돌 회피 포함)
  coupling_distortion(): 격자에 붙인 뒤 결합이 얼마나 틀어졌는가
  build_register()   : 장비 레이아웃에서 레지스터 생성 (제출 가능한 형태)
"""

import numpy as np


def get_layout(device, n_atoms=None, spacing=None):
    """
    이 문제를 올릴 수 있는 레이아웃을 고른다.

    ★ 실기에서 발견한 제약 (2026-08-14 에뮬 리허설)
      MinQubitNumberError: "이 장비에서 이 레이아웃은 최소 76큐빗을 담아야 한다.
      단, 레이아웃이 허용 최소 트랩 수(60)를 정확히 가지면 임의로 작은
      레지스터도 만들 수 있다."

      즉 격자는 '최소 채움 비율'을 지켜야 한다. 큰 격자에 원자 몇 개만
      띄엄띄엄 놓는 것이 금지된다. 원자 6개를 190구멍 격자에 놓으면 거부된다.
      이것은 제약 5(격자)의 두 번째 층이다 —
        5-a. 원자는 격자 구멍에만 놓을 수 있다
        5-b. 격자는 최소 비율 이상 채워야 한다

      탈출구는 오류 메시지가 알려준다: 허용 최소 트랩 수짜리 격자를
      직접 만들면 임의 크기가 허용된다. device.accepts_new_layouts 가
      True 여야 한다.

    고르는 순서
      1. 보정된 레이아웃 중 [min_filling·traps, max_filling·traps] 안에
         n_atoms 가 들어가는 것 (작은 것부터)
      2. 없으면 min_layout_traps 개짜리 삼각격자를 직접 만든다
      3. 그것도 안 되면 실패 사유를 돌려준다

    반환: ((이름, 레이아웃), None) 또는 (None, 사유)
    """
    lays = getattr(device, "calibrated_register_layouts", None) or {}
    mn_f = getattr(device, "min_layout_filling", 0.0) or 0.0
    mx_f = getattr(device, "max_layout_filling", 1.0) or 1.0
    mn_t = getattr(device, "min_layout_traps", 1) or 1

    if n_atoms is None:
        items = sorted(lays.items(), key=lambda kv: kv[1].number_of_traps)
        return (items[0] if items else None), (None if items else "레이아웃 없음")

    # 1) 보정된 레이아웃 중 조건을 만족하는 것
    fits = []
    for name, lay in lays.items():
        nt = lay.number_of_traps
        lo = mn_f * nt
        hi = mx_f * nt
        exempt = (nt == mn_t)            # 최소 트랩 수면 크기 제한 면제
        if exempt or (lo <= n_atoms <= hi):
            fits.append((nt, name, lay))
    if fits:
        fits.sort()
        nt, name, lay = fits[0]
        return (name, lay), None

    # 2) 최소 트랩 수짜리 격자를 직접 만든다
    if getattr(device, "accepts_new_layouts", False):
        sp = spacing or getattr(device, "min_atom_distance", 5.0)
        try:
            from pulser.register.special_layouts import TriangularLatticeLayout
            lay = TriangularLatticeLayout(n_traps=int(mn_t), spacing=float(sp))
            device.validate_layout(lay)
            return (f"TriangularLatticeLayout({int(mn_t)}, {sp}um) [직접 생성]",
                    lay), None
        except Exception as e:
            return None, (f"직접 생성 실패: {type(e).__name__}: {e} "
                          f"(min_layout_traps={mn_t}, spacing={sp})")

    return None, (f"원자 {n_atoms}개를 담을 레이아웃이 없다 "
                  f"(채움 {mn_f}~{mx_f}, 최소 트랩 {mn_t}, 새 레이아웃 불가)")


def snap_to_layout(coords, layout, device=None):
    """
    자유 좌표를 격자 트랩에 붙인다.

    두 원자가 같은 트랩을 원하면 충돌이므로, 먼저 온 쪽이 차지하고
    나중 쪽은 그 다음으로 가까운 빈 트랩으로 밀린다.
    이 '밀림'이 곧 격자 제약의 대가이며, 결합 오차로 나타난다.

    반환: trap_ids, snapped_coords, info
    """
    coords = np.asarray(coords, dtype=float)
    traps = np.asarray(layout.coords, dtype=float)
    n = len(coords)

    # 격자 중심에 맞춰 평행이동 (격자는 원점 중심이다)
    coords = coords - coords.mean(axis=0) + traps.mean(axis=0)

    # 각 원자가 원하는 트랩을 가까운 순서로 나열
    d = np.linalg.norm(coords[:, None, :] - traps[None, :, :], axis=-1)
    order = np.argsort(d, axis=1)

    taken = set()
    trap_ids = []
    displaced = 0
    for i in range(n):
        chosen = None
        for rank, t in enumerate(order[i]):
            if int(t) not in taken:
                chosen = int(t)
                if rank > 0:
                    displaced += 1
                break
        if chosen is None:
            return None, None, {"error": "빈 트랩이 부족하다"}
        taken.add(chosen)
        trap_ids.append(chosen)

    snapped = traps[trap_ids]
    shift = np.linalg.norm(snapped - coords, axis=1)

    info = {
        "n_atoms": n,
        "n_traps": int(layout.number_of_traps),
        "filling": round(n / layout.number_of_traps, 4),
        "displaced_atoms": displaced,
        "mean_shift_um": round(float(shift.mean()), 3),
        "max_shift_um": round(float(shift.max()), 3),
    }

    # 장비의 채움 비율 제약도 확인한다
    if device is not None:
        mn = getattr(device, "min_layout_filling", 0.0)
        mx = getattr(device, "max_layout_filling", 1.0)
        info["filling_limits"] = [mn, mx]
        info["filling_ok"] = bool(mn <= info["filling"] <= mx)
    return trap_ids, snapped, info


def coupling_distortion(Q, snapped_coords, C6=865723.02, r_strong=8.0):
    """
    격자에 붙인 뒤 결합이 얼마나 틀어졌는가.

    목표 결합비 vs 실현 결합비를 비교한다.
    (전체 배율은 레이저 세기로 흡수되므로 '비'로 본다)

    반환: 상대 오차 통계
    """
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))
    iu = np.triu_indices(n, 1)
    target = b[iu]
    mask = target > 1e-12
    if mask.sum() < 2:
        return {"n_pairs": int(mask.sum()), "note": "결합이 2개 미만이라 비교 불가"}

    d = np.linalg.norm(snapped_coords[:, None, :] - snapped_coords[None, :, :],
                       axis=-1)[iu]
    realized = np.where(d > 1e-9, C6 / np.maximum(d, 1e-9) ** 6, 0.0)

    t = target[mask] / target[mask].max()
    r = realized[mask] / realized[mask].max()
    rel = np.abs(r - t) / np.maximum(t, 1e-12)

    # 결합 없는 쌍(target<=0)에 원치 않는 결합이 얼마나 생겼는지도 본다
    spurious = 0.0
    if (~mask).sum() > 0:
        sp = realized[~mask] / max(realized[mask].max(), 1e-12)
        spurious = float(sp.max())

    # 읽기 쉬운 지표: 로그 잔차의 표준편차 -> '몇 배쯤 틀리는가'
    #   전체 배율은 레이저 세기로 흡수되므로 평균은 빼고 퍼짐만 본다.
    res = np.log(realized[mask]) - np.log(target[mask])
    log_std = float(np.std(res))
    return {
        "n_pairs": int(mask.sum()),
        "typical_error_factor": round(float(np.exp(log_std)), 2),
        "log_residual_std": round(log_std, 4),
        "rel_error_median": round(float(np.median(rel)), 4),
        "spurious_max_ratio": round(spurious, 4),
        "note": "typical_error_factor 는 '결합 세기가 보통 몇 배쯤 틀리는가'. "
                "1.0 이 완벽. spurious 는 결합이 없어야 할 쌍에 생긴 최대 결합비",
    }


def build_register(coords, device, prefer_traps=None):
    """
    자유 좌표 -> 격자 스냅 -> 제출 가능한 레지스터.
    반환: (register, info) 또는 (None, 사유가 담긴 info)
    """
    picked, err = get_layout(device, prefer_traps or len(coords) * 3)
    if picked is None:
        return None, {"error": err}
    name, layout = picked

    trap_ids, snapped, info = snap_to_layout(coords, layout, device)
    if trap_ids is None:
        return None, info
    info["layout"] = str(name)

    try:
        reg = layout.define_register(*trap_ids)
    except Exception as e:
        info["error"] = f"레지스터 생성 실패: {type(e).__name__}: {e}"
        return None, info

    try:
        device.validate_register(reg)
    except Exception as e:
        info["error"] = f"장비 검증 실패: {type(e).__name__}: {e}"
        return None, info

    return reg, info


# ============================================================================
# 격자 위에서 직접 배치를 찾는다 (PACE 의 '인코딩 도구함'에 해당)
# ============================================================================
def _realized(coords, C6=865723.02):
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return C6 / d ** 6


def _objective(assign, traps, T, C6=865723.02):
    """
    목표 결합비 T 와 실현 결합비의 제곱 오차.
    결합이 없어야 할 쌍(T=0)에 생긴 결합도 함께 벌한다 — 이게 격자의 주된 손해다.
    """
    R = _realized(traps[assign], C6)
    n = len(assign)
    iu = np.triu_indices(n, 1)
    r = R[iu]
    rm = r.max()
    if rm <= 0:
        return np.inf
    return float(((r / rm - T) ** 2).sum())


def lattice_optimize(Q, layout, device=None, iters=4000, restarts=4, seed=0,
                     C6=865723.02, init_coords=None):
    """
    트랩 배치를 직접 탐색해 목표 결합비에 가장 가까운 배치를 찾는다.

    '자유 공간 배치 -> 가까운 구멍에 스냅' 은 격자를 나중에 고려하므로 손해가 크다.
    여기서는 처음부터 격자 위에서만 움직인다 (원자 이동 / 두 원자 교환).
    이것이 기획서가 말한 '문제를 알고 하는 컴파일'의 실제 형태다.

    반환: trap_ids, coords, info
    """
    n = Q.shape[0]
    traps = np.asarray(layout.coords, dtype=float)
    n_traps = len(traps)
    if n > n_traps:
        return None, None, {"error": f"원자 {n}개 > 트랩 {n_traps}개"}

    b = Q - np.diag(np.diag(Q))
    iu = np.triu_indices(n, 1)
    tgt = np.maximum(b[iu], 0.0)
    if tgt.max() <= 0:
        return None, None, {"error": "양의 결합이 없다"}
    T = tgt / tgt.max()

    rng = np.random.default_rng(seed)
    best_assign, best_obj = None, np.inf

    for r_i in range(restarts):
        if r_i == 0 and init_coords is not None:
            ids, _, _ = snap_to_layout(init_coords, layout, device)
            assign = np.array(ids) if ids is not None else rng.permutation(n_traps)[:n]
        else:
            assign = rng.permutation(n_traps)[:n]
        obj = _objective(assign, traps, T, C6)
        free = np.array(sorted(set(range(n_traps)) - set(assign.tolist())))

        T0, T1 = max(obj * 0.1, 1e-6), 1e-9
        for t in range(iters):
            temp = T0 * (T1 / T0) ** (t / iters)
            cand = assign.copy()
            if rng.random() < 0.7 and len(free) > 0:
                i = rng.integers(n)
                j = rng.integers(len(free))
                cand[i] = free[j]
            else:
                i, j = rng.integers(n), rng.integers(n)
                cand[i], cand[j] = cand[j], cand[i]
            o2 = _objective(cand, traps, T, C6)
            if o2 <= obj or rng.random() < np.exp(min(0.0, (obj - o2) / max(temp, 1e-12))):
                if not np.array_equal(cand, assign):
                    free = np.array(sorted(set(range(n_traps)) - set(cand.tolist())))
                assign, obj = cand, o2
                if obj < best_obj:
                    best_obj, best_assign = obj, assign.copy()

    if best_assign is None:
        return None, None, {"error": "탐색 실패"}

    coords = traps[best_assign]
    info = {"objective": round(float(best_obj), 6),
            "n_atoms": n, "n_traps": n_traps,
            "filling": round(n / n_traps, 4),
            "method": "격자 직접 탐색"}
    if device is not None:
        mn = getattr(device, "min_layout_filling", 0.0)
        mx = getattr(device, "max_layout_filling", 1.0)
        info["filling_ok"] = bool(mn <= info["filling"] <= mx)
    return [int(x) for x in best_assign], coords, info


def lattice_friendliness(Q, layout, device=None, **kw):
    """
    이 문제가 격자에 얼마나 잘 맞는가. 낮을수록 친화적이다.
    반환: (점수, trap_ids, coords, 왜곡 통계)
    """
    ids, coords, info = lattice_optimize(Q, layout, device, **kw)
    if ids is None:
        return np.inf, None, None, info
    dist = coupling_distortion(Q, coords)
    score = dist.get("rel_error_median", np.inf) + dist.get("spurious_max_ratio", 0.0)
    return float(score), ids, coords, {**info, **dist}


# ============================================================================
# 격자가 낼 수 있는 결합값 사전 — 친화도 판정의 기준
# ============================================================================
def achievable_couplings(layout, C6=865723.02, top=8):
    """
    격자 위 두 원자가 만들 수 있는 결합비의 집합.
    삼각격자(간격 a)에서는 거리가 a*sqrt(i^2+ij+j^2) 로 이산이고,
    결합은 거리의 6제곱에 반비례하므로 급격히 떨어진다.
    실측(a=5.0um): 1.0 / 0.037 / 0.016 / 0.0029 ...
    -> 사실상 '가장 가까운 이웃이냐 아니냐'의 이분법이며,
       그 사이 값(0.5, 0.3 등)은 어떤 배치로도 만들 수 없다.
    """
    t = np.asarray(layout.coords, dtype=float)
    n = len(t)
    d = np.linalg.norm(t[:, None, :] - t[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    dd = np.unique(np.round(d[iu], 3))[:top]
    u = C6 / dd ** 6
    return dd, u / u[0]


def friendliness_score(Q, layout, C6=865723.02):
    """
    목표 결합 분포가 격자의 이산 집합에 얼마나 가까운가. 0에 가까울수록 친화적.

    각 목표 결합비를 '가장 가까운 실현 가능값'으로 반올림했을 때의
    상대 오차 중앙값으로 정의한다. 배치를 실제로 찾기 전에,
    문제만 보고 미리 판정할 수 있다는 점이 중요하다 (탐침의 성격).
    """
    _, avail = achievable_couplings(layout, C6, top=12)
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))
    iu = np.triu_indices(n, 1)
    v = b[iu]
    v = v[v > 1e-12]
    if v.size < 2:
        return np.inf, {"note": "결합이 2개 미만"}
    t = v / v.max()
    nearest = avail[np.abs(t[:, None] - avail[None, :]).argmin(axis=1)]
    rel = np.abs(nearest - t) / np.maximum(t, 1e-12)
    return float(np.median(rel)), {
        "n_couplings": int(t.size),
        "rel_error_median": round(float(np.median(rel)), 4),
        "rel_error_mean": round(float(rel.mean()), 4),
        "frac_within_10pct": round(float((rel < 0.1).mean()), 4),
        "achievable": [round(float(x), 5) for x in avail[:5]],
    }


# ============================================================================
# 문제 인지 배치 (PACE 의 격자 단계)
# ============================================================================
def _pair_arrays(Q):
    """결합 목표. 전체 배율은 자유도이므로 로그 잔차로 다룬다."""
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))
    iu = np.triu_indices(n, 1)
    tgt = b[iu]
    coupled = tgt > 1e-12
    return iu, tgt, coupled


def placement_cost(trap_ids, traps, iu, tgt, coupled, C6=865723.02,
                   w_spurious=1.0):
    """
    배치 하나의 나쁨 정도.

      항 1 (결합 일치) : 결합이 있어야 할 쌍에서 log(실현/목표)의 분산.
                        전체 배율은 레이저 세기로 흡수되므로 평균은 빼고 분산만 본다.
      항 2 (원치 않은 결합) : 결합이 없어야 할 쌍에 생긴 결합이
                        가장 약한 정상 결합보다 세면 벌점.

    낮을수록 좋다.
    """
    P = traps[np.asarray(trap_ids)]
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)[iu]
    d = np.maximum(d, 1e-9)
    real = C6 / d ** 6

    if coupled.sum() < 2:
        return float("inf")
    res = np.log(real[coupled]) - np.log(tgt[coupled])
    cost = float(np.var(res))

    if (~coupled).sum() > 0:
        floor = np.log(real[coupled]).min()
        over = np.maximum(np.log(real[~coupled]) - floor, 0.0)
        cost += w_spurious * float((over ** 2).mean())
    return cost


def lattice_place(Q, layout, device=None, refine_sweeps=6, C6=865723.02,
                  seed=0, init_coords=None, maximize=False):
    """
    QUBO 를 격자 위에 배치한다.

      1단계 : 자유 좌표(MDS)를 가장 가까운 구멍에 붙인다 — 이것이 기준선이다.
      2단계 : 원자 하나를 빈 구멍으로 옮겨 보며 비용이 줄면 채택한다.
              몇 번 쓸어도 더 못 줄이면 멈춘다.
              ★ 이 2단계가 '문제를 보고 컴파일한다'는 PACE 의 격자판이다.

    maximize=True 로 두면 일부러 나쁜 배치를 찾는다.
    격자 왜곡의 효과를 짝지어 비교할 때 쓴다 (같은 문제, 좋은 배치 vs 나쁜 배치).

    반환: dict(trap_ids, cost_initial, cost_final, improvement, ...)
    """
    traps = np.asarray(layout.coords, dtype=float)
    n_traps = len(traps)
    n = Q.shape[0]
    if n > n_traps:
        return {"error": f"원자 {n}개 > 구멍 {n_traps}개"}

    iu, tgt, coupled = _pair_arrays(Q)
    if coupled.sum() < 2:
        return {"error": "결합이 2개 미만이라 배치를 평가할 수 없다"}

    # 1단계: 최근접 스냅
    if init_coords is None:
        rng = np.random.default_rng(seed)
        cur = list(rng.choice(n_traps, size=n, replace=False))
    else:
        ids, _, _ = snap_to_layout(init_coords, layout, device)
        cur = list(ids) if ids is not None else list(range(n))

    sign = -1.0 if maximize else 1.0
    c0 = placement_cost(cur, traps, iu, tgt, coupled, C6)
    best, best_c = list(cur), c0

    # 2단계: 한 원자씩 빈 구멍으로 옮겨 보기
    moves = 0
    for _ in range(refine_sweeps):
        improved = False
        free = [t for t in range(n_traps) if t not in set(best)]
        for i in range(n):
            keep = best[i]
            for t in free:
                trial = list(best)
                trial[i] = t
                c = placement_cost(trial, traps, iu, tgt, coupled, C6)
                if sign * c < sign * best_c - 1e-12:
                    best, best_c, improved, moves = trial, c, True, moves + 1
                    free = [x for x in range(n_traps) if x not in set(best)]
                    break
            if best[i] != keep:
                continue
        if not improved:
            break

    snapped = traps[np.asarray(best)]
    out = {
        "trap_ids": [int(t) for t in best],
        "cost_initial": round(float(c0), 5),
        "cost_final": round(float(best_c), 5),
        "improvement": round(float(c0 - best_c), 5),
        "moves_accepted": moves,
        "n_atoms": n, "n_traps": int(n_traps),
        "filling": round(n / n_traps, 4),
        "mode": "maximize(나쁜 배치 탐색)" if maximize else "minimize(문제 인지 배치)",
    }
    out.update(coupling_distortion(Q, snapped, C6=C6))
    return out


def register_from_traps(layout, trap_ids, device=None):
    """구멍 번호 목록에서 제출 가능한 레지스터를 만든다."""
    try:
        reg = layout.define_register(*[int(t) for t in trap_ids])
    except Exception as e:
        return None, f"레지스터 생성 실패: {type(e).__name__}: {e}"
    if device is not None:
        try:
            device.validate_register(reg)
        except Exception as e:
            return None, f"장비 검증 실패: {type(e).__name__}: {e}"
    return reg, None