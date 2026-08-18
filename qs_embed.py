"""
qs_embed.py — 중성원자 배치 (가중 MDS)

왜 새로 쓰나
  이전 판(qs_toy.embed_2d)은 결합이 0인 쌍에도 '먼 거리(50um)'를 목표로 줬다.
  그런데 결합 0은 '정확히 50um 떨어져라'가 아니라 '충분히 멀기만 하면 된다'는
  부등식 제약이다. 등식으로 다루면 희소한 문제일수록 원자를 불필요하게 밀어내
  반경이 터지고, 그 결과 '집중도가 낮을수록 배치가 어렵다'는 거꾸로 된 결론이 나온다.

  여기서는 가중 SMACOF 를 쓴다.
    결합 있는 쌍 : 가중 1, 목표 거리 = (C6 / U_ij)^(1/6)
    결합 없는 쌍 : 가중 0. 단 현재 거리가 최소간격보다 가까울 때만
                   가중 w_rep 로 최소간격까지 밀어낸다 (부등식 제약의 근사)

  이 차이가 기하 항의 측정 결과를 바꾼다. 이전 판 수치와 섞지 말 것.
"""

import numpy as np

C6_DEFAULT = 865723.02   # rad/us * um^6


def target_distances(Q, C6=C6_DEFAULT, r_strong=8.0):
    """
    결합 -> 목표 거리. 결합이 없는 쌍은 목표 없음(mask=False)으로 표시한다.
    음수 결합은 실현 불가이므로 개수만 세어 돌려준다 (제약 1).

    반환: D(목표 거리), mask(목표가 있는 쌍), n_impossible
    """
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))
    pos = b[b > 1e-12]
    U_max = C6 / (r_strong ** 6)
    scale = U_max / pos.max() if pos.size else 1.0

    D = np.zeros((n, n))
    mask = np.zeros((n, n), dtype=bool)
    n_impossible = 0
    for i in range(n):
        for j in range(i + 1, n):
            v = b[i, j] * scale
            if v > 1e-12:
                r = (C6 / v) ** (1.0 / 6.0)
                D[i, j] = D[j, i] = r
                mask[i, j] = mask[j, i] = True
            elif v < -1e-12:
                n_impossible += 1
    return D, mask, n_impossible


def embed(D, mask, min_dist=5.0, n_iter=600, w_rep=0.3, seed=0):
    """
    가중 SMACOF 로 2차원 배치.

    mask=True 인 쌍만 목표 거리를 맞추고,
    mask=False 인 쌍은 min_dist 보다 가까울 때만 밀어낸다.

    반환: coords(n,2), stress(결합 있는 쌍에 대한 상대 오차)
    """
    n = D.shape[0]
    rng = np.random.default_rng(seed)

    # 초기값: 결합 있는 쌍의 목표 거리로 고전 MDS, 없는 쌍은 중앙값으로 채움
    fill = np.median(D[mask]) if mask.any() else min_dist * 2
    D0 = np.where(mask, D, fill)
    np.fill_diagonal(D0, 0.0)
    Jc = np.eye(n) - np.ones((n, n)) / n
    Bm = -0.5 * Jc @ (D0 ** 2) @ Jc
    w, V = np.linalg.eigh(Bm)
    idx = np.argsort(w)[::-1][:2]
    X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
    if not np.isfinite(X).all() or np.allclose(X, 0):
        X = rng.normal(scale=min_dist * 2, size=(n, 2))

    for _ in range(n_iter):
        d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        np.fill_diagonal(d, 1.0)
        d = np.maximum(d, 1e-9)

        # 가중치와 목표를 매 반복 갱신 (반발항은 위반 중일 때만 켠다)
        W = mask.astype(float)
        Dt = np.where(mask, D, 0.0)
        viol = (~mask) & (d < min_dist)
        np.fill_diagonal(viol, False)
        W[viol] = w_rep
        Dt[viol] = min_dist

        if W.sum() == 0:
            break

        # 가중 SMACOF 한 걸음:  X <- V^+ B(X) X
        Vm = -W.copy()
        np.fill_diagonal(Vm, 0.0)
        np.fill_diagonal(Vm, -Vm.sum(axis=1))

        R = np.where(W > 0, W * Dt / d, 0.0)
        np.fill_diagonal(R, 0.0)
        Bx = -R
        np.fill_diagonal(Bx, R.sum(axis=1))

        X = np.linalg.pinv(Vm) @ (Bx @ X)
        X = X - X.mean(axis=0)

    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    m = mask[iu]
    if m.any():
        num = ((d[iu][m] - D[iu][m]) ** 2).sum()
        den = (D[iu][m] ** 2).sum()
        stress = float(np.sqrt(num / den)) if den > 0 else 0.0
    else:
        stress = 0.0
    return X, stress


def rescale_to_min_dist(X, min_dist):
    """최소 간격을 만족하도록 전체에 균일 배율을 곱한다 (상대 구조 보존)."""
    n = len(X)
    if n < 2:
        return X, 1.0
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    dmin = d[iu].min()
    if dmin <= 0:
        return X, 1.0
    if dmin < min_dist:
        k = (min_dist / dmin) * 1.001
        return X * k, float(k)
    return X, 1.0


def geometry(X):
    X = np.asarray(X, dtype=float)
    n = len(X)
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    return {
        "min_pair_distance": float(d[iu].min()) if iu[0].size else 0.0,
        "max_radius": float(np.linalg.norm(X - X.mean(axis=0), axis=1).max()),
    }


def place(Q, min_dist=5.0, C6=C6_DEFAULT, r_strong=8.0, seed=0):
    """target_distances -> embed -> rescale -> geometry 한 묶음."""
    D, mask, n_imp = target_distances(Q, C6=C6, r_strong=r_strong)
    if n_imp > 0:
        return None, {"impossible_pairs": n_imp}
    X, stress = embed(D, mask, min_dist=min_dist, seed=seed)
    X, scale = rescale_to_min_dist(X, min_dist)
    g = geometry(X)
    g.update(impossible_pairs=0, embed_stress=stress, rescale_factor=scale,
             coupling_density=float(mask[np.triu_indices(len(Q), 1)].mean()))
    return X, g