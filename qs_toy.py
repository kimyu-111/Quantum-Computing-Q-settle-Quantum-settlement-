"""
qs_toy.py — 공통 유틸 (토큰 불필요, 전부 로컬)

[중요] 여기 있는 인스턴스 생성기는 '자리 표시자(placeholder)'다.
       실제로는 팀의 qs_core 모듈로 교체해야 한다. 교체 지점은 make_instance() 하나뿐이다.
       이 토이 생성기가 기획서의 실측 경향(집중도↑ → 배치 실패)을 재현한다는 보장은 없다.
       구조와 배관을 검증하는 용도이지, 결과를 발표 자료에 싣는 용도가 아니다.

담고 있는 것:
  1. make_instance()      : 결제 N건 / 은행 B개 짜리 QUBO 하나 생성
  2. gauge_transform()    : 게이지 변환 (기획서 3-3, A급 연산 — 에너지 정확 보존)
  3. couplings_to_dists() : 결합 세기 -> 원자 간 목표 거리 (제약 1)
  4. embed_2d()           : 목표 거리를 평면에 배치 (제약 2, '기하 항')
  5. brute_force()        : 고전 완전탐색 기준선

QUBO 규약:  E(x) = sum_i Q[i,i] x_i + sum_{i<j} Q[i,j] x_i x_j ,  x_i in {0,1}
            (Q 는 대칭이며, 비대각 원소는 한 번만 세는 것으로 약속한다)
"""

import numpy as np

# ----------------------------------------------------------------------------
# 0. 에너지
# ----------------------------------------------------------------------------
def qubo_energy(Q, x, const=0.0):
    """E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + const"""
    x = np.asarray(x, dtype=float)
    lin = float(np.diag(Q) @ x)
    off = Q - np.diag(np.diag(Q))
    quad = float(0.5 * (x @ off @ x))     # 대칭 행렬이므로 절반
    return lin + quad + const


# ----------------------------------------------------------------------------
# 1. 토이 결제 인스턴스
# ----------------------------------------------------------------------------
def make_instance(n_payments=8, n_banks=4, concentration=None, seed=0):
    """
    결제 n_payments건, 은행 n_banks개인 상계 문제를 QUBO 로 만든다.
    변수 x_i = 1 이면 결제 i 를 이번 주기에 처리, 0 이면 다음 주기로 미룸.

    concentration 을 주면 은행당 결제 수(집중도)에 맞춰 은행 수를 정한다.
    기획서 판정 규칙: 집중도 > 2.0 이면 중성원자 아날로그 부적합 (표 3-13)
    """
    rng = np.random.default_rng(seed)
    if concentration is not None:
        n_banks = max(2, int(round(n_payments / concentration)))

    senders = rng.integers(0, n_banks, size=n_payments)
    receivers = np.array([
        rng.choice([b for b in range(n_banks) if b != s]) for s in senders
    ])
    amounts = rng.integers(1, 10, size=n_payments).astype(float)

    n = n_payments
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = -amounts[i]                       # 처리하면 보상

    for i in range(n):
        for j in range(i + 1, n):
            w = 0.0
            if senders[i] == senders[j]:
                w += 0.5 * min(amounts[i], amounts[j])   # 같은 은행에서 나감 = 유동성 경쟁
            if receivers[i] == senders[j] or receivers[j] == senders[i]:
                w -= 0.4 * min(amounts[i], amounts[j])   # 받아서 다시 보냄 = 재활용
            Q[i, j] = Q[j, i] = w

    info = {
        "n_payments": int(n_payments),
        "n_banks": int(n_banks),
        "concentration": float(n_payments / n_banks),
        "seed": int(seed),
        "senders": senders.tolist(),
        "receivers": receivers.tolist(),
        "amounts": amounts.tolist(),
    }
    return Q, info


def coupling_stats(Q):
    """결합항(비대각) 중 음수의 개수와 무게. 기획서의 '잔여 음수 무게'."""
    n = Q.shape[0]
    iu = np.triu_indices(n, 1)
    off = Q[iu]
    neg = off[off < 0]
    return {
        "n_couplings": int(off.size),
        "n_negative": int(neg.size),
        "negative_ratio": float(neg.size / off.size) if off.size else 0.0,
        "negative_weight": float(np.abs(neg).sum()),
    }


# ----------------------------------------------------------------------------
# 2. 게이지 변환 (A급 연산)
# ----------------------------------------------------------------------------
def gauge_transform(Q):
    """
    변수 부분집합 S 에 대해 x_i -> 1 - y_i 로 뒤집는다.
    이는 {0,1}^n 위의 전단사이므로 '에너지 스펙트럼을 정확히 보존'한다 (기획서 3-3).

    S 를 고르는 기준: 음수 결합이 S 와 S밖을 가로지르게 만들면 그 결합의 부호가 뒤집힌다.
    부호 그래프가 균형(Harary 1953)이면 음수가 전부 사라지고,
    아니면 잔여 음수가 남는다. 그 잔여가 '게이지 항'이다.

    주의: 최적의 S 를 찾는 것은 최대 절단 환원으로 NP-난해다(부록 B, 25번).
          아래는 BFS 어림법이므로 residual 은 상한이다.

    반환: Q2, flips(bool 배열), residual, const
          보장:  E_Q(x) == E_Q2(y) + const,  단 y = flips 적용 결과
    """
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))       # 결합항만
    a = np.diag(Q).copy()             # 선형항

    # --- S 결정: BFS 로 각 변수에 진영(+1 / -1) 배정 ---
    side = np.zeros(n, dtype=int)
    for start in range(n):
        if side[start] != 0:
            continue
        side[start] = 1
        queue = [start]
        while queue:
            i = queue.pop(0)
            for j in range(n):
                if i == j or b[i, j] == 0:
                    continue
                want = -side[i] if b[i, j] < 0 else side[i]
                if side[j] == 0:
                    side[j] = want
                    queue.append(j)
    flips = (side < 0)

    # --- 새 계수 계산 ---
    b2 = b.copy()
    a2 = a.copy()
    const = 0.0

    for i in range(n):
        if flips[i]:
            a2[i] = -a[i]
            const += a[i]

    for i in range(n):
        for j in range(i + 1, n):
            bij = b[i, j]
            if bij == 0:
                continue
            fi, fj = flips[i], flips[j]
            if fi and fj:
                # b(1-y_i)(1-y_j) = b - b y_i - b y_j + b y_i y_j
                b2[i, j] = b2[j, i] = bij
                a2[i] -= bij
                a2[j] -= bij
                const += bij
            elif fi and not fj:
                # b(1-y_i) y_j = b y_j - b y_i y_j
                b2[i, j] = b2[j, i] = -bij
                a2[j] += bij
            elif fj and not fi:
                b2[i, j] = b2[j, i] = -bij
                a2[i] += bij
            else:
                b2[i, j] = b2[j, i] = bij

    Q2 = b2 + np.diag(a2)
    residual = coupling_stats(Q2)["negative_weight"]
    return Q2, flips, residual, const


def check_gauge_preservation(Q, Q2, flips, const, max_n=16):
    """
    A급 연산 보존성 검사 (표 4-6 '등급 체계의 보존성', 통과 기준 = 오차 0).
    모든 x 에 대해 E_Q(x) == E_Q2(y) + const 인지 전수 대조.
    """
    n = Q.shape[0]
    if n > max_n:
        raise ValueError(f"전수 대조는 {max_n}큐빗까지")
    worst = 0.0
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        y = np.where(flips, 1 - x, x)
        worst = max(worst, abs(qubo_energy(Q, x) - qubo_energy(Q2, y, const)))
    return float(worst)


# ----------------------------------------------------------------------------
# 3. 결합 -> 원자 간 거리 (제약 1)
# ----------------------------------------------------------------------------
C6_DEFAULT = 865723.02   # rad/us * um^6 (Pulser AnalogDevice 의 상호작용 계수)

def couplings_to_dists(Q, C6=C6_DEFAULT, r_strong=8.0, d_far=50.0):
    """
    중성원자 상호작용 U_ij = C6 / r_ij^6 은 '항상 양수'다.
    목표 결합 b_ij > 0 이면 r_ij = (C6 / b_ij)^(1/6) 로 실현 가능하지만,
    b_ij < 0 이면 실현할 거리가 존재하지 않는다 -> 제약 1, 표 4-4 A단계의 거부 근거.

    r_strong: 가장 강한 결합을 몇 um 에 놓을지. 전체 규모는 자유도이며
              균일 배율은 모든 U 를 같은 비율로 바꾸므로 레이저 세기로 흡수된다.
    반환: D(목표 거리), n_impossible(실현 불가 쌍 수)
    """
    n = Q.shape[0]
    b = Q - np.diag(np.diag(Q))
    pos = b[b > 0]
    U_max = C6 / (r_strong ** 6)
    scale = U_max / pos.max() if pos.size else 1.0

    D = np.full((n, n), d_far)
    n_impossible = 0
    for i in range(n):
        for j in range(i + 1, n):
            v = b[i, j] * scale
            if v > 1e-12:
                D[i, j] = D[j, i] = min((C6 / v) ** (1.0 / 6.0), d_far)
            elif v < -1e-12:
                n_impossible += 1
                D[i, j] = D[j, i] = d_far
            else:
                D[i, j] = D[j, i] = d_far
    np.fill_diagonal(D, 0.0)
    return D, n_impossible


# ----------------------------------------------------------------------------
# 4. 평면 배치 (제약 2 — '기하 항')
# ----------------------------------------------------------------------------
def embed_2d(D, min_dist=None, n_iter=400, seed=0):
    """
    목표 거리 행렬 D 를 2차원에 배치한다 (고전 MDS 초기화 + SMACOF 반복).
    평면에 그대로 담기지 않으면 stress 가 커지고, 그것이 '기하 항'이다.

    min_dist 를 주면 배치 후 전체 좌표에 균일 배율을 곱해 최소 간격을 맞춘다.
    균일 배율은 모든 상호작용을 같은 비율로 바꾸므로 상대 구조를 보존한다.
    그 대가로 전체 반경이 커지고, 반경 상한이 진짜 병목이 된다.

    반환: coords(n,2), stress(상대 오차), scale_applied
    """
    n = D.shape[0]
    D2 = D ** 2
    Jc = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * Jc @ D2 @ Jc
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    coords = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))

    rng = np.random.default_rng(seed)
    if not np.isfinite(coords).all():
        coords = rng.normal(scale=10, size=(n, 2))

    for _ in range(n_iter):
        d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        d[d < 1e-9] = 1e-9
        ratio = D / d
        np.fill_diagonal(ratio, 0.0)
        Bm = -ratio
        np.fill_diagonal(Bm, ratio.sum(axis=1))
        coords = (Bm @ coords) / n

    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    denom = (D[iu] ** 2).sum()
    stress = float(np.sqrt(((d[iu] - D[iu]) ** 2).sum() / denom)) if denom > 0 else 0.0

    scale_applied = 1.0
    if min_dist is not None and n > 1:
        dmin = d[iu].min()
        if 0 < dmin < min_dist:
            scale_applied = (min_dist / dmin) * 1.001   # 부동소수 여유
            coords = coords * scale_applied

    coords = coords - coords.mean(axis=0)   # 원점 중심
    return coords, stress, scale_applied


def register_geometry(coords):
    """배치의 기하 지표: 최소 간격과 최대 반경."""
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    return {
        "min_pair_distance": float(d[iu].min()) if iu[0].size else 0.0,
        "max_radius": float(np.linalg.norm(coords, axis=1).max()),
    }


# ----------------------------------------------------------------------------
# 5. 고전 기준선 (완전탐색)
# ----------------------------------------------------------------------------
def brute_force(Q, const=0.0, max_n=22):
    """모든 2^n 조합 열거. 배점 3번 Classical Baseline 의 '완전탐색'."""
    n = Q.shape[0]
    if n > max_n:
        raise ValueError(f"완전탐색은 {max_n}큐빗까지. 현재 {n}")
    best_e, best_x = np.inf, None
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        e = qubo_energy(Q, x, const)
        if e < best_e:
            best_e, best_x = e, x
    return best_x.astype(int), float(best_e)