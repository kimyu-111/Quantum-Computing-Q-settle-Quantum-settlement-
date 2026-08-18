"""
qs_bridge.py — qs_core(진짜 인스턴스)와 step 스크립트를 잇는 다리

왜 필요한가
  두 코드의 QUBO 규약이 다르다.
    qs_core : energy(Q, const, z) = z @ Q @ z + const   (대칭형, 비대각이 두 번 세어짐)
    step_*  : E(x) = sum Q_ii x_i + sum_{i<j} Q_ij x_i x_j + const  (비대각 한 번)
  이 차이를 sym_to_upper 로 흡수한다. 변환 오차는 0으로 검증되어 있다.

  게이지 변환은 qs_toy 의 BFS 어림법을 버리고 qs_core.flip_qubo 를 쓴다.
  qs_core 쪽이 정확 판정(union-find 홀짝)에 최소화 대체 경로까지 갖췄다.
"""

import numpy as np
import qs_core as C


# ----------------------------------------------------------------------------
# 규약 변환
# ----------------------------------------------------------------------------
def to_step_convention(Q_sym):
    """qs_core 대칭형 -> step 스크립트 규약(비대각 한 번, 대칭 저장)."""
    U = C.sym_to_upper(Q_sym)
    off = np.triu(U, 1)
    return off + off.T + np.diag(np.diag(U))


# ----------------------------------------------------------------------------
# 인스턴스 만들기 (qs_toy.make_instance 를 대체)
# ----------------------------------------------------------------------------
def make_instance(n_banks=4, seed=0, shock=False, weights=(1.0, 0.0, 0.0),
                  core_frac=0.5):
    """
    진짜 결제망 인스턴스를 만들어 step 규약 QUBO 로 돌려준다.

    shock=True 면 장애 복구 직후 조건(qs_core.SHOCK: 유동성 0.5배,
    백로그 40%, 가중 3배)을 적용한다. 기획서의 '충격' 조건이 이것이다.

    반환: Q(step 규약), const, info
      info 에는 큐빗 구성이 들어 있다:
        npay   = 결제 비트 수 (진짜 결정 변수)
        n      = 전체 큐빗 수 (결제 + 조건부 슬랙)
        slack  = n - npay
    """
    inst = C.gen_instance(n_banks=n_banks, core_frac=core_frac, seed=seed,
                          shock=C.SHOCK if shock else None)
    Q_sym, const, npay, n, specs = C.build_qubo(inst, weights=weights)
    Q = to_step_convention(Q_sym)

    info = {
        "n_banks": len(inst.banks),
        "n_payments": npay,
        "n_qubits": n,
        "n_slack": n - npay,
        "concentration": npay / max(len(inst.banks), 1),
        "seed": seed,
        "mode": inst.meta.get("mode", "normal"),
        "amounts": list(inst.amounts),
        "balances": dict(inst.balances),
    }
    return Q, const, info, inst


# ----------------------------------------------------------------------------
# 게이지 변환 (qs_toy.gauge_transform 을 대체)
# ----------------------------------------------------------------------------
def gauge_transform(Q_step, const):
    """
    qs_core.flip_qubo 에 위임한다.
    step 규약 -> qs_core 규약 -> 변환 -> step 규약 으로 왕복한다.

    반환: Q2(step 규약), flips(bool 배열), residual_ratio, const2, meta
      residual_ratio 는 '무게 비율'이다 (qs_core.neg_weight_ratio).
      qs_toy 가 쓰던 '절대 무게'와 다르므로 혼동 금지.
    """
    Q_sym = C.upper_to_sym(_step_to_upper(Q_step))
    Q2_sym, const2, meta = C.flip_qubo(Q_sym, const)
    Q2 = to_step_convention(Q2_sym)

    n = Q_step.shape[0]
    flips = np.zeros(n, dtype=bool)
    for i in meta["flips"]:
        flips[i] = True
    return Q2, flips, float(meta["after"]), const2, meta


def _step_to_upper(Q_step):
    """step 규약(대칭 저장, 비대각 한 번) -> 위삼각형 전체계수."""
    U = np.triu(Q_step, 1)
    out = np.zeros_like(Q_step)
    out[np.triu_indices(len(Q_step), 1)] = U[np.triu_indices(len(Q_step), 1)]
    np.fill_diagonal(out, np.diag(Q_step))
    return out


# ----------------------------------------------------------------------------
# 결제 비트만 골라 보기 (배치 설계에 필요)
# ----------------------------------------------------------------------------
def payment_submatrix(Q, npay):
    """
    조건부 슬랙 비트를 떼고 결제 비트만 남긴 부분 행렬.
    중성원자 배치를 결제 비트 기준으로 볼 때 쓴다.
    ※ 슬랙을 떼면 문제가 달라지므로, 실행이 아니라 '구조 관찰'에만 쓸 것.
    """
    return Q[:npay, :npay].copy()


# ----------------------------------------------------------------------------
# 자가검사 — 다리가 제대로 놓였는지
# ----------------------------------------------------------------------------
def self_check(n_banks=4, seed=0, verbose=True):
    """규약 변환과 게이지 변환이 에너지를 보존하는지 전수 대조."""
    import qs_toy as T
    inst = C.gen_instance(n_banks=n_banks, seed=seed)
    Q_sym, const, npay, n, _ = C.build_qubo(inst)
    if n > 18:
        raise ValueError(f"전수 대조는 18큐빗까지. 현재 {n}")

    Q = to_step_convention(Q_sym)
    e_conv = 0.0
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        e_conv = max(e_conv, abs(C.energy(Q_sym, const, x) - T.qubo_energy(Q, x, const)))

    Q2, flips, resid, const2, meta = gauge_transform(Q, const)
    e_gauge = 0.0
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        y = np.where(flips, 1 - x, x)
        e_gauge = max(e_gauge, abs(T.qubo_energy(Q, x, const) -
                                   T.qubo_energy(Q2, y, const2)))
    if verbose:
        print(f"  규약 변환 오차 : {e_conv:.2e}")
        print(f"  게이지 보존 오차: {e_gauge:.2e}")
        print(f"  음수 무게 비율  : {meta['before']:.4f} -> {meta['after']:.4f} "
              f"(전부 제거 {meta['all_removed']})")
    return e_conv, e_gauge


if __name__ == "__main__":
    print("qs_bridge 자가검사")
    for nb in (3, 4, 5):
        print(f"[은행 {nb}]")
        self_check(n_banks=nb, seed=0)