"""
Q-Settle 공통 코어 (하네스)
================================================================
3개의 뇌(고전 SA / IonQ QAOA / PASQAL QAA)가 공유하는 부분:
  - 문제 생성 (충격 훅 포함)
  - 다목적 QUBO 조립
  - 브루트포스 정답지
  - 목적값·제약·비용벡터 유틸

각 뇌 파일은 이 코어를 import 해서 build_qubo / qubo_cost_vector 를 쓰고,
동일한 인터페이스  solve(inst, weights) -> (payment_tuple, info)  를 구현한다.
"""

import numpy as np
from itertools import product

PENALTY = 20                       # 제약 위반 페널티
OBJECTIVES = ('settle', 'liquidity', 'delay')


# ═════════════════════════════════════════════════════════════
# 인스턴스 + 충격 훅
# ═════════════════════════════════════════════════════════════
class Instance:
    """
    payments: [(from, to, amount, delay_weight), ...]
    balances: {bank: 가용 유동성}
    """
    def __init__(self, banks, payments, balances, core, meta=None):
        self.banks    = banks
        self.payments = payments
        self.balances = balances
        self.core     = core
        self.meta     = meta or {}

    @property
    def amounts(self):
        return [p[2] for p in self.payments]

    @property
    def delays(self):
        return [p[3] for p in self.payments]


def gen_instance(n_banks=4, core_frac=0.5, seed=0, shock=None):
    """
    코어-주변부 결제망 생성.
      shock=None  → 평시
      shock=dict(liquidity_factor=0.5, backlog_frac=0.4, backlog_weight=3.0)
                  → 장애 복구 직후 (유동성 축소 + 백로그 지연가중↑)
    """
    rng = np.random.default_rng(seed)
    banks = [f'B{i}' for i in range(n_banks)]
    n_core = max(1, round(n_banks * core_frac))
    core = set(banks[:n_core])
    P_CC, P_CP, P_PP = 0.85, 0.40, 0.10

    raw = []
    for a in banks:
        for b in banks:
            if a == b:
                continue
            ac, bc = a in core, b in core
            p = P_CC if (ac and bc) else (P_CP if (ac or bc) else P_PP)
            if rng.random() < p:
                raw.append([a, b, int(rng.integers(1, 8))])

    payments = [(a, b, amt, 1.0) for a, b, amt in raw]
    balances = {bk: (10 if bk in core else 4) + int(rng.integers(0, 3))
                for bk in banks}

    meta = {'mode': 'normal'}
    if shock:
        lf = shock.get('liquidity_factor', 0.5)
        bf = shock.get('backlog_frac', 0.4)
        bw = shock.get('backlog_weight', 3.0)
        balances = {bk: max(1, int(round(v * lf))) for bk, v in balances.items()}
        n_bl = max(1, round(len(payments) * bf))
        bl_idx = set(rng.choice(len(payments), size=min(n_bl, len(payments)),
                                replace=False).tolist())
        payments = [(a, b, amt, (bw if k in bl_idx else 1.0))
                    for k, (a, b, amt, _) in enumerate(payments)]
        meta = {'mode': 'shock', 'liquidity_factor': lf,
                'backlog': sorted(bl_idx), 'backlog_weight': bw}

    return Instance(banks, payments, balances, core, meta)


def bank_coeffs(inst, bank):
    c = np.zeros(len(inst.payments))
    for k, (a, b, amt, _) in enumerate(inst.payments):
        if a == bank:
            c[k] += amt
        if b == bank:
            c[k] -= amt
    return c


# ═════════════════════════════════════════════════════════════
# 다목적 QUBO
#  ① settle    : -Σ amt·x          (미결제 최소)   선형
#  ② liquidity :  Σ_bank (순유출)²  (유동성 절감)   2차
#  ③ delay     :  Σ w·(1-x)         (지연 최소)     선형
# ═════════════════════════════════════════════════════════════
def slack_weights(coeffs, rhs):
    lo = sum(min(0, c) for c in coeffs)
    hi = sum(max(0, c) for c in coeffs)
    if hi <= rhs:
        return []
    U = int(rhs - lo)
    w, acc = [], 0
    while acc < U:
        wk = min(2 ** len(w), U - acc)
        w.append(int(wk)); acc += wk
    return w


def build_qubo(inst, weights=(1.0, 0.0, 0.0)):
    """다목적 가중합 QUBO. 반환: Q(대칭), const, npay, n_total"""
    w_s, w_l, w_d = weights
    npay = len(inst.payments)
    amounts, delays = inst.amounts, inst.delays

    n = npay
    slack_specs = []
    for bank in inst.banks:
        c = bank_coeffs(inst, bank)
        sw = slack_weights(c, inst.balances[bank])
        if not sw:
            continue
        idxs = list(range(n, n + len(sw)))
        n += len(sw)
        slack_specs.append((bank, c, sw, idxs))

    Q = np.zeros((n, n))
    const = 0.0

    for k in range(npay):                       # ① settle
        Q[k, k] += w_s * (-amounts[k])
    for k in range(npay):                       # ③ delay
        Q[k, k] += w_d * (-delays[k])
    const += w_d * sum(delays)
    for bank in inst.banks:                     # ② liquidity
        c = bank_coeffs(inst, bank)
        for i in range(npay):
            for j in range(npay):
                Q[i, j] += w_l * c[i] * c[j]

    for bank, c, sw, idxs in slack_specs:       # 제약 페널티
        a = np.zeros(n)
        a[:npay] = c
        for wk, idx in zip(sw, idxs):
            a[idx] = wk
        rhs = inst.balances[bank]
        for i in range(n):
            for j in range(n):
                Q[i, j] += PENALTY * a[i] * a[j]
        for i in range(n):
            Q[i, i] -= PENALTY * 2 * rhs * a[i]
        const += PENALTY * rhs ** 2

    return (Q + Q.T) / 2, const, npay, n


def energy(v, Q, const):
    v = np.asarray(v)
    return float(v @ Q @ v + const)


def qubo_cost_vector(Q, n, normalize=True):
    """
    각 계산기저 |k>(qubit0=MSB)의 QUBO 에너지 대각벡터.
    QAA(대각 해밀토니안)와 QAOA(비용 위상)가 공유.
    """
    diag = np.empty(2 ** n)
    for k in range(2 ** n):
        bits = np.array([(k >> (n - 1 - i)) & 1 for i in range(n)])
        diag[k] = bits @ Q @ bits
    diag -= diag.min()
    if normalize and diag.max() > 0:
        diag = diag / diag.max()
    return diag


def raw_objectives(inst, x):
    amounts, delays = inst.amounts, inst.delays
    settle = sum(a for a, xi in zip(amounts, x) if xi)
    unsettled = sum(a for a, xi in zip(amounts, x) if not xi)
    liq = sum(sum(c * xi for c, xi in zip(bank_coeffs(inst, bk), x)) ** 2
              for bk in inst.banks)
    delay = sum(w for w, xi in zip(delays, x) if not xi)
    return dict(settle=settle, unsettled=unsettled, liquidity=liq, delay=delay)


def feasible(inst, x):
    return all(sum(c * xi for c, xi in zip(bank_coeffs(inst, bk), x))
               <= inst.balances[bk] for bk in inst.banks)


def brute_truth(inst, weights):
    """가중합 QUBO 최소해 (payment 부분) — 정답지"""
    Q, const, npay, n = build_qubo(inst, weights)
    best_v, best_e = None, np.inf
    for v in product([0, 1], repeat=n):
        a = np.array(v)
        e = a @ Q @ a + const
        if e < best_e:
            best_e, best_v = e, v
    x = best_v[:npay]
    return x, best_e, raw_objectives(inst, x), feasible(inst, x)
