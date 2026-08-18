"""
Q-Settle 토대 (qs_core)
================================================================
팀원 코드(qsettle_core.py)와 개선본 코드(qsettle_common.py)를 하나로 합친 것.
다른 모든 파일이 이 파일을 불러 쓴다.

[합치면서 정한 것 5가지 - 전부 앞선 실측에 근거]

 1. 비트 순서를 하나로 통일했다.
      팀원 코드: 큐빗0 = 맨 왼쪽,  개선본: 큐빗0 = 맨 오른쪽
      -> 여기서는 "큐빗 i = 정수의 i번째 자리(오른쪽부터)"로 통일.
      이유: 이래야 numpy로 한 번에 계산할 수 있어서 20큐빗 넘어도 빠르다.
      팀원 코드와 섞을 땐 반드시 flip_bit_order() 를 거칠 것.
      ★ 이게 안 맞으면 답이 조용히 틀린다. 자가검사 1번이 이걸 본다.

 2. 조건부 슬랙 (팀원 코드에서 가져옴)
      여유가 충분한 은행에는 여유분 스위치를 아예 안 단다.
      실측: 은행3/결제3 -> 11큐빗(옛날) 이 3큐빗(지금) 으로.

 3. 유동성을 두 가지로 따로 잰다
      QUBO 안  : 순유출의 제곱 합  = "상계 불균형"
                 (QUBO는 곱셈·덧셈만 알아들어서 이 형태만 들어간다)
      채점할 때 : 순유출 중 양수만 합 = "실제 유동성 사용량"
                 (돈을 받기만 한 은행은 유동성을 안 쓴다. 진짜 지표)
      둘의 격차 자체가 "QUBO로 바꾸는 대가"라서 측정 대상이다.

 4. 정답지를 빠르게 구한다
      여유분 스위치는 결제 결정이 정해지면 자동으로 정해진다.
      (벌점이 (잔고-여유분)의 제곱이라 여유분=잔고일 때 0)
      -> 결제 결정만 세면 된다. 결제 12건이면 4,096가지. 옛날보다 4천 배 빠름.

 5. 수선기에 "다시 켜기"를 붙였다
      팀원 수선기는 끄기만 해서, 껐다가 여유가 생겨도 그냥 뒀다.
      끈 뒤에 다시 켤 수 있는 걸 켜면 금액이 더 나온다.
================================================================
"""
import math
from itertools import product

import numpy as np

PENALTY = 20.0                       # 규칙 위반 벌점 (팀원 코드 값 유지)
OBJ_NAMES = ("unsettled", "imbalance", "liq_used", "delay")


# =============================================================
# PART 1. 비트 순서 - 제일 먼저 못 박는다
# =============================================================
# 약속: 큐빗 i 의 값 = (정수 >> i) & 1     (오른쪽부터 0번)
def bits_of(state, n):
    """정수 -> 비트 튜플. 큐빗 0이 맨 오른쪽 자리."""
    return tuple((state >> k) & 1 for k in range(n))


def state_of(bits):
    """비트 튜플 -> 정수. bits_of 의 정확한 반대."""
    s = 0
    for k, b in enumerate(bits):
        if b:
            s |= (1 << k)
    return s


def flip_bit_order(bits):
    """팀원 코드(왼쪽부터) <-> 이 파일(오른쪽부터) 변환.
       두 코드를 섞을 때 반드시 통과시킬 것."""
    return tuple(reversed(bits))


# =============================================================
# PART 2. 문제 만들기 (팀원 코드 그대로 + 조각내기용 정보 추가)
# =============================================================
class Instance:
    """payments: [(보내는은행, 받는은행, 금액, 지연가중), ...]
       balances: {은행: 가진 돈}"""

    def __init__(self, banks, payments, balances, core, meta=None):
        self.banks = banks
        self.payments = payments
        self.balances = balances
        self.core = core
        self.meta = meta or {}

    @property
    def amounts(self):
        return [p[2] for p in self.payments]

    @property
    def delays(self):
        return [p[3] for p in self.payments]

    def __repr__(self):
        return (f"Instance(은행 {len(self.banks)}, 결제 {len(self.payments)}, "
                f"{self.meta.get('mode', 'normal')})")


def gen_instance(n_banks=4, core_frac=0.5, seed=0, shock=None):
    """핵심-주변 구조의 결제망을 만든다.
       shock=None 이면 평시, dict 를 주면 장애 복구 직후.
       (팀원 코드 그대로. 실측 파라미터 출처 주석은 params 모듈로 뺄 예정)"""
    rng = np.random.default_rng(seed)
    banks = [f"B{i}" for i in range(n_banks)]
    n_core = max(1, round(n_banks * core_frac))
    core = set(banks[:n_core])
    P_CC, P_CP, P_PP = 0.85, 0.40, 0.10     # 핵심끼리 / 핵심-주변 / 주변끼리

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

    meta = {"mode": "normal", "seed": seed, "n_banks": n_banks}
    if shock:
        lf = shock.get("liquidity_factor", 0.5)
        bf = shock.get("backlog_frac", 0.4)
        bw = shock.get("backlog_weight", 3.0)
        balances = {bk: max(1, int(round(v * lf))) for bk, v in balances.items()}
        n_bl = max(1, round(len(payments) * bf))
        bl_idx = set(rng.choice(len(payments), size=min(n_bl, len(payments)),
                                replace=False).tolist())
        payments = [(a, b, amt, (bw if k in bl_idx else 1.0))
                    for k, (a, b, amt, _) in enumerate(payments)]
        meta.update(mode="shock", liquidity_factor=lf,
                    backlog=sorted(bl_idx), backlog_weight=bw)

    return Instance(banks, payments, balances, core, meta)


def bank_coeffs(inst, bank):
    """결제 k가 이 은행의 순유출에 주는 영향. 보내면 +, 받으면 -."""
    c = np.zeros(len(inst.payments))
    for k, (a, b, amt, _) in enumerate(inst.payments):
        if a == bank:
            c[k] += amt
        if b == bank:
            c[k] -= amt
    return c


def coeff_matrix(inst):
    """은행 × 결제 계수 행렬. 한 번 만들어 재사용 (속도)."""
    return np.array([bank_coeffs(inst, b) for b in inst.banks])


# =============================================================
# PART 3. 조건부 슬랙 (팀원 코드의 핵심 아이디어)
# =============================================================
def slack_weights(coeffs, rhs):
    """이 은행에 여유분 스위치가 몇 개 필요한가.
       최대로 내보내도 가진 돈을 안 넘으면 -> 아예 안 단다 (빈 목록).
       달아야 하면 1,2,4,... 로 쪼개되 마지막은 딱 필요한 만큼만."""
    lo = sum(min(0, c) for c in coeffs)      # 최대로 받았을 때
    hi = sum(max(0, c) for c in coeffs)      # 최대로 보냈을 때
    if hi <= rhs:
        return []                            # ★ 여기가 큐빗을 아끼는 지점
    U = int(rhs - lo)
    w, acc = [], 0
    while acc < U:
        wk = min(2 ** len(w), U - acc)
        w.append(int(wk))
        acc += wk
    return w


def slack_layout(inst):
    """은행별 여유분 스위치 배치. (은행, 계수, 무게목록, 변수번호, 표현상한)"""
    npay = len(inst.payments)
    n = npay
    specs = []
    for bank in inst.banks:
        c = bank_coeffs(inst, bank)
        sw = slack_weights(c, inst.balances[bank])
        if not sw:
            continue
        idxs = list(range(n, n + len(sw)))
        n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


# =============================================================
# PART 4. QUBO 만들기
# =============================================================
def build_qubo(inst, weights=(1.0, 0.0, 0.0), penalty=PENALTY):
    """다목적 가중합 QUBO.
       weights = (금액, 상계불균형, 지연)
       반환: Q(대칭행렬), const, npay, n, 배치정보

       ★ 유동성 항은 '상계 불균형'(순유출의 제곱)이다.
         진짜 유동성 사용량은 QUBO에 못 넣으므로 채점에서만 쓴다.
    """
    w_s, w_l, w_d = weights
    specs, npay, n = slack_layout(inst)
    amounts, delays = inst.amounts, inst.delays

    Q = np.zeros((n, n))
    const = 0.0

    for k in range(npay):                              # ① 금액: 많이 보낼수록 좋다
        Q[k, k] += w_s * (-amounts[k])
    for k in range(npay):                              # ③ 지연: 미룰수록 나쁘다
        Q[k, k] += w_d * (-delays[k])
    const += w_d * sum(delays)

    C = coeff_matrix(inst)                             # ② 상계 불균형
    if w_l != 0.0:
        M = C.T @ C                                    # sum_b (c_b . x)^2
        Q[:npay, :npay] += w_l * M

    for bank, c, sw, idxs, _ in specs:                 # 규칙 벌점
        a = np.zeros(n)
        a[:npay] = c
        for wk, idx in zip(sw, idxs):
            a[idx] = wk
        rhs = inst.balances[bank]
        Q += penalty * np.outer(a, a)
        Q[np.diag_indices(n)] -= penalty * 2 * rhs * a
        const += penalty * rhs ** 2

    return (Q + Q.T) / 2, const, npay, n, specs


def energy(Q, const, z):
    v = np.asarray(z, dtype=float)
    return float(v @ Q @ v + const)


def energies_batch(Q, const, X):
    """여러 비트열의 점수를 한 번에. 파이썬 반복문보다 훨씬 빠르다."""
    X = np.asarray(X, dtype=float)
    return const + np.einsum("si,ij,sj->s", X, Q, X)


def random_energy(Q, const):
    """아무렇게나 찍었을 때의 평균 점수. 채점의 0점 기준선.
       수식으로 정확히 나온다 (표본 추출 불필요)."""
    tr = float(np.trace(Q))
    return float(const + tr / 2.0 + (float(Q.sum()) - tr) / 4.0)


# =============================================================
# PART 5. 채점 - 유동성을 두 가지로 잰다
# =============================================================
def raw_objectives(inst, x):
    """결제 결정 x 를 진짜 잣대로 채점."""
    amounts, delays = inst.amounts, inst.delays
    xv = np.asarray(x[:len(amounts)], dtype=float)
    C = coeff_matrix(inst)
    net = C @ xv                                   # 은행별 순유출
    return dict(
        settle=float(np.dot(amounts, xv)),
        unsettled=float(sum(a for a, xi in zip(amounts, xv) if not xi)),
        imbalance=float(np.sum(net ** 2)),         # QUBO가 쓰는 대리 지표
        liq_used=float(np.sum(np.maximum(net, 0))),  # 진짜 유동성 사용량
        delay=float(sum(w for w, xi in zip(delays, xv) if not xi)),
        net=net,
    )


def feasible(inst, x):
    """모든 은행이 가진 돈 안에서 해결되는가."""
    C = coeff_matrix(inst)
    net = C @ np.asarray(x[:len(inst.payments)], dtype=float)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    return bool(np.all(net <= bal + 1e-9))


def total_violation(inst, x):
    """규칙을 얼마나 어겼나 (0이면 합법)."""
    C = coeff_matrix(inst)
    net = C @ np.asarray(x[:len(inst.payments)], dtype=float)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    return float(np.sum(np.maximum(net - bal, 0)))


# =============================================================
# PART 6. 정답지
# =============================================================
def exact_reference(inst, weights=(1.0, 0.0, 0.0), cap=22, penalty=PENALTY):
    """정답지. 결제 결정만 세고 여유분은 공식으로 정한다.
       결제가 cap 건을 넘으면 정확한 최저점은 포기하고 MILP 로 금액만 구한다.
       (대규모 합성 데이터는 고전 전용이므로 이 갈래를 탄다)"""
    Q, const, npay, n, specs = build_qubo(inst, weights, penalty=penalty)
    e_rand = random_energy(Q, const)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)

    if npay > cap:
        best = milp_best_settle(inst)
        return dict(best_settle=best, e_best=None, e_rand=e_rand,
                    n_qubits=n, npay=npay, exact=False,
                    note=f"결제 {npay}건 > {cap}건이라 MILP 로만 구함")

    amounts = np.array(inst.amounts, dtype=float)
    C = coeff_matrix(inst)
    idx = np.arange(2 ** npay, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(npay)) & 1).astype(float)   # 비트 약속 적용

    net = X @ C.T                                   # (조합수, 은행수)
    ok = np.all(net <= bal[None, :] + 1e-9, axis=1)
    settled = X @ amounts

    # 목적항 (가중합)
    w_s, w_l, w_d = weights
    delays = np.array(inst.delays, dtype=float)
    obj = (w_s * (-settled)
           + w_l * np.sum(net ** 2, axis=1)
           + w_d * (delays.sum() - X @ delays))

    # 여유분은 잔고를 그대로 적는 게 최선. 표현 범위를 벗어나면 잘라 쓴다.
    pen = np.zeros(len(idx))
    for bi, bank in enumerate(inst.banks):
        spec = next((s for s in specs if s[0] == bank), None)
        if spec is None:
            continue                                 # 슬랙 없는 은행 = 항상 만족
        U = spec[4]
        want = bal[bi] - net[:, bi]                  # 필요한 여유분
        s_opt = np.clip(want, 0, U)
        pen += penalty * (want - s_opt) ** 2
    E = obj + pen

    best_settle = float(settled[ok].max()) if ok.any() else 0.0
    return dict(best_settle=best_settle, e_best=float(E.min()), e_rand=e_rand,
                n_qubits=n, npay=npay, exact=True,
                best_x=tuple(int(v) for v in X[int(np.argmin(E))]),
                n_feasible=int(ok.sum()))


def brute_truth_full(inst, weights=(1.0, 0.0, 0.0), cap=18):
    """느리지만 확실한 전수탐색 (여유분까지 전부). 자가검사 대조용."""
    Q, const, npay, n, _ = build_qubo(inst, weights)
    if n > cap:
        raise ValueError(f"{n}큐빗은 전수탐색 상한({cap}) 초과")
    idx = np.arange(2 ** n, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
    E = energies_batch(Q, const, X)
    k = int(np.argmin(E))
    return tuple(int(v) for v in X[k][:npay]), float(E[k])


def milp_best_settle(inst):
    """정확 솔버(HiGHS)로 최대 결제 금액. scipy 안에 들어 있어 설치 불필요.
       정답지 교차 확인 + 대규모 인스턴스 담당."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:
        return None
    npay = len(inst.payments)
    if npay == 0:
        return 0.0
    c = -np.array(inst.amounts, dtype=float)
    A = coeff_matrix(inst)
    ub = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    res = milp(c=c, constraints=LinearConstraint(A, -np.inf, ub),
               integrality=np.ones(npay), bounds=Bounds(0, 1))
    return float(-res.fun) if res.success else None


# =============================================================
# PART 7. 수선기 - 끄기 + 다시 켜기
# =============================================================
def repair(inst, x, re_on=True):
    """규칙 어긴 답을 고친다.
       1단계 끄기 : 위반이 가장 많이 줄고 손해가 가장 적은 결제를 하나씩 끈다.
                   전부 끄면 반드시 합법이 되므로 무한루프가 없다.
       2단계 켜기 : 합법이 된 뒤, 다시 켜도 합법인 결제를 금액 큰 순으로 켠다.
                   ★ 팀원 코드에 없던 부분. 껐다가 여유가 생긴 걸 되살린다."""
    v = list(x[:len(inst.payments)])
    amounts = inst.amounts
    before = sum(a for a, xi in zip(amounts, v) if xi)
    off_cnt = on_cnt = 0

    for _ in range(len(v) + 1):                    # 1단계
        if feasible(inst, v):
            break
        on = [k for k in range(len(v)) if v[k] == 1]
        if not on:
            break
        best_k, best_key = None, None
        for k in on:
            v[k] = 0
            key = (total_violation(inst, v), amounts[k])
            v[k] = 1
            if best_key is None or key < best_key:
                best_key, best_k = key, k
        v[best_k] = 0
        off_cnt += 1

    if re_on and feasible(inst, v):                # 2단계
        order = sorted((k for k in range(len(v)) if v[k] == 0),
                       key=lambda k: -amounts[k])
        for k in order:
            v[k] = 1
            if feasible(inst, v):
                on_cnt += 1
            else:
                v[k] = 0

    fixed = tuple(v)
    after = sum(a for a, xi in zip(amounts, fixed) if xi)
    return fixed, dict(repaired=(off_cnt > 0), turned_off=off_cnt,
                       turned_on=on_cnt, settle_before=before,
                       settle_after=after, feasible=feasible(inst, fixed))


# =============================================================
# PART 8. 이름표 뒤집기 (음수 결합 없애기)
# =============================================================
# ── QUBO 저장 방식이 두 가지라 변환기가 필요하다 ──────────────
# 대칭형(sym) : Q[i][j] = Q[j][i] = 계수의 <절반>.  v@Q@v 로 점수를 낸다.
#               팀원 코드와 build_qubo 가 이 방식.
# 위삼각형(up) : U[i][j] = 계수 <전체>, 아래쪽은 0.  뒤집기 계산이 이 방식.
#
# ★ 이 둘을 헷갈리면 2배가 틀어진다. 자가검사 3번이 실제로 잡아낸 버그.
#   비트 순서와 똑같은 종류의 "조용히 틀리는" 실수라 변환기를 못 박아 둔다.
def sym_to_upper(Q):
    """대칭형 -> 위삼각형 (계수를 전체로 복원)."""
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    U = np.zeros((n, n))
    np.fill_diagonal(U, np.diag(Q))
    iu = np.triu_indices(n, 1)
    U[iu] = Q[iu] + Q.T[iu]
    return U


def upper_to_sym(U):
    """위삼각형 -> 대칭형 (계수를 절반씩 나눠 담음)."""
    U = np.asarray(U, dtype=float)
    n = len(U)
    Q = np.zeros((n, n))
    np.fill_diagonal(Q, np.diag(U))
    iu = np.triu_indices(n, 1)
    Q[iu] = U[iu] / 2.0
    Q += np.triu(Q, 1).T
    return Q


def offdiag(U, eps=1e-9):
    """위삼각형에서 0이 아닌 결합 목록. 반드시 sym_to_upper 를 거친 것을 넣을 것."""
    U = np.asarray(U, dtype=float)
    n = len(U)
    return [(i, j, float(U[i][j])) for i in range(n)
            for j in range(i + 1, n) if abs(U[i][j]) > eps]


def neg_weight_ratio(Q):
    """음수 결합이 전체 무게에서 차지하는 비율. 개수보다 무게가 중요하다.
       (대칭형을 넣어도 되게 안에서 변환한다)"""
    e = offdiag(sym_to_upper(Q))
    if not e:
        return 0.0
    tot = sum(abs(w) for _, _, w in e)
    return sum(-w for _, _, w in e if w < 0) / tot if tot else 0.0


def check_balance(Q):
    """뒤집기만으로 음수를 전부 없앨 수 있는지 정확 판정.
       (음수 선으로 만든 고리마다 음수가 짝수 개여야 가능)
       부호만 보므로 저장 방식과 무관하지만, 일관성을 위해 변환해서 쓴다."""
    U = sym_to_upper(Q)
    n = len(U)
    parent = list(range(n))
    par = [0] * n

    def find(a):
        if parent[a] == a:
            return a, 0
        root, up = find(parent[a])
        par[a] ^= up
        parent[a] = root
        return root, par[a]

    for i, j, w in offdiag(U):
        req = 1 if w < 0 else 0
        ri, pi = find(i)
        rj, pj = find(j)
        if ri == rj:
            if (pi ^ pj) != req:
                return False, None
        else:
            parent[ri] = rj
            par[ri] = pi ^ pj ^ req
    return True, [i for i in range(n) if find(i)[1] == 1]


def apply_flips(Q, const, flips):
    """뒤집기를 실제 적용. 답이 정확히 보존되는 변환(근사 아님).

    안에서 위삼각형(전체 계수)으로 바꿔 계산하고 대칭형으로 돌려준다.
    x_i -> 1-x_i 를 넣고 전개한 것:
      대각 d*x        -> d - d*x
      결합 q*x_i*x_j  -> 한쪽만 뒤집으면  q*x_j - q*x_i*x_j
                        양쪽 다 뒤집으면  q - q*x_i - q*x_j + q*x_i*x_j
    """
    U = sym_to_upper(Q)
    n = len(U)
    F = set(flips)
    U2 = np.zeros((n, n))
    c2 = float(const)
    for i in range(n):
        d = U[i][i]
        if i in F:
            c2 += d
            U2[i][i] -= d
        else:
            U2[i][i] += d
    for i, j, q in offdiag(U):
        fi, fj = (i in F), (j in F)
        if not fi and not fj:
            U2[i][j] += q
        elif fi and fj:
            c2 += q
            U2[i][i] -= q
            U2[j][j] -= q
            U2[i][j] += q
        elif fi:
            U2[j][j] += q
            U2[i][j] -= q
        else:
            U2[i][i] += q
            U2[i][j] -= q
    return upper_to_sym(U2), c2


def decode_flips(bits, flips):
    """뒤집힌 말로 나온 답을 원래 말로 되돌린다.
       ★ 이걸 빼먹으면 정답이 '규칙 위반'으로 잘못 채점된다.
         2026-07-25 에 실제로 겪은 버그. 자가검사 4번이 이걸 본다."""
    F = set(flips)
    return tuple(b ^ (1 if i in F else 0) for i, b in enumerate(bits))


def flip_qubo(Q, const):
    """판정 -> 적용 -> 되돌리는 법까지 한 묶음으로."""
    ok, flips = check_balance(Q)
    if not ok:
        flips = _min_neg_flips(Q)
    Q2, c2 = apply_flips(Q, const, flips)
    return Q2, c2, dict(flips=flips, all_removed=ok,
                        before=neg_weight_ratio(Q), after=neg_weight_ratio(Q2),
                        decode=lambda b: decode_flips(b, flips))


def _min_neg_flips(Q, restarts=30, seed=0):
    """전부 못 없앨 때, 남는 음수 무게를 최소로 (국소 탐색, 최적 보장 없음)."""
    import random
    U = sym_to_upper(Q)
    edges = offdiag(U)
    n = len(U)
    rng = random.Random(seed)

    def cost(f):
        return sum(-( -w if (f[i] ^ f[j]) else w)
                   for i, j, w in edges
                   if (-w if (f[i] ^ f[j]) else w) < 0)

    best_f, best = None, None
    for r in range(restarts):
        f = [0] * n if r == 0 else [rng.randint(0, 1) for _ in range(n)]
        cur = cost(f)
        moved = True
        while moved:
            moved = False
            for v in rng.sample(range(n), n):
                f[v] ^= 1
                c = cost(f)
                if c < cur - 1e-12:
                    cur, moved = c, True
                else:
                    f[v] ^= 1
        if best is None or cur < best:
            best, best_f = cur, f[:]
    return [i for i in range(n) if best_f[i]]


def relax_qubo(Q, const, tries=12, seed=0):
    """느슨한 문제: 변수를 0~1 소수로 허용하고 최소화 (워름스타트의 밑그림).
       볼록이 아니라 지역해가 있어 여러 시작점 중 최고를 쓴다."""
    from scipy.optimize import minimize as _min
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    rng = np.random.default_rng(seed)
    S2 = Q + Q.T
    best_x, best_v = None, None
    for t in range(tries):
        x0 = np.full(n, 0.5) if t == 0 else rng.uniform(0, 1, n)
        r = _min(lambda x: const + x @ Q @ x, x0,
                 jac=lambda x: S2 @ x, method="L-BFGS-B",
                 bounds=[(0.0, 1.0)] * n)
        if best_v is None or r.fun < best_v:
            best_v, best_x = r.fun, r.x
    return np.clip(best_x, 0.0, 1.0)


SHOCK = dict(liquidity_factor=0.5, backlog_frac=0.4, backlog_weight=3.0)