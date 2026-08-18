"""
qs_shock — 장애 복구 직후 인스턴스 만들기 (qs_data 보조 모듈)
================================================================
왜 필요한가
  qs_data.df_to_instance 는 잔고를 이렇게 정한다:
      balances = max(1, round(alpha * out_sum))      # out_sum = 양자화된 금액의 합
  양자용으로 max_levels 양자화를 걸면 out_sum 이 한 자리 수가 되고,
  alpha 를 곱하면 0 으로 반올림되어 max(1, ...) 바닥값에 걸린다.
  실측: max_levels=4 에서 alpha 를 0.25 -> 0.05 로 낮춰도
        잔고가 [1,1,1,1,2] -> [1,1,1,1,1] 로만 변하고 최적해는 그대로.
  즉 "유동성 제약"이 양자 인코딩 과정에서 사라진다.

무엇을 바꾸는가
  1. 잔고를 금액과 "같은 격자(unit)"로 양자화한다 (원화 기준 누적 후 나눗셈)
  2. 바닥값 max(1,...) 를 제거한다 (잔고 0 = 받기 전엔 못 보냄 = 장애 상황)
  3. 시간창을 지정해 장애 구간 대기 물량만 뽑는다
  4. 대기 물량에 지연 가중치를 준다 (qs_core.SHOCK 규칙과 동일)

★ 4번은 build_qubo 의 w_d 가 0 이면 아무 효과가 없다.
  장애 인스턴스는 반드시 weights=(w_s, w_l, w_d) 에서 w_d > 0 으로 돌릴 것.
================================================================
"""
from collections import defaultdict

import numpy as np

import qs_core as C

SHOCK_DEFAULT = dict(liquidity_factor=1.0, backlog_frac=0.4, backlog_weight=3.0)


def outage_window(df, start="10:00", end="13:00", day=None):
    """장애 구간에 밀린 결제만 남긴다."""
    day = day or sorted(df["date"].unique())[0]
    d = df[df["date"] == day].copy()
    hm = d["Time"].dt.strftime("%H:%M")
    return d[(hm >= start) & (hm < end)]


def make_shock_instance(df_part, alpha=0.25, max_levels=8,
                        liquidity_factor=1.0, backlog_frac=0.4,
                        backlog_weight=3.0, seed=0, name="shock"):
    """장애 인스턴스 생성. 잔고를 금액과 같은 격자로 양자화하고 바닥값을 없앤다."""
    unit = float(df_part["Amount_KRW"].max()) / max_levels

    pays, out_raw = [], defaultdict(float)
    for _, r in df_part.iterrows():
        a = max(1, int(round(r["Amount_KRW"] / unit)))
        pays.append((r["Sender"], r["Receiver"], a, 1.0))
        out_raw[r["Sender"]] += r["Amount_KRW"]        # 원화 기준으로 누적

    banks = sorted(set(df_part["Sender"]) | set(df_part["Receiver"]))
    eff = alpha * liquidity_factor
    balances = {b: max(0, int(round(eff * out_raw.get(b, 0.0) / unit)))
                for b in banks}                        # 바닥값 0

    backlog = []
    if backlog_frac > 0:
        rng = np.random.default_rng(seed)
        n_bl = max(1, round(len(pays) * backlog_frac))
        backlog = sorted(rng.choice(len(pays), size=min(n_bl, len(pays)),
                                    replace=False).tolist())
        bl = set(backlog)
        pays = [(a, b, amt, (backlog_weight if k in bl else 1.0))
                for k, (a, b, amt, _) in enumerate(pays)]

    core = set(df_part.loc[df_part.get("Is_Core_Sender", "N") == "Y", "Sender"]) \
        if "Is_Core_Sender" in df_part.columns else set()

    return C.Instance(banks, pays, balances, core,
                      meta=dict(mode="shock_csv", name=name, alpha=alpha,
                                max_levels=max_levels, unit=unit,
                                liquidity_factor=liquidity_factor,
                                backlog=backlog, backlog_weight=backlog_weight))


def audit(inst, weights=(1.0, 0.0, 0.5), verbose=True):
    """장애 인스턴스 자가검사.

    판정 기준 (넷 다 통과해야 '장애 인스턴스'):
      A. 실행가능 조합이 1개 초과   -> 아무것도 못 하는 상태가 아님
      B. 최적해가 1건 이상 성사     -> '아무것도 안 하기'가 최적이 아님
      C. 최적 성사 건수 > 단독 가능 건수
         -> 혼자서는 못 보내는 결제를 서로 물려서 풀어냄 = 교착 해소
            (이게 없으면 순서를 고민할 이유가 없다)
      D. 최적해가 실제로 규칙을 지킴
         -> qs_core 의 슬랙 구멍(잔고 0 은행이 제약을 안 받는 문제)에
            걸린 가짜 최적해를 걸러낸다. qs_fix 적용 시 항상 통과해야 정상.
    """
    try:                                   # 슬랙 구멍이 있으면 먼저 메운다
        import qs_fix
        qs_fix.apply(verbose=False)
    except ImportError:
        pass

    ref = C.exact_reference(inst, weights)
    npay = len(inst.payments)

    single = 0
    for k in range(npay):
        x = [0] * npay
        x[k] = 1
        if C.feasible(inst, x):
            single += 1

    k_opt = sum(ref["best_x"])
    viol = C.total_violation(inst, list(ref["best_x"]))
    A = ref["n_feasible"] > 1
    B = k_opt >= 1
    Cc = k_opt > single
    Dd = viol <= 1e-9

    out = dict(n_qubits=ref["n_qubits"], npay=npay, e_best=ref["e_best"],
               e_rand=ref["e_rand"], k_opt=k_opt, single_feasible=single,
               n_feasible=ref["n_feasible"], best_x=ref["best_x"],
               violation=viol,
               A_not_deadlocked=A, B_not_donothing=B, C_gridlock=Cc,
               D_valid=Dd, passed=bool(A and B and Cc and Dd))
    if verbose:
        print(f"  [자가검사] 결제 {npay}건 / 큐빗 {out['n_qubits']}")
        print(f"    {'O' if A else 'X'} A 실행가능 조합 {ref['n_feasible']}개 (>1 이어야 함)")
        print(f"    {'O' if B else 'X'} B 최적해 성사 {k_opt}건 (>=1 이어야 함)")
        print(f"    {'O' if Cc else 'X'} C 교착해소: 최적 {k_opt}건 > 단독가능 {single}건")
        print(f"    {'O' if Dd else 'X'} D 최적해가 규칙 준수 (위반량 {viol:.1f})")
        print(f"    => {'장애 인스턴스 적합' if out['passed'] else '★부적합 — alpha/max_levels 재조정'}")
    return out


def calibrate(df_part, weights=(1.0, 0.0, 0.5),
              levels=(4, 8, 16), alphas=(0.60, 0.45, 0.35, 0.25, 0.15),
              qubit_cap=None, verbose=True):
    """세 구간(평시 / 장애 / 과잉제약) 중 '장애'가 되는 설정을 찾아 준다."""
    rows = []
    for ml in levels:
        for a in alphas:
            inst = make_shock_instance(df_part, alpha=a, max_levels=ml)
            r = audit(inst, weights, verbose=False)
            if qubit_cap and r["n_qubits"] > qubit_cap:
                r["verdict"] = "큐빗 초과"
            elif not r["A_not_deadlocked"]:
                r["verdict"] = "과잉제약(아무것도 못함)"
            elif not r["B_not_donothing"]:
                r["verdict"] = "아무것도 안 하기가 최적"
            elif not r["C_gridlock"]:
                r["verdict"] = "평시(유동성 안 물림)"
            else:
                r["verdict"] = "★장애 인스턴스"
            r.update(max_levels=ml, alpha=a)
            rows.append(r)
    if verbose:
        print(f"{'ml':>4}{'alpha':>7}{'큐빗':>6}{'e_best':>9}{'최적':>5}"
              f"{'단독':>5}{'가능':>6}  판정")
        for r in rows:
            print(f"{r['max_levels']:>4}{r['alpha']:>7}{r['n_qubits']:>6}"
                  f"{r['e_best']:>9.2f}{r['k_opt']:>5}{r['single_feasible']:>5}"
                  f"{r['n_feasible']:>6}  {r['verdict']}")
    return rows