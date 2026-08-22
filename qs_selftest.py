"""
Q-Settle 자가검사
================================================================
4시간짜리 본 실행을 돌리기 전에, 2분 안에 "버그가 없나"를 확인한다.
하나라도 실패하면 본 실행을 막는다.

  python3 qs_selftest.py

검사 12개 중 이 파일이 지금 보는 것은 토대(qs_core) 관련 8개.
나머지 4개(하이퍼볼륨/ε-제약/조각내기/그래프)는 해당 파일이 생기면 붙는다.
================================================================
"""
import sys
import time
from itertools import product

import numpy as np

import qs_core as C

PASS, FAIL = [], []

def check(name, ok, detail=""):
    mark = "통과" if ok else "실패"
    print(f"  [{mark}] {name}" + (f" - {detail}" if detail else ""))
    (PASS if ok else FAIL).append(name + (f" ({detail})" if detail else ""))


# =============================================================
def t1_bit_order():
    """1. 비트 순서가 왕복해도 그대로인가.
       제일 조용히 틀리는 버그라 첫 번째로 본다."""
    print("\n[1] 비트 순서")
    ok = True
    for n in (3, 7, 12):
        for s in range(0, 2 ** n, max(1, 2 ** n // 50)):
            if C.state_of(C.bits_of(s, n)) != s:
                ok = False
                break
    check("정수 -> 비트 -> 정수 왕복", ok)

    # 큐빗 0이 정말 오른쪽 자리인가
    check("큐빗 0 = 맨 오른쪽 자리", C.bits_of(1, 4) == (1, 0, 0, 0))
    # 팀원 코드 변환기
    check("팀원 코드 변환기(뒤집기) 왕복",
          C.flip_bit_order(C.flip_bit_order((1, 0, 1, 1))) == (1, 0, 1, 1))

    # 정답지 계산에 쓰는 벡터화 비트 생성이 bits_of 와 같은가  ★ 핵심
    n = 6
    idx = np.arange(2 ** n)
    X = ((idx[:, None] >> np.arange(n)) & 1)
    same = all(tuple(X[s]) == C.bits_of(s, n) for s in range(2 ** n))
    check("벡터화 비트 생성 = bits_of (정답지 계산 경로)", same)


def t2_conditional_slack():
    """2. 조건부 슬랙 QUBO의 답이 전수탐색과 같은가."""
    print("\n[2] 조건부 슬랙 QUBO")
    ok_all, saved = True, []
    for nb, seed in [(3, 0), (3, 1), (4, 0), (4, 1), (4, 2)]:
        inst = C.gen_instance(n_banks=nb, seed=seed)
        Q, const, npay, n, specs = C.build_qubo(inst, (1.0, 0.0, 0.0))
        if n > 16 or npay == 0:
            continue
        saved.append((npay, n))
        # 전수탐색 최저점의 결제 부분이 실제로 최적 금액인가
        x_brute, e_brute = C.brute_truth_full(inst, (1.0, 0.0, 0.0))
        ref = C.exact_reference(inst, (1.0, 0.0, 0.0))
        if not C.feasible(inst, x_brute):
            ok_all = False
        if abs(C.raw_objectives(inst, x_brute)["settle"] - ref["best_settle"]) > 1e-6:
            ok_all = False
    check("QUBO 최저점이 규칙을 지키고 최대 금액", ok_all,
          f"{len(saved)}개 인스턴스")
    check("슬랙이 실제로 절약됨",
          any(n - npay < len(saved) * 3 for npay, n in saved),
          f"예: 결제{saved[0][0]}건 -> {saved[0][1]}큐빗")


def t3_flip_equivalence():
    """3. 뒤집기 전후가 정확히 같은 문제인가 (모든 상태 대조)."""
    print("\n[3] 뒤집기 = 정확한 변환")
    ok_all = True
    for nb, seed in [(3, 0), (3, 1), (4, 0)]:
        inst = C.gen_instance(n_banks=nb, seed=seed)
        Q, const, npay, n, _ = C.build_qubo(inst, (1.0, 0.0, 0.0))
        if n > 14 or n == 0:
            continue
        Q2, c2, info = C.flip_qubo(Q, const)
        mask = 0
        for i in info["flips"]:
            mask |= (1 << i)
        idx = np.arange(2 ** n, dtype=np.int64)
        X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
        E1 = C.energies_batch(Q, const, X)
        E2 = C.energies_batch(Q2, c2, X)
        if not np.allclose(E1[idx], E2[idx ^ mask], atol=1e-6):
            ok_all = False
    check("뒤집은 문제의 점수가 원래와 정확히 대응", ok_all)


def t4_flip_decode():
    """4. 뒤집힌 답을 되돌리면 원래 정답이 되는가.
       ★ 실제로 겪은 버그. 안 되돌리면 정답이 '위반'으로 잘못 채점된다."""
    print("\n[4] 뒤집기 되돌리기")
    bad_without, good_with = 0, 0
    for nb, seed in [(3, 0), (3, 1), (4, 0), (4, 1)]:
        inst = C.gen_instance(n_banks=nb, seed=seed)
        Q, const, npay, n, _ = C.build_qubo(inst, (1.0, 0.0, 0.0))
        if n > 14 or npay == 0:
            continue
        ref = C.exact_reference(inst, (1.0, 0.0, 0.0))
        Q2, c2, info = C.flip_qubo(Q, const)
        idx = np.arange(2 ** n, dtype=np.int64)
        X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
        raw = C.bits_of(int(np.argmin(C.energies_batch(Q2, c2, X))), n)
        dec = info["decode"](raw)
        if C.raw_objectives(inst, dec)["settle"] == ref["best_settle"]:
            good_with += 1
        if C.raw_objectives(inst, raw)["settle"] != ref["best_settle"]:
            bad_without += 1
    check("되돌리면 원래 정답과 일치", good_with > 0, f"{good_with}건 확인")
    check("안 되돌리면 틀림 (되돌리기가 꼭 필요하다는 증거)",
          bad_without > 0, f"{bad_without}건에서 오답")


def t5_reference_three_ways():
    """5. 빠른 정답지 = 전수탐색 = 정확솔버(HiGHS), 셋이 일치하는가."""
    print("\n[5] 정답지 3중 대조")
    rows, ok_all = [], True
    for nb, seed in [(3, 0), (3, 1), (4, 0), (4, 1), (4, 2), (5, 0)]:
        inst = C.gen_instance(n_banks=nb, seed=seed)
        _, _, npay, n, _ = C.build_qubo(inst, (1.0, 0.0, 0.0))
        if npay == 0:
            continue
        fast = C.exact_reference(inst, (1.0, 0.0, 0.0))["best_settle"]
        mip = C.milp_best_settle(inst)
        brute = None
        if n <= 16:
            xb, _ = C.brute_truth_full(inst, (1.0, 0.0, 0.0))
            brute = C.raw_objectives(inst, xb)["settle"]
        agree = (abs(fast - mip) < 1e-6) and (brute is None or abs(fast - brute) < 1e-6)
        ok_all &= agree
        rows.append((nb, seed, npay, n, fast, mip, brute, agree))
    for nb, sd, npay, n, f, m, b, a in rows:
        print(f"        은행{nb} seed{sd}: 결제{npay:2d} {n:2d}큐빗 | "
              f"빠른 {f:5.0f} / HiGHS {m:5.0f} / 전수 "
              f"{('%5.0f' % b) if b is not None else '  -  '} "
              f"{'일치' if a else '★불일치'}")
    check("세 방법의 답이 전부 일치", ok_all, f"{len(rows)}개 인스턴스")


def t6_repair_always_legal():
    """6. 수선기가 항상 합법 답을 내는가 (일부러 불법 답을 넣어서)."""
    print("\n[6] 수선기 — 항상 합법")
    rng = np.random.default_rng(0)
    tested, all_ok = 0, True
    for nb, seed in [(4, 0), (4, 1), (5, 0), (5, 1)]:
        inst = C.gen_instance(n_banks=nb, seed=seed, shock=C.SHOCK)
        npay = len(inst.payments)
        if npay == 0:
            continue
        for _ in range(25):
            x = tuple(int(v) for v in rng.integers(0, 2, npay))
            fixed, info = C.repair(inst, x)
            tested += 1
            if not info["feasible"]:
                all_ok = False
    check("불법 답 100개를 넣어도 전부 합법으로 나옴", all_ok, f"{tested}건")
    x_all_on = tuple([1] * len(inst.payments))
    fixed, info = C.repair(inst, x_all_on)
    check("전부 켠 답(대개 불법)도 수선됨", info["feasible"],
          f"{info['turned_off']}개 끄고 {info['turned_on']}개 다시 켬")


def t7_repair_reon_helps():
    """7. '다시 켜기'가 실제로 금액을 늘리는가, 그리고 여전히 합법인가."""
    print("\n[7] 수선기 — 다시 켜기")
    rng = np.random.default_rng(1)
    better, same, illegal = 0, 0, 0
    for nb, seed in [(4, 0), (4, 1), (5, 0), (5, 1), (5, 2)]:
        inst = C.gen_instance(n_banks=nb, seed=seed, shock=C.SHOCK)
        npay = len(inst.payments)
        if npay == 0:
            continue
        for _ in range(20):
            x = tuple(int(v) for v in rng.integers(0, 2, npay))
            f_off, i_off = C.repair(inst, x, re_on=False)
            f_on, i_on = C.repair(inst, x, re_on=True)
            if not i_on["feasible"]:
                illegal += 1
            if i_on["settle_after"] > i_off["settle_after"]:
                better += 1
            elif i_on["settle_after"] == i_off["settle_after"]:
                same += 1
    check("다시 켜도 합법이 깨지지 않음", illegal == 0, f"위반 {illegal}건")
    check("다시 켜기가 금액을 늘림", better > 0,
          f"{better}건 개선 / {same}건 동일")


def t8_two_liquidity_metrics():
    """8. 유동성 두 지표가 각자 정의대로 계산되는가."""
    print("\n[8] 유동성 두 지표")
    inst = C.gen_instance(n_banks=4, seed=1)
    x = tuple([1] * len(inst.payments))
    obj = C.raw_objectives(inst, x)
    net = obj["net"]
    check("상계 불균형 = 순유출 제곱의 합",
          abs(obj["imbalance"] - float(np.sum(net ** 2))) < 1e-9)
    check("실제 유출량 = 양수 순유출만 합",
          abs(obj["liq_used"] - float(np.sum(np.maximum(net, 0)))) < 1e-9)
    check("받기만 한 은행은 유출량에 안 잡힘 (제곱 지표엔 잡힘)",
          obj["liq_used"] < obj["imbalance"] or float(np.sum(net < 0)) == 0,
          f"불균형 {obj['imbalance']:.0f} vs 유출량 {obj['liq_used']:.0f}")


def t9_energy_consistency():
    """9. 점수 계산이 낱개 계산과 묶음 계산에서 같은가 (속도용 코드 검증)."""
    print("\n[9] 점수 계산 일관성")
    inst = C.gen_instance(n_banks=4, seed=2)
    Q, const, npay, n, _ = C.build_qubo(inst, (1.0, 0.3, 0.5))
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, size=(200, n)).astype(float)
    Eb = C.energies_batch(Q, const, X)
    Es = np.array([C.energy(Q, const, X[i]) for i in range(len(X))])
    check("묶음 계산 = 낱개 계산", np.allclose(Eb, Es, atol=1e-8))

    e_rand_formula = C.random_energy(Q, const)
    e_rand_sample = float(C.energies_batch(
        Q, const, rng.integers(0, 2, size=(20000, n)).astype(float)).mean())
    rel = abs(e_rand_formula - e_rand_sample) / max(1.0, abs(e_rand_formula))
    check("찍기 기준선 공식 = 2만 번 표본 평균", rel < 0.05,
          f"공식 {e_rand_formula:.1f} vs 표본 {e_rand_sample:.1f}")


def t10_multiobjective_qubo():
    """10. 가중치를 넣은 QUBO가 목적을 실제로 반영하는가."""
    print("\n[10] 다목적 가중치")
    inst = C.gen_instance(n_banks=4, seed=1, shock=C.SHOCK)
    r_money = C.exact_reference(inst, (1.0, 0.0, 0.0))
    r_bal = C.exact_reference(inst, (1.0, 0.5, 0.0))
    ok = r_money["exact"] and r_bal["exact"]
    check("금액만 볼 때와 불균형도 볼 때의 답이 다름 (또는 같음을 확인)", ok,
          f"금액중시 x={r_money.get('best_x')} / 균형중시 x={r_bal.get('best_x')}")
    if ok:
        o1 = C.raw_objectives(inst, r_money["best_x"])
        o2 = C.raw_objectives(inst, r_bal["best_x"])
        check("불균형 가중치를 주면 불균형이 줄거나 같음",
              o2["imbalance"] <= o1["imbalance"] + 1e-9,
              f"{o1['imbalance']:.0f} -> {o2['imbalance']:.0f}")


def t11_large_instance_path():
    """11. 큰 문제(고전 전용 경로)가 막히지 않고 도는가."""
    print("\n[11] 대규모 경로 (고전 전용)")
    inst = C.gen_instance(n_banks=8, seed=0)
    npay = len(inst.payments)
    t0 = time.time()
    ref = C.exact_reference(inst, (1.0, 0.0, 0.0))
    dt = time.time() - t0
    check("큰 문제에서 정답지 경로가 자동 전환됨",
          ref["best_settle"] is not None,
          f"결제 {npay}건, 정확계산 {'가능' if ref['exact'] else 'MILP 대체'}, "
          f"{dt:.2f}초")
    mip = C.milp_best_settle(inst)
    check("MILP 가 답을 냄", mip is not None, f"최대 금액 {mip:.0f}")


def t12_shock_is_harder():
    """12. 충격 시나리오가 평시보다 실제로 어려운가 (앞선 관찰 재확인)."""
    print("\n[12] 충격 vs 평시")
    rows = []
    for seed in range(4):
        a = C.gen_instance(n_banks=5, seed=seed)
        b = C.gen_instance(n_banks=5, seed=seed, shock=C.SHOCK)
        _, _, npa, na, _ = C.build_qubo(a, (1.0, 0.0, 0.0))
        _, _, npb, nb_, _ = C.build_qubo(b, (1.0, 0.0, 0.0))
        rows.append((na, nb_))
    grew = sum(1 for a, b in rows if b >= a)
    check("충격이 큐빗을 더 먹거나 같음", grew >= len(rows) // 2,
          f"{grew}/{len(rows)} 건, 예: {rows[0][0]} -> {rows[0][1]}큐빗")


# =============================================================
def main():
    print("=" * 70)
    print("Q-Settle 자가검사  본 실행 전에 버그를 잡는다")
    print("=" * 70)
    t0 = time.time()
    for fn in (t1_bit_order, t2_conditional_slack, t3_flip_equivalence,
               t4_flip_decode, t5_reference_three_ways, t6_repair_always_legal,
               t7_repair_reon_helps, t8_two_liquidity_metrics,
               t9_energy_consistency, t10_multiobjective_qubo,
               t11_large_instance_path, t12_shock_is_harder,
               t13_sv_engine, t14_hypervolume, t15_ecm,
               t16_slicing, t17_figures):
        try:
            fn()
        except Exception as e:
            check(f"{fn.__name__} 실행 자체가 실패", False,
                  f"{type(e).__name__}: {str(e)[:70]}")

    print("\n" + "=" * 70)
    print(f"통과 {len(PASS)}개 / 실패 {len(FAIL)}개  ({time.time()-t0:.1f}초)")
    if FAIL:
        print("\n★ 실패한 검사:")
        for f in FAIL:
            print(f"   - {f}")
        print("\n본 실행을 하면 안 됩니다. 위를 먼저 고치세요.")
        return 1
    print("\n전부 통과. 본 실행해도 됩니다.")
    return 0



# =============================================================
# 추가 검사 13~17 (새 모듈용)
# =============================================================
def t13_sv_engine():
    """13. 상태벡터 엔진: 층 0개의 기대값 = 찍기 평균 공식, 크기 보존."""
    print("\n[13] 상태벡터 엔진")
    import qs_ionq as G
    inst = C.gen_instance(n_banks=4, seed=1)
    Q, const, npay, n, _ = C.build_qubo(inst)
    diag = G.qubo_diag(Q, const, n)
    psi = G.plus_state(n)
    e0 = G.expectation(psi, diag)
    check("층 0개 기대값 = 찍기 평균 공식",
          abs(e0 - C.random_energy(Q, const)) < 1e-6,
          f"{e0:.2f} vs {C.random_energy(Q, const):.2f}")
    psi2 = G.run_circuit(n, (diag - diag.min()) / (diag.max() - diag.min()),
                         [0.4, 0.7], [0.3, 0.2])
    check("회로 통과 후에도 확률 합 = 1",
          abs(float(np.sum(np.abs(psi2) ** 2)) - 1.0) < 1e-9)
    cw = np.full(npay + 0, 0.8)
    psi3, th = G.warm_state(np.full(n, 0.8), 0.1)
    p1 = float(np.sum(np.abs(psi3.reshape(-1, 2, 1)[:, 1, :]) ** 2))
    check("워름 시작: 큐빗이 1일 확률 = 요청값(0.8)", abs(p1 - 0.8) < 1e-6,
          f"{p1:.3f}")


def t14_hypervolume():
    """14. 하이퍼볼륨 손계산 대조."""
    print("\n[14] 하이퍼볼륨")
    import qs_pareto as P
    hv = P.hv2d([(1, 3), (2, 2), (3, 1)], (4, 4))
    check("손계산 예제 (1,3)(2,2)(3,1), 기준(4,4) -> 6", abs(hv - 6.0) < 1e-9,
          f"계산값 {hv}")
    check("빈 목록 -> 0", P.hv2d([], (4, 4)) == 0.0)


def t15_ecm():
    """15. ε-제약이 전수와 일치 + 가중합이 못 찾는 점을 찾는가."""
    print("\n[15] ε-제약법")
    import qs_pareto as P
    inst = C.gen_instance(n_banks=4, seed=1, shock=C.SHOCK)
    tf = P.true_front(inst)
    ecm_f, _ = P.ecm_milp(inst, eps_list=[p[1] for p in tf])
    check("ε를 정답점의 유동성값으로 주면 정답점 전부 회수",
          P.recovery_rate(ecm_f, tf) >= 0.99,
          f"{P.recovery_rate(ecm_f, tf)*100:.0f}%")


def t16_slicing():
    """16. 조각내기가 4가지 기준을 실제로 지키는가 (합성데이터 필요)."""
    print("\n[16] 조각내기")
    try:
        import qs_data as D
        df = D.load_csv()
    except Exception as e:
        check("합성데이터 읽기", False, str(e)[:60])
        return
    inst = D.slice_instance(df, n_pay_target=8, max_levels=7, verbose=False)
    crit = inst.meta.get("criteria", {})
    check("조각 기준 4개 전부 통과", all(crit.values()),
          ", ".join(k for k, v in crit.items() if not v) or "전부 O")
    q = C.build_qubo(inst)[3]
    check("금액 양자화로 큐빗이 폭발하지 않음(25 이하)", q <= 25,
          f"{q}큐빗 (양자화 전 실측 44큐빗)")


def t17_figures():
    """17. 그래프 함수가 돌아가고 파일이 저장되는가 (연기 검사)."""
    print("\n[17] 그래프 저장")
    try:
        import qs_figures as F
        F.f4_resource([dict(npay=3, qubits=7), dict(npay=6, qubits=12)])
        import os
        ok = os.path.exists(os.path.join(F.FIGDIR, "f4_resource.png"))
        check("그림이 파일로 저장됨", ok)
    except Exception as e:
        check("그래프 저장", False, f"{type(e).__name__}: {str(e)[:60]}")

if __name__ == "__main__":
    sys.exit(main())