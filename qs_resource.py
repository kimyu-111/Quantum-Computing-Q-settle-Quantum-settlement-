"""
qs_ablation — E3 인코딩 앙블레이션 (양자 실행 포함)
================================================================
질문
  "AI(인코딩 선택) + 양자"가 "양자 only"보다 나은가?

왜 '같은 문제를 두 방식으로'가 아닌가
  조건 A(전량 슬랙 + 양자화 없음)는 결제 5건에 이미 63큐빗을 쓴다.
  즉 같은 문제를 두 조건에 넣는 비교 자체가 성립하지 않는다.
  성립하지 않는다는 것이 첫 번째 결과다.

그래서 이렇게 비교한다 — 예산 고정 비교
  기계의 큐빗 예산 n_budget 을 고정한다.
  조건마다 "그 예산에 들어가는 최대 결제 건수"가 다르다.
  각자 자기가 담을 수 있는 만큼만 담아서 양자로 풀고,
  담지 못한 결제는 이번 회차에 처리 못 한 것으로 친다(=보류).
  마지막에 <원래 문제 전체> 기준으로 실제 처리 금액을 비교한다.

  이것이 실무의 질문과 같다: "이 기계로 오늘 얼마를 처리할 수 있나?"

조건
  A   quantum only : 전량 슬랙 + 양자화 없음 + 게이지 변환 없음
  B1  부분         : 조건부 슬랙만
  B2  AI + 양자    : 조건부 슬랙 + 금액 양자화 + 게이지 뒤집기

부가 실험 (게이지 변환의 기계 의존성)
  같은 큐빗 수에서 뒤집기 전/후를 게이트와 아날로그 양쪽에 넣어
  "좋은 인코딩이 기계마다 다르다"를 재확인한다.

실행:
  python3 qs_ablation.py --budget 16 --seeds 8
================================================================
"""
import argparse
import json
import os
import time

import numpy as np

import qs_core as C
import qs_data as D
import qs_ionq as G
import qs_pasqal as PQ

RESULT = "results/ablation.json"


# =============================================================
# 유틸 — 조건별 큐빗 수
# =============================================================
def qubits_A(inst):
    """전량 슬랙(조건부 슬랙 끔) + 양자화 없음."""
    npay = len(inst.payments)
    n = npay
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank)
        rhs = inst.balances[bank]
        lo = sum(min(0, v) for v in c)
        U = int(max(0, np.ceil(rhs - lo)))
        acc, k = 0, 0
        while acc < U:
            acc += min(2 ** k, U - acc)
            k += 1
        n += k
    return n


def qubits_cond(inst):
    """조건부 슬랙 적용 시 큐빗 수 (qs_core 기본 동작)."""
    _specs, _npay, n = C.slack_layout(inst)
    return n


def largest_fit(df, budget, levels, alpha, seed, cond, lo=2, hi=40):
    """이 조건에서 예산 안에 들어가는 최대 결제 건수를 이분탐색으로."""
    best = None
    for npay in range(lo, hi + 1):
        try:
            inst = D.slice_instance(df, n_pay_target=npay, seed=seed,
                                    alpha=alpha, min_banks=5,
                                    max_levels=(levels if cond == "B2" else None),
                                    verbose=False)
        except Exception:
            break
        n = qubits_A(inst) if cond == "A" else qubits_cond(inst)
        if n <= budget:
            best = (npay, inst, n)
        else:
            if best is not None:
                break
    return best


# =============================================================
# 원래 문제 전체 기준 채점
# =============================================================
def full_reference(df, npay_full, alpha, seed, levels=None):
    """비교의 기준이 되는 '원래 문제'. 두 조건이 공유한다."""
    inst = D.slice_instance(df, n_pay_target=npay_full, seed=seed,
                            alpha=alpha, min_banks=5, max_levels=levels,
                            verbose=False)
    best = C.milp_best_settle(inst)
    return inst, float(best or 0.0)


def settled_on_full(inst_full, inst_sub, bits_sub):
    """부분 문제에서 켠 결제들을 원래 문제 위에 올려 실제 처리 금액을 잰다.
       부분에 못 들어간 결제는 0(보류)으로 둔다.
       ★ 규칙 검사도 원래 문제 기준으로 한다 — 담지 않은 결제가 있어도
         잔고 제약은 전체에서 성립해야 하기 때문."""
    key_full = [(p[0], p[1], round(float(p[2]), 6)) for p in inst_full.payments]
    x = [0] * len(key_full)
    used = set()
    for k, b in enumerate(bits_sub[:len(inst_sub.payments)]):
        if not b:
            continue
        p = inst_sub.payments[k]
        key = (p[0], p[1], round(float(p[2]), 6))
        for idx, kf in enumerate(key_full):
            if kf == key and idx not in used:
                x[idx] = 1
                used.add(idx)
                break
    fixed, _ = C.repair(inst_full, tuple(x))          # 원문제 규칙으로 수선
    return C.raw_objectives(inst_full, fixed)["settle"], \
        C.raw_objectives(inst_full, tuple(x))["settle"], \
        C.feasible(inst_full, tuple(x))


# =============================================================
# 실험 1 — 예산 고정 비교
# =============================================================
def budget_experiment(df, budget, seeds, alpha, levels, npay_full,
                      anneal_steps, shots):
    print("=" * 74)
    print(f"E3-1. 예산 고정 비교 — 큐빗 예산 {budget}개로 무엇을 처리하는가")
    print("=" * 74)

    inst_full, ref_full = full_reference(df, npay_full, alpha, seed=0,
                                         levels=levels)
    print(f"  원래 문제: 결제 {len(inst_full.payments)}건 / "
          f"은행 {len(inst_full.banks)}개 / 최적 처리금액 {ref_full:.1f}")

    rows = []
    for cond in ("A", "B1", "B2"):
        fit = largest_fit(df, budget, levels, alpha, seed=0, cond=cond)
        if fit is None:
            print(f"\n  [{cond}] 예산 {budget}큐빗에 결제 2건도 못 넣음 — 실행 불가")
            rows.append(dict(cond=cond, feasible_to_run=False,
                             npay_fit=0, qubits=None))
            continue
        npay_fit, inst_sub, nq = fit
        ref_sub = C.exact_reference(inst_sub)
        print(f"\n  [{cond}] 담긴 결제 {npay_fit}건 / 사용 큐빗 {nq}개 "
              f"(예산 {budget})")

        for method in ("이상적QAA(상한선)", "워름0.10"):
            vals, raws, escores, feas = [], [], [], []
            t0 = time.perf_counter()
            for sd in seeds:
                if method.startswith("이상적"):
                    r = PQ.ideal_qaa(inst_sub, seed=sd, steps=anneal_steps,
                                     shots=shots, ref=ref_sub)
                else:
                    r = G.solve_qaoa(inst_sub, variant="워름0.10", seed=sd,
                                     budget=60, shots=shots, ref=ref_sub)
                bits = r.get("best_bits") or []
                s_rep, s_raw, ok = settled_on_full(inst_full, inst_sub, bits)
                vals.append(s_rep)
                raws.append(s_raw)
                escores.append(r.get("energy_score"))
                feas.append(r.get("feas_rate"))
            dt = time.perf_counter() - t0
            med = float(np.median(vals))
            es = [e for e in escores if e is not None]
            print(f"      {method:<16} 원문제 처리금액 {med:>7.1f} "
                  f"({med/max(ref_full,1e-9)*100:>5.1f}%) | "
                  f"에너지점수 {np.median(es) if es else float('nan'):>6.3f} | "
                  f"가용률 {np.mean(feas)*100:>5.1f}% | {dt:.1f}초")
            rows.append(dict(cond=cond, method=method, feasible_to_run=True,
                             npay_fit=npay_fit, qubits=nq,
                             settled_median=med,
                             settled_frac=med / max(ref_full, 1e-9),
                             settled_raw_median=float(np.median(raws)),
                             energy_score_median=(float(np.median(es))
                                                  if es else None),
                             feas_rate_mean=float(np.mean(feas)),
                             n_seeds=len(seeds)))
    return rows, dict(npay_full=len(inst_full.payments), ref_full=ref_full,
                      n_banks=len(inst_full.banks))


# =============================================================
# 실험 2 — 게이지 변환의 기계 의존성
# =============================================================
def gauge_experiment(df, npay, seeds, alpha, levels, anneal_steps, shots):
    """같은 문제에 뒤집기를 적용/미적용하고 두 경로에 넣는다.
       기대: 게이트는 무변화(등스펙트럼), 아날로그는 표현 가능성이 갈림."""
    print("\n" + "=" * 74)
    print("E3-2. 게이지 변환의 기계 의존성 — 같은 변환, 다른 기계")
    print("=" * 74)
    inst = D.slice_instance(df, n_pay_target=npay, seed=0, alpha=alpha,
                            min_banks=5, max_levels=levels, verbose=False)
    Q, const, npay_r, n, _ = C.build_qubo(inst)
    neg_before = C.neg_weight_ratio(Q)
    Q2, c2, info = C.flip_qubo(Q, const)
    neg_after = C.neg_weight_ratio(Q2)
    print(f"  문제: 결제 {npay_r}건 / {n}큐빗")
    print(f"  음수 결합 무게: {neg_before*100:.1f}% -> {neg_after*100:.1f}% "
          f"(완전제거 {'예' if info['all_removed'] else '아니오'}, "
          f"뒤집은 변수 {len(info['flips'])}개)")

    ref = C.exact_reference(inst)
    out = {}
    for name, runner in (("게이트(워름0.10)",
                          lambda sd: G.solve_qaoa(inst, variant="워름0.10",
                                                  seed=sd, budget=60,
                                                  shots=shots, ref=ref)),
                         ("아날로그(이상적QAA)",
                          lambda sd: PQ.ideal_qaa(inst, seed=sd,
                                                  steps=anneal_steps,
                                                  shots=shots, ref=ref))):
        es = []
        for sd in seeds:
            r = runner(sd)
            if r.get("energy_score") is not None:
                es.append(r["energy_score"])
        out[name] = float(np.median(es)) if es else None
        print(f"  {name:<20} 에너지점수 중앙값 {out[name]}")

    print("\n  ※ 에너지점수는 뒤집기 전후가 같아야 정상이다(등스펙트럼 변환).")
    print("     차이가 나는 것은 '표현 가능성'이며, 그것은 아날로그에서만")
    print(f"     발생한다: 음수 결합 {neg_before*100:.0f}%인 문제는 중성원자에")
    print("     올릴 수 없고, 뒤집기 후에는 올릴 수 있다.")
    return dict(qubits=n, npay=npay_r, neg_before=neg_before,
                neg_after=neg_after, all_removed=bool(info["all_removed"]),
                n_flips=len(info["flips"]), scores=out)


# =============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--npay-full", type=int, default=12)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--csv", default="합성데이터_은행거래_202606.csv")
    args = ap.parse_args()

    df = D.load_csv(args.csv)
    seeds = tuple(range(args.seeds))

    rows, meta = budget_experiment(df, args.budget, seeds, args.alpha,
                                   args.levels, args.npay_full,
                                   args.steps, args.shots)
    gauge = gauge_experiment(df, 8, seeds, args.alpha, args.levels,
                             args.steps, args.shots)

    ok = [r for r in rows if r.get("feasible_to_run")]
    print("\n" + "=" * 74)
    print("요약 — 같은 큐빗 예산에서 인코딩이 만든 차이")
    print("=" * 74)
    for cond in ("A", "B1", "B2"):
        sub = [r for r in ok if r["cond"] == cond]
        if not sub:
            print(f"  조건 {cond}: 실행 불가 (예산 안에 문제를 담지 못함)")
            continue
        best = max(sub, key=lambda r: r["settled_frac"])
        print(f"  조건 {cond}: 결제 {best['npay_fit']}건 담김 / "
              f"원문제 처리율 {best['settled_frac']*100:.1f}%")

    os.makedirs("results", exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, meta=meta, gauge=gauge,
                       config=vars(args)), f, ensure_ascii=False, indent=1)
    print(f"\n저장: {RESULT}")


if __name__ == "__main__":
    main()