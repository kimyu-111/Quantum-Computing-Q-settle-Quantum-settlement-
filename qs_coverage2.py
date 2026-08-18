"""
qs_coverage2 — 커버리지 스윕 (수정판)
================================================================
[v1의 결함 — 반드시 알고 갈 것]
  v1은 부분 문제를 CSV에서 새로 뽑았다. 원래 문제의 결제 중 일부를 고른
  것이 아니라 아예 다른 조각을 만든 것이다. 그래서 전체 문제에 되올릴 때
  없는 결제가 버려졌고("부분 최적 5.0 -> 전체에 올리니 2.0"), 커버리지
  축이 실제로는 커버리지가 아니었다.

  v2는 부분 문제를 <원래 문제의 결제 부분집합>으로 만든다.
  은행과 잔고는 원래 문제 것을 그대로 쓴다. 따라서
      부분에서 켠 결제 = 전체에서 켠 결제
  가 정확히 성립하고, 되올릴 때 손실이 0이어야 한다(코드가 검사한다).

[v1에서 배운 것 — v2에 반영]
  · 부분 문제도 난이도를 재야 한다. v1에서 세 솔버가 전 구간 부분최적률
    1.000 이 나와 아무것도 구분하지 못했다. 조각이 자명하게 쉬웠던 것이다.
  · 고전이 전체 문제를 직접 푼 결과를 표에 넣어야 한다. v1에서 그것이
    20.0(만점)이었는데, "부분은 양자로 나머지는 고전으로" 전략은 12.0
    이었다. 진짜 경쟁 상대는 어림법이 아니라 이쪽이다.
  · 시뮬레이션 시간은 큐빗당 2배로 는다(실측 2.01배). 22큐빗이 약 16분.
    24큐빗이면 1시간, 26큐빗이면 4시간이다. --max-qubits 를 지켜라.

[비교 구도]
  (1) 어림법(전체)          — 넘어야 할 최소선
  (2) 고전 담금질(전체)     — 진짜 경쟁 상대
  (3) 부분을 X로 풀고 채움  — X = 고전SA / 게이트QAOA / 아날로그QAA
  (3)이 (1)을 넘는지, 나아가 (2)에 얼마나 다가가는지를 본다.

[실행법]
  python3 qs_coverage2.py --quick
  python3 qs_coverage2.py
  python3 qs_coverage2.py --select random --seeds 8     # 조각 선택 바꿔보기
  python3 qs_coverage2.py --no-analog --max-qubits 20   # 빠르게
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
import qs_classical as CL

RESULT = "results/coverage2.json"


# =============================================================
# 1. 진짜 부분집합 인스턴스 만들기 (v2의 핵심 수정)
# =============================================================
def sub_instance(inst_full, idxs, tag=""):
    """원래 문제에서 결제 idxs 만 남긴 인스턴스.
       은행 목록과 잔고는 그대로 둔다 — 그래야 같은 규칙 아래에서 비교된다.

       ★ 은행을 줄이지 않는 이유: 잔고 제약이 달라지면 부분 문제의 답을
         전체에 올렸을 때 규칙을 어길 수 있다. 같은 잔고를 쓰면
         부분에서 가용한 답은 전체에서도 반드시 가용하다."""
    pays = [inst_full.payments[i] for i in sorted(idxs)]
    meta = dict(inst_full.meta)
    meta.update(sub_of=len(inst_full.payments), sub_tag=tag)
    return C.Instance(list(inst_full.banks), pays,
                      dict(inst_full.balances), inst_full.core, meta)


def pick_indices(inst_full, k, mode="value", seed=0):
    """어느 결제를 담을지 고른다. 고르는 방식이 결과를 바꾸므로 옵션으로 둔다.
       value  : 금액 큰 순 (실제 시스템의 우선순위와 가장 가까움)
       random : 무작위 (선택 편향 대조군)"""
    n = len(inst_full.payments)
    k = min(k, n)
    if mode == "random":
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(n, size=k, replace=False).tolist())
    return sorted(range(n), key=lambda i: -inst_full.amounts[i])[:k]


def qubits_of(inst):
    _specs, _npay, n = C.slack_layout(inst)
    return n


# =============================================================
# 2. 되올리기와 채움
# =============================================================
def lift(inst_full, idxs, bits_sub):
    """부분 문제의 답을 전체 변수로. 부분집합이므로 손실이 없어야 한다."""
    x = [0] * len(inst_full.payments)
    for pos, i in enumerate(sorted(idxs)):
        if pos < len(bits_sub) and bits_sub[pos]:
            x[i] = 1
    return tuple(x)


def greedy_fill(inst_full, x):
    """담기지 못한 결제를 큰 금액부터 켜 본다.
       ★ C.repair(반칙 고치기)와 다르다. 둘을 섞어 쓰면 '수선기가 만든 몫'과
         '채움이 만든 몫'이 뭉개진다."""
    x = list(x)
    if not C.feasible(inst_full, tuple(x)):
        x = list(C.repair(inst_full, tuple(x))[0])
    for k in sorted(range(len(x)), key=lambda k: -inst_full.amounts[k]):
        if x[k]:
            continue
        x[k] = 1
        if not C.feasible(inst_full, tuple(x)):
            x[k] = 0
    return tuple(x)


def settle(inst, x):
    return float(C.raw_objectives(inst, tuple(x))["settle"])


# =============================================================
# 3. 한 지점 측정
# =============================================================
def run_point(inst_full, opt_full, k, idxs, seeds, steps, shots,
              qaoa_budget, analog_max_q, use_analog):
    sub = sub_instance(inst_full, idxs, tag=f"k{k}")
    nq = qubits_of(sub)
    ref_sub = C.exact_reference(sub)
    opt_sub = float(ref_sub["best_settle"])

    # 부분 문제의 난이도 (v1에서 빠뜨렸던 검사)
    g_sub = settle(sub, CL.greedy(sub, "value")[0])
    hard_sub = 1 - (g_sub / opt_sub if opt_sub > 0 else 1.0)

    solvers = [("고전SA(대조군)",
                lambda sd: CL.sa_direct(sub, iters=20000, restarts=2,
                                        seed=sd)[0]),
               ("게이트QAOA",
                lambda sd: (G.solve_qaoa(sub, variant="워름0.10", seed=sd,
                                         budget=qaoa_budget, shots=shots,
                                         ref=ref_sub).get("best_bits") or []))]
    if use_analog and nq <= analog_max_q:
        solvers.append(("아날로그QAA",
                        lambda sd: (PQ.ideal_qaa(sub, seed=sd, steps=steps,
                                                 shots=shots, ref=ref_sub)
                                    .get("best_bits") or [])))

    rows, lift_loss = [], 0.0
    for name, fn in solvers:
        t0 = time.perf_counter()
        part, direct, filled = [], [], []
        for sd in seeds:
            bits = fn(sd)
            pv = settle(sub, bits[:len(sub.payments)])
            xf = lift(inst_full, idxs, bits)
            dv = settle(inst_full, xf)
            lift_loss = max(lift_loss, abs(pv - dv))     # 0이어야 정상
            part.append(pv)
            direct.append(dv)
            filled.append(settle(inst_full, greedy_fill(inst_full, xf)))
        rows.append(dict(
            k=len(idxs), qubits=nq, coverage=len(idxs) / len(inst_full.payments),
            solver=name, n_seeds=len(seeds),
            opt_sub=opt_sub, opt_full=opt_full, hardness_sub=hard_sub,
            part_median=float(np.median(part)),
            part_ratio=float(np.median(part)) / max(opt_sub, 1e-9),
            direct_median=float(np.median(direct)),
            direct_frac=float(np.median(direct)) / max(opt_full, 1e-9),
            filled_median=float(np.median(filled)),
            filled_frac=float(np.median(filled)) / max(opt_full, 1e-9),
            seconds=round(time.perf_counter() - t0, 1)))
    return rows, nq, opt_sub, hard_sub, lift_loss


# =============================================================
# 4. 실행
# =============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="합성데이터_은행거래_202606.csv")
    ap.add_argument("--npay-full", type=int, default=18)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--ks", type=int, nargs="+", default=None)
    ap.add_argument("--select", choices=["value", "random"], default="value")
    ap.add_argument("--select-seeds", type=int, nargs="+", default=[0],
                    help="조각 선택 시드. 여러 개 주면 각각 돌려 함께 보고한다. "
                         "예: --select random --select-seeds 0 1 2 3 4")
    ap.add_argument("--select-seed", type=int, default=0)   
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--qaoa-budget", type=int, default=60)
    ap.add_argument("--max-qubits", type=int, default=22)
    ap.add_argument("--analog-max-qubits", type=int, default=20)
    ap.add_argument("--no-analog", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    if a.quick:
        a.seeds, a.steps, a.npay_full = 3, 150, 14
        a.ks = a.ks or [4, 6, 8]

    print("=" * 88)
    print("커버리지 스윕 v2 — 원래 문제의 몇 %를 담아야 결과가 달라지는가")
    print("=" * 88)

    df = D.load_csv(a.csv)
    full = D.slice_instance(df, n_pay_target=a.npay_full, seed=0,
                            alpha=a.alpha, min_banks=5,
                            max_levels=a.levels, verbose=False)
    npay = len(full.payments)
    opt_full = float(C.milp_best_settle(full) or 0.0)
    gv = settle(full, CL.greedy(full, "value")[0])
    fv = settle(full, CL.greedy(full, "fifo")[0])
    t0 = time.perf_counter()
    sa_full = settle(full, CL.sa_direct(full, iters=40000, restarts=4,
                                        seed=0)[0])
    t_sa_full = time.perf_counter() - t0

    print(f"\n[원래 문제] 결제 {npay}건 / 은행 {len(full.banks)}개 / alpha={a.alpha}")
    print(f"  정확 최적            {opt_full:>7.1f}  (100.0%)")
    print(f"  고전 담금질(전체)    {sa_full:>7.1f}  ({sa_full/opt_full*100:>5.1f}%)"
          f"  {t_sa_full:.1f}초   <- 진짜 경쟁 상대")
    print(f"  어림법 큰것부터      {gv:>7.1f}  ({gv/opt_full*100:>5.1f}%)"
          f"          <- 최소선")
    print(f"  어림법 순서대로      {fv:>7.1f}  ({fv/opt_full*100:>5.1f}%)")
    hard = 1 - max(gv, fv) / max(opt_full, 1e-9)
    print(f"  난이도 {hard*100:.1f}%"
          + ("   ★ 낮다. --npay-full 을 바꿔라." if hard < 0.15 else ""))

    ks = a.ks or [4, 6, 8, 10, 12, 14, 16, npay]
    ks = sorted({min(k, npay) for k in ks})
    print(f"\n[설정] 시드 {a.seeds} / 걸음 {a.steps} / 샷 {a.shots} / "
          f"조각 선택 '{a.select}' / 큐빗 상한 {a.max_qubits}")
    print("       참고: 시뮬레이션 시간은 큐빗당 약 2배. 22큐빗이 약 16분.")

    print("\n" + "-" * 88)
    print(f"{'담긴':>5}{'커버':>6}{'큐빗':>6}{'부분난이도':>11}  {'솔버':<14}"
          f"{'부분최적률':>11}{'직접':>8}{'채움후':>8}{'채움후%':>9}{'초':>8}")
    print("-" * 88)

    all_rows, skipped, max_loss = [], [], 0.0
    seeds = tuple(range(a.seeds))
    sel_seeds = a.select_seeds if a.select == "random" else [0]
    if a.select == "value" and len(a.select_seeds) > 1:
        print("  [주의] --select value 는 결정론적이라 선택 시드가 무의미하다. "
              "1개만 돌린다.")

    for ss in sel_seeds:
        if len(sel_seeds) > 1:
            print(f"\n  --- 조각 선택 시드 {ss} ---")
        for k in ks:
            idxs = pick_indices(full, k, a.select, seed=a.select_seed)
            probe = qubits_of(sub_instance(full, idxs))
            if probe > a.max_qubits:
                print(f"{k:>5}{k/npay*100:>5.0f}%{probe:>6}   큐빗 상한 초과 — 건너뜀")
                if (k, probe) not in skipped:
                    skipped.append((k, probe))
                continue
            rows, nq, opt_sub, hs, loss = run_point(
                full, opt_full, k, idxs, seeds, a.steps, a.shots,
                a.qaoa_budget, a.analog_max_qubits, not a.no_analog)
            max_loss = max(max_loss, loss)
            for r in rows:
                r["select_seed"] = ss
            for i, r in enumerate(rows):
                head = (f"{r['k']:>5}{r['coverage']*100:>5.0f}%{r['qubits']:>6}"
                        f"{r['hardness_sub']*100:>10.1f}%" if i == 0
                        else " " * 28)
                print(f"{head}  {r['solver']:<14}{r['part_ratio']*100:>10.1f}%"
                      f"{r['direct_median']:>8.1f}{r['filled_median']:>8.1f}"
                      f"{r['filled_frac']*100:>8.1f}%{r['seconds']:>8.1f}")
            all_rows.extend(rows)

    # ---------- 검사 ----------
    print("\n" + "=" * 88)
    print(f"[무결성 검사] 되올릴 때 최대 손실 = {max_loss:.6f}  "
          f"({'통과 — 진짜 부분집합' if max_loss < 1e-6 else '★실패 — 부분집합이 아님'})")

    # ---------- 요약 ----------
    base = gv / max(opt_full, 1e-9)
    sa_frac = sa_full / max(opt_full, 1e-9)
    print(f"\n어림법 선 {base*100:.1f}%  /  고전 담금질(전체) {sa_frac*100:.1f}%\n")
    for solver in sorted({r["solver"] for r in all_rows}):
        sub = [r for r in all_rows if r["solver"] == solver]
        covs = sorted({r["coverage"] for r in sub})
        traj = []
        for cv in covs:
            m = [r["filled_frac"] for r in sub if r["coverage"] == cv]
            traj.append(f"{cv*100:.0f}%->{np.median(m)*100:.1f}%"
                        + (f"±{np.std(m)*100:.1f}" if len(m) > 1 else ""))
        print(f"  [{solver}]  " + "  ".join(traj))
        beat = [r for r in sorted(sub, key=lambda r: r["coverage"])
                if r["filled_frac"] > base + 1e-9]
        print(f"      어림법 돌파: " + (
            f"커버리지 {beat[0]['coverage']*100:.0f}% ({beat[0]['qubits']}큐빗), "
            f"해당 사례 {len(beat)}/{len(sub)}"
            if beat else "측정 범위 안에서 없음"))
        near = [r for r in sorted(sub, key=lambda r: r["coverage"])
                if r["filled_frac"] >= sa_frac - 1e-9]
        print(f"      고전 담금질 도달: " + (
            f"커버리지 {near[0]['coverage']*100:.0f}%" if near else "없음"))

    trivial = [r for r in all_rows if r["hardness_sub"] < 0.10]
    if trivial:
        print(f"\n  ★ 주의: 부분 난이도가 10% 미만인 지점이 "
              f"{len(set(r['k'] for r in trivial))}개 있다. 그 지점에서는")
        print("     세 솔버가 전부 최적을 찾으므로 방법 간 비교가 무의미하다.")
        print("     --select random 으로 바꿔 다시 재 볼 것.")

    if skipped:
        print(f"\n  건너뛴 지점: " + ", ".join(f"{k}건({q}큐빗)" for k, q in skipped))
        print("     시뮬레이션 한계이지 방법의 한계가 아니다. 기획서에 구분해 쓸 것.")

    os.makedirs("results", exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(dict(rows=all_rows, skipped=skipped, lift_loss=max_loss,
                       full=dict(npay=npay, nbank=len(full.banks), opt=opt_full,
                                 greedy_value=gv, greedy_fifo=fv,
                                 sa_full=sa_full, t_sa_full=t_sa_full,
                                 hardness=hard),
                       config=vars(a)), f, ensure_ascii=False, indent=1)
    print(f"\n저장: {RESULT}")


if __name__ == "__main__":
    main()