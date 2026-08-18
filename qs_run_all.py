"""
qs_run_all — 통합 실행기
================================================================
실행 1번으로 전부 나온다:

  python3 qs_run_all.py               본 실행 (팀 컴퓨터, 수 시간)
  python3 qs_run_all.py --quick       축소판 (10~20분, 동작 확인용)
  python3 qs_run_all.py --hours 8     시간 예산 지정
  python3 qs_run_all.py --force       처음부터 다시

단계 (각 단계가 끝날 때마다 results/ 에 저장 → 꺼져도 이어하기):
  0. 자가검사       버그 있으면 여기서 멈춤 (본 실행 보호)
  1. 데이터 검사    합성데이터 적합성 + 양자용 조각 만들기
  2. 고전 대규모    크기 곡선(정확솔버 시간 폭발) + 충격 품질저하
  3. 예선          변형 9종 × 시드 여러 개 (작은 문제) → 이긴 것 가리기
  4. 전이 관문      각도 재사용이 되는지 판정 ← 전체 일정을 가르는 지점
  5. 사다리        큰 문제로 올라가며 (전이 / 고전SA / 이상적QAA)
  6. 균형선        가중합 vs ε-제약 vs 정답, 하이퍼볼륨 채점
  7. Pasqal 진단   실기 벽 4개를 크기별 숫자로
  8. 그래프+보고서  그림 8개 + 실험보고서_자동생성.md
================================================================
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
sys.path.insert(0, _HERE)

import qs_core as C
import qs_data as D
import qs_ionq as G
import qs_pasqal as PQ
import qs_classical as CL
import qs_pareto as PA

RES = "results"
QAA_MAX_QUBITS = 22      # 이상적QAA 상한 (--qaa-max 로 변경)


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)


def load(name):
    p = f"{RES}/{name}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def banner(k, title):
    print(f"\n{'='*72}\n[{k}단계] {title}\n{'='*72}")


_SLICE_CACHE = {}


def mem_guard(n_qubits, headroom=0.75):
    """이 크기를 계산하면 메모리가 터지는지 미리 본다.
       점수표(8바이트) + 상태벡터(16바이트) = 상태당 24바이트."""
    need = (1 << n_qubits) * 24
    try:
        import psutil
        free = psutil.virtual_memory().available
    except ImportError:
        if sys.platform.startswith("win"):
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MS()
            st.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            free = int(st.ullAvailPhys)
        else:
            try:
                with open("/proc/meminfo") as f:
                    free = next(int(l.split()[1]) * 1024 for l in f
                                if l.startswith("MemAvailable:"))
            except Exception:
                free = 8 * 1024 ** 3
    ok = need <= free * headroom
    return ok, need / 1024 ** 3, free / 1024 ** 3


def estimate_stage5(df, ladder, a, seeds_lad, refine, qaa_cap=22):
    """사다리 비용을 실측으로 예측한다 (회로 1회를 재고 큐빗당 2배로 외삽).
       크기마다 시드 수와 이상적QAA 포함 여부를 정해 돌려준다."""
    import time as _t
    out = []
    base_q, base_t = None, None
    for tq in ladder:
        try:
            inst, q, _ = slice_for_qubits(df, tq, a.alpha)
        except Exception:
            continue
        if base_q is None:
            t0 = _t.perf_counter()
            G.solve_qaoa(inst, "기본", seed=0, budget=3, shots=128,
                         ref=C.exact_reference(inst))
            base_t = max(_t.perf_counter() - t0, 1e-4)
            base_q = q
        per = base_t * (2 ** (q - base_q))
        n_calls = seeds_lad * 2 * (1 + max(refine, 1) / 60.0)
        hrs = per * n_calls / 3600
        use_qaa = q <= qaa_cap
        if use_qaa:
            hrs += 2 * base_t * (2 ** (q - base_q)) * 1200 / 60 / 3600
        out.append((q, seeds_lad, use_qaa, hrs))
    return out


def instance_hardness(inst):
    """이 문제가 고전 어림법에게 얼마나 어려운가 (0=자명, 클수록 어렵다).
       = 1 - (큰것부터 어림법 금액 / 최적 금액)

    ★ 왜 재야 하나 (2026-07-26 발견)
      조각 10개 중 9개에서 '큰 것부터 켜기'가 이미 최적을 찾고 있었다.
      그런 문제에서 "양자가 최적을 찾았다"는 아무 의미가 없다.
      심사에서 "그냥 정렬하면 되는 문제 아닌가요?" 한 마디로 무너진다.
      그래서 조각을 고를 때 <어림법이 못 푸는 것>을 우선한다.
    """
    truth = C.milp_best_settle(inst)
    if not truth:
        return 0.0, 0.0
    g, _ = CL.greedy(inst, "value")
    gv = C.raw_objectives(inst, g)["settle"] / truth
    return float(1.0 - gv), float(truth)


def slice_for_qubits(df, target_q, alpha, min_banks=5, max_levels=7,
                     seed=0, want_hard=True, n_try=6):
    """목표 큐빗 수에 가까우면서 <어림법이 못 푸는> 조각을 찾는다.
       큐빗이 목표에서 너무 벗어나지 않는 선에서 난이도를 우선한다."""
    ck = (round(target_q), round(alpha, 4), min_banks, max_levels, seed,
          want_hard)
    if ck in _SLICE_CACHE:
        return _SLICE_CACHE[ck]

    cands = []
    for sd in range(seed, seed + (n_try if want_hard else 1)):
        for npy in range(3, 17):
            inst = D.slice_instance(df, n_pay_target=npy, alpha=alpha,
                                    min_banks=min_banks, max_levels=max_levels,
                                    seed=sd, verbose=False)
            q = C.build_qubo(inst)[3]
            if abs(q - target_q) > 3:
                if q > target_q + 6:
                    break
                continue
            hard, truth = instance_hardness(inst) if want_hard else (0.0, 1.0)
            if truth <= 0:
                continue
            cands.append((inst, q, npy, hard))
            if q > target_q + 6:
                break
    if not cands:                       # 난이도를 못 맞추면 크기만 맞춘다
        best = None
        for npy in range(3, 17):
            inst = D.slice_instance(df, n_pay_target=npy, alpha=alpha,
                                    min_banks=min_banks, max_levels=max_levels,
                                    seed=seed, verbose=False)
            q = C.build_qubo(inst)[3]
            if C.exact_reference(inst)["best_settle"] <= 0:
                continue
            if best is None or abs(q - target_q) < abs(best[1] - target_q):
                best = (inst, q, npy)
            if q > target_q + 6:
                break
        _SLICE_CACHE[ck] = best
        return best

    # 어려운 것 우선, 같으면 목표 큐빗에 가까운 것
    cands.sort(key=lambda t: (-t[3], abs(t[1] - target_q)))
    inst, q, npy, hard = cands[0]
    _SLICE_CACHE[ck] = (inst, q, npy)
    return inst, q, npy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--alpha", type=float, default=D.ALPHA_DEFAULT)
    ap.add_argument("--qaa-max", type=int, default=22,
                    help="이상적QAA를 돌릴 최대 큐빗 (걸음 고정이라 시간이 배로 뜀)")
    ap.add_argument("--max-qubits", type=int, default=24,
                    help="5단계 사다리 최대 큐빗 (26 이상은 시간 급증)")
    ap.add_argument("--qaa-cap", type=int, default=22,
                    help="이상적QAA 를 돌릴 최대 큐빗. 이보다 크면 건너뜀 "
                         "(이상적QAA 1회 = 회로 40회분이라 가장 비싸다)")
    ap.add_argument("--wall-ladder", type=str, default="",
                    help="벽 진단(7단계) 전용 사다리. 비우면 5단계와 동일. "
                         "예: 24,26,28,30,34,40 — 시뮬레이터를 안 써서 거의 공짜")
    a = ap.parse_args()
    t_all = time.time()
    Qk = a.quick
    global QAA_MAX_QUBITS
    QAA_MAX_QUBITS = a.qaa_max
    if a.force and os.path.isdir(RES):
        for f in os.listdir(RES):
            if f.endswith(".json"):
                os.remove(os.path.join(RES, f))

    # 설정 (축소판 / 본판)
    full_ladder = [7, 15, 18, 20, 22, 24, 26]
    ladder = ([7, 10, 12] if Qk
              else [q for q in full_ladder if q <= a.max_qubits])
    seeds1 = 6 if Qk else 30            # 예선 시드
    seeds_gate = 3 if Qk else 5
    seeds_lad = 2 if Qk else 8
    budget = 30 if Qk else 60
    grow_sizes = (50, 100, 200, 400) if Qk else (50, 100, 200, 400, 800, 1600, 3200)
    print(f"모드: {'축소판(QUICK)' if Qk else '본판'} / 시간예산 {a.hours}시간"
          f" / 사다리 {ladder} / 예선 시드 {seeds1}개")

    # ── 0. 자가검사 ─────────────────────────────────────────
    banner(0, "자가검사 — 버그가 있으면 여기서 멈춘다")
    r = subprocess.run([sys.executable, "qs_selftest.py"],
                       capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    print("\n".join(tail[-4:]))
    if r.returncode != 0:
        print("★ 자가검사 실패. 본 실행을 중단합니다.")
        sys.exit(1)

    # ── 1. 데이터 ───────────────────────────────────────────
    banner(1, "합성데이터 적합성 + 양자용 조각")
    df = D.load_csv()
    if load("stage1") is None:
        v = D.validate(df)
        slices_meta = []
        for tq in ladder:
            inst, q, npy = slice_for_qubits(df, tq, a.alpha)
            slices_meta.append(dict(target_q=tq, qubits=q, npay=npy,
                                    banks=len(inst.banks),
                                    rep=inst.meta.get("representative")))
            print(f"  목표 {tq:>2}큐빗 -> 결제 {npy:>2}건 = {q:>2}큐빗"
                  f" (은행 {len(inst.banks)}, 대표성 "
                  f"{'통과' if inst.meta.get('representative') else '주의'})")
        save("stage1", dict(passed=v["passed"], stats=v["stats"],
                            slices=slices_meta, alpha=a.alpha))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 2. 고전 대규모 ──────────────────────────────────────
    banner(2, "고전 대규모: 크기 곡선 + 충격 품질저하 (구멍 2)")
    if load("stage2") is None:
        insts = D.growing_instances(df, sizes=grow_sizes, alpha=a.alpha)
        rows = CL.scaling_curve(insts, sa_iters=15000 if Qk else 40000)
        print("\n  [충격 품질저하]")
        deg = CL.shock_degradation(seeds=range(3 if Qk else 6),
                                   budget_iters=8000 if Qk else 20000)
        save("stage2", dict(scaling=rows, shock=deg["summary"],
                            shock_rows=deg["rows"]))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 2b. 가정 흔들기 (보유금 알파) ───────────────────────
    banner("2b", "가정 민감도: 보유금을 총송금액의 몇 %로 볼 것인가")
    if load("stage2b") is None:
        rows = []
        alphas = (0.125, 0.25, 0.5) if Qk else (0.0625, 0.125, 0.25, 0.5, 1.0)
        print(f"  {'알파':>7}{'큐빗':>6}{'정답금액':>10}{'큰것부터':>10}"
              f"{'순서대로':>10}{'담금질':>9}")
        for al in alphas:
            inst, q, npy = slice_for_qubits(df, 18, al)
            truth = C.milp_best_settle(inst)
            if not truth:
                continue
            g, _ = CL.greedy(inst, "value")
            f, _ = CL.greedy(inst, "fifo")
            xs, _ = CL.sa_direct(inst, iters=8000 if Qk else 25000, restarts=2)
            r = dict(alpha=al, qubits=q, npay=len(inst.payments), truth=truth,
                     greedy=C.raw_objectives(inst, g)["settle"] / truth,
                     fifo=C.raw_objectives(inst, f)["settle"] / truth,
                     sa=C.raw_objectives(inst, xs)["settle"] / truth)
            rows.append(r)
            print(f"  {al:>7.3f}{q:>6}{truth:>10.0f}{r['greedy']*100:>9.0f}%"
                  f"{r['fifo']*100:>9.0f}%{r['sa']*100:>8.0f}%")
        spread = (max(r["greedy"] for r in rows) - min(r["greedy"] for r in rows)) \
            if rows else 0.0
        print(f"  → 알파를 {min(alphas)}~{max(alphas)} 로 바꿔도 어림법 품질 폭 "
              f"{spread*100:.0f}%p "
              f"({'결론 유지' if spread < 0.35 else '★결론이 가정에 민감함'})")
        save("stage2b", dict(rows=rows, spread=spread))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 3. 예선 ─────────────────────────────────────────────
    banner(3, f"예선: 변형 9종 × 시드 {seeds1}개 (작은 조각)")
    st3 = load("stage3")
    if st3 is None:
        inst12, q12, _ = slice_for_qubits(df, 12, a.alpha)
        ref12 = C.exact_reference(inst12)
        print(f"  문제: {q12}큐빗 (결제 {len(inst12.payments)}건, "
              f"정답 {ref12['best_settle']:.0f})")
        # 전이용 각도 은행부터: '기본'을 파일럿 3시드로
        pilot = [G.solve_qaoa(inst12, "기본", seed=100 + s, budget=budget,
                              ref=ref12) for s in range(3)]
        bank0 = G.build_angle_bank(pilot, variant_pool=("기본",))
        rows = []
        for vname in G.VARIANTS:
            for s in range(seeds1):
                kw = dict(angle_bank=bank0["angles"]) if vname == "전이" else {}
                rows.append(G.solve_qaoa(inst12, vname, seed=s, budget=budget,
                                         ref=ref12, **kw))
            sub = [r for r in rows if r["variant"] == vname]
            med = float(np.median([r["value_ratio"] for r in sub]))
            es = G.rank_key(sub)
            fea = float(np.mean([r["feas_rate"] for r in sub]))
            ev = float(np.mean([r["nfev"] for r in sub]))
            print(f"  {vname:<10} 에너지점수 {es:6.3f}  금액비 {med:4.2f}"
                  f"  가용 {fea*100:4.0f}%  평가 {ev:5.0f}회")
        opt_vars = [v for v in G.VARIANTS if v != "전이"]
        med_by = {v: G.rank_key([r for r in rows if r["variant"] == v])
                  for v in opt_vars}
        winners = sorted(med_by, key=lambda v: (-med_by[v], v))[:2]
        spread = max(med_by.values()) - min(med_by.values())
        print(f"  (에너지점수 폭 {spread:.3f} — "
              f"{'변형 간 차이가 뚜렷함' if spread > 0.05 else '★차이 없음: 문제가 너무 쉬움'})")
        bank = G.build_angle_bank(rows, variant_pool=tuple(opt_vars))
        print(f"  → 이긴 변형: {winners} / 각도 은행 출처: {bank['source']}")
        save("stage3", dict(rows=rows, winners=winners, bank=bank,
                            qubits=q12))
        st3 = load("stage3")
    else:
        print("  (이미 완료 — 건너뜀)")

    bank = st3["bank"]
    winners = st3["winners"]

    # ── 4. 전이 관문 ────────────────────────────────────────
    banner(4, "전이 관문: 각도 재사용이 통하는가")
    st4 = load("stage4")
    if st4 is None:
        tq = 13 if Qk else 15
        inst, q, _ = slice_for_qubits(df, tq, a.alpha)
        ref = C.exact_reference(inst)
        fulls = [G.solve_qaoa(inst, "기본", seed=s, budget=budget, ref=ref)
                 for s in range(seeds_gate)]
        trs = [G.solve_qaoa(inst, "전이", seed=s, angle_bank=bank["angles"],
                            ref=ref) for s in range(seeds_gate)]
        fv = [r["value_ratio"] for r in fulls]
        tv = [r["value_ratio"] for r in trs]
        fe, te = G.rank_key(fulls), G.rank_key(trs)
        passed = te >= fe - 0.05          # 에너지점수로 판정 (금액비는 포화)
        print(f"  {q}큐빗에서  전체최적화 에너지점수 {fe:.3f}"
              f" ({np.mean([r['nfev'] for r in fulls]):.0f}회 평가)"
              f"  vs  전이 {te:.3f} (0회)")
        print(f"  판정: {'통과 — 사다리는 전이로 오른다' if passed else '★실패 — 전이+미세조정(15회)으로 대체'}")
        save("stage4", dict(qubits=q, passed=bool(passed),
                            full_escore=fe, tr_escore=te,
                            full_vals=fv, tr_vals=tv,
                            full_evals=[r["nfev"] for r in fulls],
                            tr_evals=[r["nfev"] for r in trs]))
        st4 = load("stage4")
    else:
        print("  (이미 완료 — 건너뜀)")
    refine = 0 if st4["passed"] else 15

    # ── 5. 사다리 ───────────────────────────────────────────
    banner(5, f"사다리 {ladder} — 전이 / 고전SA / 이상적QAA")
    if load("stage5") is None:
        # 비용 예측: 회로 1회를 실제로 재서 큐빗당 2배로 외삽
        est = estimate_stage5(df, ladder, a, seeds_lad, refine)
        print("  예상 비용 (실측 기반):")
        for q, seeds_q, use_qaa, hrs in est:
            print(f"    {q:>2}큐빗  시드 {seeds_q}개  "
                  f"이상적QAA {'포함' if use_qaa else '건너뜀(비용상한)'}  "
                  f"약 {hrs:.2f}시간")
        tot = sum(e[3] for e in est)
        print(f"    합계 약 {tot:.2f}시간 (예산 {a.hours}시간)")
        if tot > a.hours:
            print("    ★ 예산 초과 예상 — 큰 크기부터 잘립니다")
        rows, t5, seen_q = [], time.time(), set()
        # ★ 크기마다 조각을 여러 개 뽑는다 (예전엔 크기당 1개뿐이라
        #   "크기가 커지면 이렇더라"는 모든 문장의 근거가 n=1 이었다)
        n_inst = 1 if Qk else 3
        for tq in ladder:
          for isd in range(n_inst):
            inst_n, q, _ = slice_for_qubits(df, tq, a.alpha, seed=isd)
            if (q, isd) in seen_q:
                continue
            ok, need, free = mem_guard(q)
            if not ok:
                print(f"  ★ {q}큐빗은 메모리 {need:.1f}GB 필요, 남은 것 "
                      f"{free:.1f}GB — 여기서 사다리 중단")
                break
            seen_q.add((q, isd))
            use_qaa = q <= a.qaa_cap
            seeds_q = seeds_lad if q <= 22 else max(3, seeds_lad // 3)
            inst_s, _, _ = slice_for_qubits(df, tq, a.alpha * 0.5, seed=isd)  # 충격 대용
            inst_s.meta["mode"] = "shock_proxy"
            for inst, mode in ((inst_n, "normal"), (inst_s, "shock_proxy")):
                ref = C.exact_reference(inst)
                if ref["best_settle"] <= 0:
                    continue
                for s in range(seeds_q):
                    # ★ 사다리에는 예선 <승자>를 올리고, 전이를 나란히 둔다.
                    #   전이만 올렸더니 0.22 가 나와 게이트 전체가 나쁜 것처럼
                    #   보였다. 승자를 제대로 최적화하면 0.89 다 (2026-07-26 정정).
                    for vname in (winners[:1] + ["전이"]):
                        kw = (dict(angle_bank=bank["angles"], refine=refine)
                              if vname == "전이" else {})
                        r1 = G.solve_qaoa(inst, vname, seed=s, budget=budget,
                                          ref=ref, **kw)
                        r1["mode"] = mode
                        r1["inst_seed"] = isd
                        rows.append(r1)
                    if use_qaa:          # 가장 비싼 부품 — 상한 넘으면 건너뜀
                        r3 = PQ.ideal_qaa(inst, seed=s, ref=ref)
                        r3["mode"] = mode
                        r3["inst_seed"] = isd
                        rows.append(r3)
                r2 = CL.sa_qubo(inst, iters=6000 if Qk else 20000,
                                restarts=4, ref=ref)
                r2["mode"] = mode
                r2["inst_seed"] = isd
                rows.append(r2)
            done_q = rows[-1]["qubits"]
            el = (time.time() - t5) / 3600
            print(f"  {done_q:>2}큐빗 조각{isd} 완료 (누적 {el:.2f}시간)")
            if el > a.hours:
                print("  ★ 시간 예산 초과 — 사다리 중단")
                break
          if rows and (time.time() - t5) / 3600 > a.hours:
            break
        save("stage5", dict(rows=rows))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 6. 균형선 ───────────────────────────────────────────
    banner(6, "균형선: 가중합 vs ε-제약 vs 정답 (하이퍼볼륨 채점)")
    _s6 = load("stage6")
    if not (_s6 and "true_front" in _s6):   # 깨진 결과면 다시
        # 비지원점(가중합이 원리적으로 못 찾는 점)이 있는 조각을 찾는다.
        # 없는 조각으로 비교하면 "가중합도 다 찾네" 가 되어 결론이 안 선다.
        best, fails = None, []
        for npy in ([8, 10] if Qk else [10, 12, 13, 14]):
            for al in (0.3, 0.2, 0.125):
                try:
                    ins = D.slice_instance(df, n_pay_target=npy, alpha=al,
                                           max_levels=7, verbose=False)
                    pre = PA.enumerate_front(ins)
                except Exception as e:      # ★ 이유를 숨기지 않는다
                    fails.append(f"결제{npy}/알파{al}: {type(e).__name__} "
                                 f"{str(e)[:50]}")
                    continue
                score = (len(pre["nonsupported"]), len(pre["front"]))
                if best is None or score > best[0]:
                    best = (score, ins, pre, npy, al)
        if best is None:                     # 안전망 1: 합성 문제로라도 진행
            for f in fails[:4]:
                print(f"    실패: {f}")
            print(f"    (총 {len(fails)}개 후보 전부 실패)")
            for nb in (4, 5, 3, 6):
                for sd in range(6):
                    try:
                        ins = C.gen_instance(n_banks=nb, seed=sd,
                                             shock=C.SHOCK)
                        if not (3 <= len(ins.payments) <= 14):
                            continue
                        best = ((0, 0), ins, PA.enumerate_front(ins),
                                len(ins.payments), 0.0)
                        print(f"  CSV 조각 대신 합성 문제로 진행 "
                              f"(은행{nb} seed{sd}, 결과에 표시됨)")
                        break
                    except Exception as e:
                        fails.append(f"합성 은행{nb}/seed{sd}: "
                                     f"{type(e).__name__} {str(e)[:40]}")
                if best is not None:
                    break
        if best is None:
            print("  " + "!" * 60)
            print("  6단계 실패 — 아래 이유를 확인하세요 (결과는 저장하지 않음,")
            print("  다음 실행에서 자동으로 다시 시도합니다)")
            for f in fails[:12]:
                print(f"    {f}")
            print("  " + "!" * 60)
        else:
            _, inst, pre, npy, al = best
            q = C.build_qubo(inst)[3]
            tf, ns = pre["front"], pre["nonsupported"]
            ref_pt = (max(p[0] for p in tf) * 1.1 + 1,
                      max(p[1] for p in tf) * 1.1 + 1)
            print(f"  문제: {q}큐빗 (결제 {npy}건, 알파 {al})")
            print(f"  정답 균형선 {len(tf)}점 중 비지원점 {len(ns)}점"
                  f" ({'가중합이 원리적으로 못 찾는 점 존재' if ns else '전부 가중합으로 도달 가능'})")

            wsm_f, wsm_all = PA.wsm_exact_sweep(pre, n_weights=41)
            coarse, _ = PA.wsm_exact_sweep(pre, n_weights=8)
            ecm_f, _ = PA.ecm_milp(inst)

            qtm_pts = []
            # ★ 가중합(41개)과 <같은 격자>를 써야 공정하다.
            #   예전엔 양자만 4개여서 10배 불리하게 재고 있었다.
            #   큰 문제에서는 시간 때문에 격자를 줄이고 개수를 라벨에 적는다.
            #   비용 주의: 가중치마다 미세조정까지 하면 41x16=656회라 몇 시간.
            #   격자는 똑같이 맞추되 가중치당 1회만 쓴다(양자에게 불리한 쪽 비교).
            q_grid = PA.weight_grid(41 if q <= 22 else 11)
            for wl in q_grid:
                rr = G.solve_qaoa(inst, "전이", seed=0, weights=(1.0, wl, 0.0),
                                  angle_bank=bank["angles"], refine=0,
                                  shots=256)
                if rr.get("best_bits"):
                    qtm_pts.append(PA.eval_point(inst, rr["best_bits"]))
            qtm_f = PA.nondominated(qtm_pts)

            hv = {"True front": PA.hv2d(tf, ref_pt),
                  "WSM-coarse(8w)": PA.hv2d(coarse, ref_pt),
                  "WSM-fine(41w)": PA.hv2d(wsm_f, ref_pt),
                  f"WSM-Quantum({len(q_grid)}w)": PA.hv2d(qtm_f, ref_pt),
                  "eps-CM (MILP)": PA.hv2d(ecm_f, ref_pt)}
            rec = {"WSM-coarse(8w)": PA.recovery_rate(coarse, tf),
                   "WSM-fine(41w)": PA.recovery_rate(wsm_f, tf),
                   f"WSM-Quantum({len(q_grid)}w)": PA.recovery_rate(qtm_f, tf),
                   "eps-CM (MILP)": PA.recovery_rate(ecm_f, tf)}
            for k, v in rec.items():
                print(f"    {k:<16} 회수율 {v*100:5.0f}%   HV {hv[k]:7.2f}")
            print(f"    {'True front':<16} 회수율  100%   HV {hv['True front']:7.2f}")
            save("stage6", dict(true_front=tf, nonsupported=ns,
                                methods={"WSM-SA": wsm_all,
                                         f"WSM-Quantum({len(q_grid)}w)": qtm_pts,
                                         "eps-CM (MILP)": ecm_f},
                                hv=hv, recovery=rec, qubits=q,
                                npay=npy, alpha=al))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 7. Pasqal 진단 ──────────────────────────────────────
    banner(7, "Pasqal 실기 벽 진단 (크기별)")
    if load("stage7") is None:
        wl = ([int(x) for x in a.wall_ladder.split(",")] if a.wall_ladder
              else (ladder if Qk else ladder + [26, 28, 30, 34, 40]))
        wl = sorted(set(wl))
        print(f"  벽 진단 사다리: {wl}  (시뮬레이터를 안 써서 크기와 무관하게 빠름)")
        diags = []
        for tq in wl:
            inst, q, _ = slice_for_qubits(df, tq, a.alpha,
                                          max_levels=15 if tq > 24 else 7)
            if any(x["qubits"] == q for x in diags):
                continue
            d = PQ.hardware_diag(inst, do_embed=(q <= 9 and not Qk))
            diags.append(d)
            print(PQ.diag_report_row(d))
        save("stage7", dict(diags=diags))
    else:
        print("  (이미 완료 — 건너뜀)")

    # ── 8. 그래프 + 보고서 ──────────────────────────────────
    banner(8, "그래프 8개 + 보고서 자동 생성")
    import qs_figures as F
    s1, s2, s3 = load("stage1"), load("stage2"), load("stage3")
    s4, s5, s6, s7 = load("stage4"), load("stage5"), load("stage6"), load("stage7")
    F.f1_ladder(s5["rows"] if s5 else [])
    F.f2_pareto(s6)
    F.f3_milp_time(s2["scaling"] if s2 else [])
    F.f4_resource(s1["slices"] if s1 else [])
    F.f5_seed_stability(s3["rows"] if s3 else [])
    F.f6_walls(s7["diags"] if s7 else [])
    F.f7_shock(s2["shock"] if s2 else None)
    F.f8_transfer(s4)
    F.f9_boundary(s7["diags"] if s7 else [], s5["rows"] if s5 else None)
    write_report(s1, s2, s3, s4, s5, s6, s7, quick=Qk)
    print(f"\n총 소요 {(time.time()-t_all)/60:.1f}분. 결과는 results/ 폴더에.")


def write_report(s1, s2, s3, s4, s5, s6, s7, quick):
    lines = []
    A = lines.append
    A("# Q-Settle 통합 실험 보고서 (자동 생성)")
    A("")
    A(f"모드: {'축소판(QUICK) — 숫자는 동작 확인용, 본판에서 갱신됨' if quick else '본판'}")
    A("")
    if s1:
        st = s1["stats"]
        A("## 1. 데이터 판정")
        A(f"- 합성데이터: 결제 {st['n_tx']:,}건 / 은행 {st['n_banks']}개 / "
          f"{st['n_days']}일치 — **{'적합' if s1['passed'] else '부적합'}**")
        A(f"- 상위 20% 은행이 금액의 {st['top_share']*100:.0f}% (핵심-주변 구조 확인)")
        A(f"- 보유금 없음 → 알파={s1['alpha']} × 하루 총송금액으로 **가정** (한계로 명시)")
        A("")
    if s2:
        A("## 2. 고전 대규모 (대규모 데이터는 고전 전용)")
        last = s2["scaling"][-1]
        A(f"- 결제 {last['npay']}건에서 정확솔버 {last['t_milp']:.2f}s, "
          f"어림법(큰것부터) 품질 {last['greedy']*100:.0f}%")
        sh = s2["shock"]
        A(f"- **충격 품질저하**: 큰것부터 {sh['평시']['greedy']*100:.0f}%→"
          f"{sh['충격']['greedy']*100:.0f}%, 담금질 {sh['평시']['sa']*100:.0f}%→"
          f"{sh['충격']['sa']*100:.0f}% (같은 예산, 상황만 변경)")
        A("")
    if s3:
        A("## 3. 예선 (변형 9종)")
        rows = s3["rows"]
        A("| 변형 | 에너지점수(중앙값) | 금액비 | 가용률 | 평가수 |")
        A("|---|---|---|---|---|")
        for v in dict.fromkeys(r["variant"] for r in rows):
            sub = [r for r in rows if r["variant"] == v]
            A(f"| {v} | {G.rank_key(sub):.3f} | "
              f"{np.median([r['value_ratio'] for r in sub]):.2f} | "
              f"{np.mean([r['feas_rate'] for r in sub])*100:.0f}% | "
              f"{np.mean([r['nfev'] for r in sub]):.0f} |")
        A("")
        A("에너지점수: 1.0 = 최적만큼 / 0.0 = 찍기와 같음 / 음수 = 찍기보다 못함.")
        A("금액비가 전부 1.00 인 것은 표본 수가 가능한 답 수보다 많아서이며,")
        A("이 크기에서는 금액비로 방법을 가릴 수 없다는 뜻이다.")
        A(f"- 이긴 변형: {', '.join(s3['winners'])} / 각도 은행: {s3['bank']['source']}")
        A("")
    if s4:
        A("## 4. 전이 관문")
        A(f"- {s4['qubits']}큐빗: 전체최적화 중앙값 {np.median(s4['full_vals']):.2f}"
          f"({np.mean(s4['full_evals']):.0f}회) vs 전이 {np.median(s4['tr_vals']):.2f}(0회)"
          f" → **{'통과' if s4['passed'] else '실패(전이+미세조정으로 대체)'}**")
        A("")
    if s5:
        A("## 5. 사다리")
        A("| 큐빗 | 방법 | 평시 금액비 | 충격 금액비 |")
        A("|---|---|---|---|")
        rows = s5["rows"]
        for q in sorted({r["qubits"] for r in rows}):
            for v in dict.fromkeys(r["variant"] for r in rows if r["qubits"] == q):
                n_ = [r["value_ratio"] for r in rows
                      if r["qubits"] == q and r["variant"] == v
                      and r.get("mode") == "normal"]
                s_ = [r["value_ratio"] for r in rows
                      if r["qubits"] == q and r["variant"] == v
                      and r.get("mode") == "shock_proxy"]
                A(f"| {q} | {v} | "
                  f"{np.median(n_) if n_ else float('nan'):.2f} | "
                  f"{np.median(s_) if s_ else float('nan'):.2f} |")
        A("")
    if s6:
        A("## 6. 균형선")
        A(f"- 정답 {len(s6['true_front'])}점 / 회수율: "
          + " / ".join(f"{k} {v*100:.0f}%" for k, v in s6["recovery"].items()))
        A(f"- 하이퍼볼륨: " + " / ".join(f"{k} {v:.1f}"
                                       for k, v in s6["hv"].items()))
        A("")
    if s7:
        A("## 7. Pasqal 실기 벽 (크기별)")
        A("| 큐빗 | 음수(뒤집기 전→후) | 세기폭 | 거리배율 | 반경 | 원자수 |")
        A("|---|---|---|---|---|---|")
        for d in s7["diags"]:
            A(f"| {d['qubits']} | {d['neg_before']*100:.0f}%→{d['neg_after']*100:.0f}%"
              f"{' (전부제거)' if d['all_neg_removed'] else ''} | {d['dyn_range']}x | "
              f"{d['dist_ratio']}x | {'OK' if d['radius_ok'] else '초과'} | "
              f"{'OK' if d['atoms_ok'] else '초과'} |")
        A("")
    if s7:
        import qs_figures as _F
        rows = _F.mitigation_table(s7["diags"], s5["rows"] if s5 else None)
        if rows:
            A("## 8. 우회 전 vs 후 (병목을 어디까지 밀었나)")
            A("| 항목 | 우회 전 | 우회 후 |")
            A("|---|---|---|")
            for a, b, c in rows:
                A(f"| {a} | {b} | {c} |")
            A("")
    if s5:
        A("## 9. 수선기 부담 (수선 전 규칙 준수율)")
        A("| 큐빗 | 양자(전이) | 이상적QAA | 고전SA |")
        A("|---|---|---|---|")
        rr = [r for r in s5["rows"] if r.get("mode") == "normal"]
        for q in sorted({r["qubits"] for r in rr}):
            cells = []
            for v in ("전이", "이상적QAA(상한선)", "고전SA(QUBO)"):
                x = [r["feas_rate"] for r in rr
                     if r["qubits"] == q and r["variant"] == v]
                cells.append(f"{np.mean(x)*100:.0f}%" if x else "-")
            A(f"| {q} | " + " | ".join(cells) + " |")
        A("")
        st = sorted({r.get("anneal_steps") for r in s5["rows"]
                     if r.get("anneal_steps")})
        if st:
            A(f"이상적QAA 어닐링 걸음 수: {st} (모든 크기 동일해야 공정 비교)")
            if len(st) > 1:
                A("★경고: 걸음 수가 크기마다 다르다. 이 곡선의 하락은 문제 난이도가")
                A("  아니라 계산 예산 차이일 수 있다. 걸음을 고정하고 다시 돌릴 것.")
            A("")
        A("★ 금액비가 전 구간 1.00 인 것은 수선기가 모든 답을 살려내기 때문이다.")
        A("  즉 이 구간의 성능은 양자가 아니라 수선기가 만든 것이며,")
        A("  수선기는 부속이 아니라 결과를 떠받치는 핵심 부품이다.")
        A("")
    A("## 그림")
    A("results/figs/ 에 f1~f9 저장.")
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/실험보고서_자동생성.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("    저장: results/실험보고서_자동생성.md")


if __name__ == "__main__":
    main()