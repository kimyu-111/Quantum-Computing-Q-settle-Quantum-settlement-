# QSETTLE_DIAGNOSE_V1
"""
qsettle_diagnose.py — 인스턴스 하나를 Problem Spectroscopy 3탐침 + PACE 처방으로 읽는다.

왜 이 파일인가 (인수인계 부록 §25)
  기획서가 판다고 한 물건은 '문제분광학'과 'PACE'인데, 제출물은 실험 스크립트
  30여 개의 모음이었다. 심사자가 zip 을 열어도 어디서 분광을 하고 어디서
  처방이 나오는지 보이지 않는다. 이 파일이 그 입구 하나다.

  ★ 새 계산을 만들지 않는다. 기존 모듈의 함수를 호출해 순서대로 출력만 한다.
    측정값은 전부 검증된 경로(qs_core / qs_bridge / qs_layout / qs_embed /
    qs_ionq / qs_classical)에서 나온다. 이 파일이 새로 하는 일은
    '판정 규약을 적용하는 것' 뿐이며, 그 규약은 PACE 절에 전부 명시한다.

규약 주의 (부록 §28, 함정 42~45)
  · qs_core 는 대칭형(비대각 두 번), step 경로(파스칼·IonQ)는 비대각 한 번.
    변환은 qs_bridge.to_step_convention 으로만 한다.
  · 게이지 변환 후 relax_qubo 를 다시 돌리지 않는다. 여기서는 아예 원본
    좌표에서만 워름스타트를 만들므로 그 사고가 일어날 자리가 없다.
    (게이지 좌표가 필요하면 np.where(flips, 1-c, c) 로 옮긴다 — ionq_launch.py)
  · 행렬이 대칭인지로 규약을 판별하지 않는다. 둘 다 대칭이다. 변환은 조건 없이
    명시적으로 한다.
  · 각도는 정규화 좌표(qs_ionq)에서 그대로 쓴다. span 으로 나누는 것은
    원본 h·J 를 쓰는 실기 회로(cloud2_ionq.build_qaoa)에서만 필요하다.

실행
  & ...\python.exe -X utf8 -u .\qsettle_diagnose.py --instance shock_instance.json
  & ...\python.exe -X utf8 -u .\qsettle_diagnose.py --instance shock_instance.json --self-check
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

import qs_core as C
import qs_bridge as B
import qs_embed as E
import qs_ionq as G
import qs_layout as L
import qs_pasqal as PQ
from qs_classical import greedy

try:                                   # 콘솔이 cp949 여도 한글이 깨지지 않게
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BAR = "=" * 76
SUB = "-" * 76

# ── 판정 규약 (측정값이 아니다. 근거는 인수인계 부록) ──────────────────────
FRIENDLY_OK = 0.10        # 격자 친화도 — 이하면 아날로그 친화 (부록 §1, 함정 5)
FRIENDLY_EDGE = 0.50      # 이하면 경계, 초과면 아날로그 부적합
RESID_OK = 0.05           # 게이지 후 남는 음수 무게 비율 상한
GATE_QUBIT_MAX = 36       # IonQ Forte 큐빗 수
PHOTON_MAX = 3            # Quandela 투과율 5.77% -> 3광자 상한 (부록 §7-1)
MILP_CAP = 22             # qs_core.exact_reference 의 전수 상한
ADOPT_P = 0.010           # 성공확률 — 이상이어야 양자가 답을 찾는다고 본다
HOLD_P = 0.001            # 미만이면 답을 못 찾는 것으로 본다
SPEED_WIN = 1.0           # 양자시간/고전시간 — 이하면 양자가 빠르다
SPEED_BAND = 10.0         # 이하면 조건부, 초과면 보류 (고전이 압도적)
NOISE_L = (0.15, 0.45)    # 실기 감쇠 계수 범위 (파스칼 실측, 부록 §13-3)
TARGET_HITS = 20          # 실기 샷 수 권고 기준 — 최적 상태 기대 관측 횟수
SHOT_SECONDS = 0.008      # 샷 하나에 걸리는 시간 — ★가정이다 (부록 잔존 6번)
MILP_REPEAT = 11          # 고전 시간 계측 반복 (첫 회는 예열이라 버린다).
                          # 밀리초 이하라 흔들려서 중앙값을 쓴다.

# 자가검사 기준값 — 인수인계 부록에 적힌 값이다. 우리가 고른 값이 아니다.
KNOWN_VALUES = {
    "shock_instance.json": [
        # (이름, 결과에서 꺼내는 경로, 기대값, 허용오차, 출처)
        ("최적 에너지", ("ref", "e_best"), -11.0, 1e-6, "§24-5"),
        ("게이지 후 음수 결합 수", ("p1", "gauge", "n_neg_left"), 0.0, 0.5, "§25-3"),
        ("음수 결합 비율(개수)", ("p3", "neg_count_ratio"), 0.436, 0.005, "§25-3"),
        ("격자 실현 오차", ("p1", "lattice", "placed", "rel_error_median"),
         0.97, 0.02, "§25-3"),
        ("축퇴", ("p3", "degeneracy"), 2.0, 0.5, "§25-3"),
        ("준위 간격", ("p3", "level_gap"), 1.5, 1e-6, "§25-3"),
        ("유동성 효율", ("p2", "greedy", "liq_efficiency"), 5.5, 0.01, "§16"),
        ("성공확률 p=1 워름0.10", ("p2", "quantum", "success_prob"),
         0.04737, 5e-4, "§24-3"),
    ],
}


# ============================================================================
# 인스턴스 읽기 — ionq_launch.py 와 같은 형식
# ============================================================================
def load_instance(path):
    r = json.load(open(path, encoding="utf-8"))
    for k in ("banks", "payments", "balances"):
        if k not in r:
            sys.exit(f"FAIL: {path} 에 '{k}' 가 없다. "
                     "shock_instance.json 과 같은 형식이어야 한다.")
    banks = list(r["banks"])
    inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                      dict(r["balances"]), set(banks), dict(r.get("meta", {})))
    W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
    return inst, W, r


# ============================================================================
# 탐침 1 — 올릴 수 있나 (게이지 / 격자 친화도 / 배치)
# ============================================================================
def probe1(Q_sym, const, n):
    """qs_bridge.gauge_transform + qs_layout.friendliness_score + qs_embed.place"""
    out = {}

    # (1) 게이지 — 음수 결합을 이름표 뒤집기로 없앨 수 있나
    Q_step = B.to_step_convention(Q_sym)            # ★ 규약 변환은 이 함수로만
    Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
    flips = np.asarray(flips, dtype=bool)
    neg_edges = [w for _, _, w in C.offdiag(C.sym_to_upper(C.upper_to_sym(
        B._step_to_upper(Qg)))) if w < -1e-12]
    out["gauge"] = dict(all_removed=bool(meta["all_removed"]),
                        before=float(meta["before"]), after=float(resid),
                        n_flips=int(flips.sum()), n_neg_left=len(neg_edges))

    # (2) 격자 친화도 — 두 가지를 함께 낸다. 섞으면 안 된다.
    #     사전 친화도 : 배치를 찾기 <전>에 문제만 보고 판정 (탐침의 성격)
    #                   qs_layout.friendliness_score
    #     실현 오차   : 실제로 격자에 배치한 <뒤>의 결합 오차
    #                   qs_layout.lattice_place -> coupling_distortion
    dev = None
    try:
        from pulser.devices import AnalogDevice
        dev = AnalogDevice
    except Exception as e:
        out["lattice"] = dict(available=False, reason=f"pulser 없음: {e}")
    if dev is not None:
        picked, err = L.get_layout(dev, n_atoms=n)
        if picked is None:
            out["lattice"] = dict(available=False, reason=err)
        else:
            name, layout = picked
            score, det = L.friendliness_score(Qg, layout)
            lp = L.lattice_place(Qg, layout, device=dev)
            out["lattice"] = dict(available=True, layout=str(name),
                                  score=float(score), placed=lp, **det)

    # (3) 배치 — 자유 공간에 놓았을 때 반경이 장비 안에 들어오나
    coords, geo = E.place(Qg, min_dist=PQ.SPEC["min_dist_um"])
    if coords is None:
        out["place"] = dict(ok=False, verdict="REJECT", **geo)
    else:
        rad_ok = geo["max_radius"] <= PQ.SPEC["max_radius_um"]
        atoms_ok = n <= PQ.SPEC["max_atoms"]
        out["place"] = dict(ok=bool(rad_ok and atoms_ok),
                            verdict=("ACCEPT" if (rad_ok and atoms_ok)
                                     else "REJECT"),
                            radius_ok=bool(rad_ok), atoms_ok=bool(atoms_ok),
                            **geo)
    return out, Qg, flips, constg


def print_probe1(p1, n):
    print("\n[탐침 1] 올릴 수 있나")
    g = p1["gauge"]
    print("  게이지     : %s (음수 무게 %.1f%% -> %.1f%%, 뒤집은 변수 %d개,"
          " 잔여 음수 결합 %d개)"
          % ("통과" if g["all_removed"] else "미완",
             g["before"] * 100, g["after"] * 100, g["n_flips"], g["n_neg_left"]))
    lat = p1.get("lattice", {})
    if lat.get("available"):
        print("  격자 친화도: %.3f  (사전 판정 — 결합 %d개 중 격자 실현값 10%% 이내"
              " %.0f%%)"
              % (lat["score"], lat["n_couplings"], lat["frac_within_10pct"] * 100))
        print("               %s   레이아웃 %s"
              % (_friend_verdict(lat["score"]), lat["layout"]))
        lp = lat.get("placed", {})
        if "rel_error_median" in lp:
            print("  격자 실현오차: %.3f  (배치 후 — 결합 세기가 보통 %.1f배 틀린다,"
                  " 원치 않은 결합 %.3f)"
                  % (lp["rel_error_median"], lp["typical_error_factor"],
                     lp["spurious_max_ratio"]))
    else:
        print("  격자 친화도: 측정 불가 — %s" % lat.get("reason"))
    pl = p1["place"]
    if pl["verdict"] == "ACCEPT":
        print("  배치       : ACCEPT, 반경 %.1fum (상한 %.0fum) / 최소간격 %.1fum"
              " / 원자 %d개 (상한 %d)"
              % (pl["max_radius"], PQ.SPEC["max_radius_um"],
                 pl["min_pair_distance"], n, PQ.SPEC["max_atoms"]))
        print("               배치 오차(stress) %.3f" % pl["embed_stress"])
    else:
        why = []
        if pl.get("impossible_pairs"):
            why.append("음수 결합 %d쌍은 원자로 표현 불가" % pl["impossible_pairs"])
        if pl.get("radius_ok") is False:
            why.append("반경 %.1fum > %.0fum" % (pl.get("max_radius", 0),
                                                 PQ.SPEC["max_radius_um"]))
        if pl.get("atoms_ok") is False:
            why.append("원자 %d개 > %d개" % (n, PQ.SPEC["max_atoms"]))
        print("  배치       : REJECT — %s" % (" / ".join(why) or "사유 미상"))


def _friend_verdict(s):
    if s <= FRIENDLY_OK:
        return "-> 격자 친화 (아날로그 가능)"
    if s <= FRIENDLY_EDGE:
        return "-> 경계 (아날로그 손해 큼)"
    return "-> 파스칼 부적합 (격자가 낼 수 없는 결합비를 요구한다)"


# ============================================================================
# 탐침 2 — 잘 풀리나 (성공확률 / 탐욕 대비 / 에너지점수)
# ============================================================================
def probe2(inst, Q_sym, const, n, npay, diag, opt_mask, ref, args):
    """qs_ionq 상태벡터 엔진을 원본 좌표에서 그대로 돌린다.

    각도는 이미 찾아둔 것(ionq_shock_s30.json)을 갖다 쓴다 — 각도 최적화는
    새 계산이므로 하지 않는다. 정규화 좌표이므로 span 으로 나누지 않는다.
    """
    out = {}

    # (1) 탐욕 대비 — 난이도의 정의는 금액 축이다 (부록 §17)
    #     난이도 100% 는 '탐욕이 한 건도 처리하지 못한다'는 뜻이다. 그 실질을
    #     같이 낸다 — 성사 건수와 유동성 효율(최적 settle / 최적 liq_used).
    #     유동성 효율은 부록 §16 의 세 지표 중 하나이며, 탐욕이 0건이면
    #     LSM 절감은 정의 불가가 되고 이 값이 대신 답한다.
    gx, _ = greedy(inst, "value")
    gro = C.raw_objectives(inst, gx)
    gv = float(gro["settle"])
    best_settle = float(ref["best_settle"])
    g = dict(greedy_settle=gv, greedy_count=int(sum(gx)),
             greedy_liq=float(gro["liq_used"]),
             best_settle=best_settle, npay=npay,
             hardness=1.0 - gv / max(best_settle, 1e-9))
    bx = ref.get("best_x")
    if bx is not None:
        bro = C.raw_objectives(inst, bx)
        liq = float(bro["liq_used"])
        g.update(best_count=int(sum(bx)), best_liq=liq,
                 liq_efficiency=float(bro["settle"]) / max(liq, 1e-12))
    out["greedy"] = g

    # (2) 성공확률 + 에너지점수 — 저장된 각도로 상태벡터 한 번
    if not os.path.exists(args.angles):
        out["quantum"] = dict(available=False,
                              reason="각도 파일 없음: %s" % args.angles)
        return out
    bank = json.load(open(args.angles, encoding="utf-8"))
    variant = args.variant or bank.get("best_variant") or "워름0.10"
    rows = [x for x in bank["rows"]
            if x.get("angles") and x.get("p") == args.layers
            and x.get("energy_score") is not None
            and x.get("variant") == variant]
    if not rows:
        out["quantum"] = dict(available=False,
                              reason="%s 에 변형 %s / p=%d 각도가 없다"
                                     % (args.angles, variant, args.layers))
        return out
    best = max(rows, key=lambda x: x["energy_score"])
    a = np.asarray(best["angles"], float)
    gam, bet = a[:args.layers], a[args.layers:]

    lo = diag.min()
    span = max(diag.max() - lo, 1e-12)
    dnorm = (diag - lo) / span

    obj, init, warm_eps, _ = G.VARIANTS[variant]
    warm = None
    if warm_eps is not None:
        # ★ 원본 대칭형에서 완화한다. 게이지 좌표에서 재완화하면 다른 국소해로
        #   간다 (함정 42). 여기서는 애초에 원본 좌표에서만 돈다.
        c_star = C.relax_qubo(Q_sym, const)
        warm = G.warm_state(c_star, warm_eps)

    psi = G.run_circuit(n, dnorm, gam, bet, warm=warm)
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    p_succ = float(probs[opt_mask].sum())
    p_rand = float(opt_mask.sum()) / (1 << n)
    e_mean = G.expectation(psi, diag, "mean")
    e_rand, e_best = float(ref["e_rand"]), float(ref["e_best"])
    e_score = (e_rand - e_mean) / max(e_rand - e_best, 1e-12)

    out["quantum"] = dict(available=True, variant=variant, layers=args.layers,
                          angle_seed=best.get("seed"),
                          angle_sim_score=best["energy_score"],
                          warm_eps=warm_eps, success_prob=p_succ,
                          random_prob=p_rand,
                          lift=p_succ / max(p_rand, 1e-300),
                          energy_score=float(e_score), e_mean=float(e_mean))

    # 참고 — 이미 돌려둔 클라우드 실행 결과가 있으면 나란히 보여준다
    # (새로 돌리지 않는다. 저장된 값을 읽기만 한다)
    if os.path.exists(args.launch_result):
        try:
            lr = json.load(open(args.launch_result, encoding="utf-8"))
            sim = lr.get("sim") or {}
            if sim.get("success_prob") is not None:
                out["recorded"] = dict(file=args.launch_result,
                                       success_prob=sim["success_prob"],
                                       energy_score=sim.get("energy_score"),
                                       shots=sim.get("shots"),
                                       hits=sim.get("hits"))
        except Exception:
            pass
    return out


def print_probe2(p2):
    print("\n[탐침 2] 잘 풀리나")
    q = p2.get("quantum", {})
    if q.get("available"):
        lift = q["lift"]
        ltxt = ("%.0f배" % lift if lift >= 10 else
                "%.2f배 — 무작위보다 낮다" % lift if lift < 1 else
                "%.1f배" % lift)
        print("  성공확률   : %.4f%% (무작위 %.2e 대비 %s)"
              % (q["success_prob"] * 100, q["random_prob"], ltxt))
        print("               무잡음 상태벡터 / 변형 %s / p=%d / 워름eps %s"
              " / 각도 시드 %s"
              % (q["variant"], q["layers"], q["warm_eps"], q["angle_seed"]))
    else:
        print("  성공확률   : 측정 안 함 — %s" % q.get("reason"))
    g = p2["greedy"]
    print("  탐욕 대비  : 난이도 %.1f%%  (탐욕 %.1f / 최적 %.1f, 금액 축)"
          % (g["hardness"] * 100, g["greedy_settle"], g["best_settle"]))
    print("               탐욕은 결제 %d건 중 %d건 처리 — %s"
          % (g["npay"], g["greedy_count"],
             "한 건도 못 한다. 이것이 교착의 정의다"
             if g["greedy_count"] == 0 else "나머지가 남는다"))
    if "liq_efficiency" in g:
        print("  유동성 효율: %.2f배  (최적해는 현금 %.1f 로 %.1f 을 처리,"
              " 결제 %d건 전부 성사)"
              % (g["liq_efficiency"], g["best_liq"], g["best_settle"],
                 g["best_count"]))
        if g["greedy_count"] == 0:
            print("               탐욕이 0건이라 LSM 절감은 정의 불가."
                  " 유동성 축은 이 값이 답한다 (부록 §16)")
    if q.get("available"):
        # ★ 함정 45 대비 — 각도를 만들 때 기록된 점수와 지금 다시 잰 점수를
        #   나란히 둔다. 크게 벌어지면 규약·좌표·상수항을 의심할 자리다.
        stored = q.get("angle_sim_score")
        d = abs(q["energy_score"] - stored) if stored is not None else None
        print("  에너지점수 : %.4f  (1.0 = 최적만큼 / 0.0 = 찍기와 같음)"
              % q["energy_score"])
        if stored is not None:
            print("               각도 파일 기록 %.4f / 재계산 차이 %.4f%s"
                  % (stored, d,
                     "  ★차이 큼 — 규약·좌표를 의심할 것" if d > 0.10 else ""))
    rec = p2.get("recorded")
    if rec:
        es = rec.get("energy_score")
        print("  [참고] 기록된 클라우드 시뮬 %s: 성공 %s/%s = %.4f%%"
              " / 에너지점수 %s"
              % (rec["file"], rec.get("hits"), rec.get("shots"),
                 rec["success_prob"] * 100,
                 ("%.4f" % es) if isinstance(es, (int, float)) else es))


# ============================================================================
# 탐침 3 — 왜 어려운가 (축퇴 / 준위 간격 / 음수 결합)
# ============================================================================
def probe3(Q_sym, diag, opt_mask):
    levels = np.unique(np.round(diag, 9))
    gap = float(levels[1] - levels[0]) if len(levels) > 1 else float("inf")
    # 음수 결합은 두 가지로 센다. 섞으면 안 된다.
    #   개수 비율 : 음수인 결합이 몇 개인가 — 발표에 쓰는 '음수 43.6%'가 이것
    #   무게 비율 : qs_core.neg_weight_ratio. 게이지 판정이 쓰는 값
    edges = C.offdiag(C.sym_to_upper(Q_sym))
    n_neg = sum(1 for _, _, w in edges if w < 0)
    return dict(degeneracy=int(opt_mask.sum()),
                e_best=float(diag.min()), level_gap=gap,
                n_levels=int(len(levels)),
                n_edges=len(edges), n_neg_edges=n_neg,
                neg_count_ratio=(n_neg / len(edges)) if edges else 0.0,
                neg_weight_ratio=float(C.neg_weight_ratio(Q_sym)))


def print_probe3(p3, n):
    print("\n[탐침 3] 왜 어려운가")
    print("  축퇴       : %d개  (전체 %s 상태 중 최적)"
          % (p3["degeneracy"], format(1 << n, ",")))
    print("  준위 간격  : %.3f  (바닥 %.3f -> 다음 준위, 서로 다른 준위 %d개)"
          % (p3["level_gap"], p3["e_best"], p3["n_levels"]))
    print("  음수 결합  : %.1f%% (개수 %d/%d)  /  무게로는 %.1f%%"
          % (p3["neg_count_ratio"] * 100, p3["n_neg_edges"], p3["n_edges"],
             p3["neg_weight_ratio"] * 100))
    print("               중성원자가 표현 못 하는 몫. 게이지 판정은 무게 쪽을 쓴다.")


# ============================================================================
# 고전 대비 — 판정의 기준선. "찾았나"가 아니라 "몇 번 만에 찾나"를 잰다.
# ============================================================================
def classical_compare(inst, p2, args):
    """
    같은 문제를 고전(MILP)이 얼마 만에 푸는지 재고, 양자가 같은 답을
    얻는 데 드는 시간과 나란히 둔다.

    ★ 왜 이게 판정 기준인가 (부록 §15)
      '최적을 찾았나'로는 갈리지 않는다 — 무작위 비트를 수선기에 넣어도
      금액비가 1.00 이 나온다. 성공확률이 필요한 이유는 '몇 번 만에 찾나'
      이고, 그게 곧 시간이며, 교차점 계산의 입력이다.

    샷 시간은 <가정>이다. 파스칼 실제 소요로 교체하는 것이 미해결 항목이다.
    """
    ts = []
    for _ in range(MILP_REPEAT):
        t0 = time.perf_counter()
        C.milp_best_settle(inst)
        ts.append(time.perf_counter() - t0)
    t_milp = float(np.median(ts[1:])) if len(ts) > 1 else float(ts[0])
    out = dict(t_milp=t_milp, t_milp_first=float(ts[0]), repeat=MILP_REPEAT,
               shot_seconds=args.shot_seconds)

    q = p2.get("quantum", {})
    if q.get("available"):
        shots = int(math.ceil(TARGET_HITS / max(q["success_prob"], 1e-12)))
        t_q = shots * args.shot_seconds
        out.update(shots=shots, t_quantum=t_q,
                   ratio=t_q / max(t_milp, 1e-12),
                   shot_seconds_needed=t_milp / max(shots, 1))

    # 기록된 교차점 — 새로 계산하지 않는다. 파일에 적힌 것을 읽어 인용한다.
    if os.path.exists(args.crossover):
        try:
            cr = json.load(open(args.crossover, encoding="utf-8"))
            rows = cr.get("crossovers", [])
            fit = cr.get("fit", {})
            out["crossover"] = dict(
                file=args.crossover, fit=fit, rows=rows,
                shot_seconds=cr.get("shot_seconds"),
                fit_ok=bool(fit.get("r2") is not None and fit["r2"] >= 0.9),
                nearest=(min((r["n_crossover"] for r in rows
                              if r.get("n_crossover")), default=None)))
        except Exception as e:
            out["crossover"] = dict(file=args.crossover, error=str(e))
    return out


# ============================================================================
# PACE 처방 — 측정값에 규약을 적용한다 (규약은 전부 여기 명시)
# ============================================================================
def pace(p1, p2, p3, cc, n, npay, args):
    g = p1["gauge"]
    lat = p1.get("lattice", {})
    pl = p1["place"]
    q = p2.get("quantum", {})
    fs = lat.get("score") if lat.get("available") else None

    # (1) 인코딩 등급
    if not g["all_removed"] and g["after"] > RESID_OK:
        grade, why = "D", "게이지로 음수를 못 없앤다 (잔여 %.1f%% > %.0f%%)" % (
            g["after"] * 100, RESID_OK * 100)
    elif not g["all_removed"]:
        grade, why = "C", "게이지 후에도 음수가 %.1f%% 남는다" % (g["after"] * 100)
    elif fs is not None and fs <= FRIENDLY_OK:
        grade, why = "A", "게이지 완전 제거 + 격자 친화도 %.3f" % fs
    elif fs is None:
        grade, why = "B", "게이지 완전 제거 (격자 친화도 미측정)"
    else:
        grade, why = "B", "게이지는 완전 제거, 격자 친화도 %.3f 로 아날로그 손해" % fs

    # (2) 권고 플랫폼
    plat = []
    if grade == "A" and pl["verdict"] == "ACCEPT":
        plat.append(("파스칼(중성원자)", "가능",
                     "음수 0 / 반경 %.1fum / 친화도 %.3f" % (pl["max_radius"], fs)))
    else:
        rs = []
        if grade != "A":
            rs.append("인코딩 등급 %s" % grade)
        if pl["verdict"] != "ACCEPT":
            rs.append("배치 REJECT")
        plat.append(("파스칼(중성원자)", "부적합", " / ".join(rs)))
    if n <= GATE_QUBIT_MAX:
        plat.append(("IonQ(게이트)", "가능",
                     "%d큐빗 <= %d / 게이지·규약 무관(등스펙트럼 변환)"
                     % (n, GATE_QUBIT_MAX)))
    else:
        plat.append(("IonQ(게이트)", "부적합",
                     "%d큐빗 > %d" % (n, GATE_QUBIT_MAX)))
    plat.append(("Quandela(광자)",
                 "가능" if npay <= PHOTON_MAX else "부적합",
                 "결제 %d건 vs 광자 상한 %d (투과율 5.77%%)" % (npay, PHOTON_MAX)))
    plat.append(("고전(MILP)", "항상 가능",
                 "결제 %d건 %s 전수 상한 %d — %s"
                 % (npay, "<=" if npay <= MILP_CAP else ">", MILP_CAP,
                    "정답지 확보" if npay <= MILP_CAP else "금액만 정확")))
    rec = next((p[0] for p in plat if p[1] == "가능"), "고전(MILP)")

    # (3) 실행 설정
    run = {}
    if q.get("available"):
        ps = q["success_prob"]
        run["variant"] = q["variant"]
        run["layers"] = q["layers"]
        run["warm_eps"] = q["warm_eps"]
        run["backend"] = "ionq_qpu"        # 함정 36: qpu.forte-1 은 없는 이름이다
        run["shots"] = cc.get("shots", int(math.ceil(TARGET_HITS
                                                     / max(ps, 1e-12))))
        run["pred_lo"] = ps * NOISE_L[0]
        run["pred_hi"] = ps * NOISE_L[1]

    # (4) 최종 판정 — ★ 성공확률만 보지 않는다. 고전과 나란히 놓고 판정한다.
    #     판정선: 양자시간/고전시간 <= SPEED_WIN 이면 채택,
    #             <= SPEED_BAND 이면 조건부, 초과면 보류.
    #     답을 아예 못 찾으면(성공확률 < HOLD_P) 시간과 무관하게 보류.
    ratio = cc.get("ratio")
    if not q.get("available"):
        verdict, vwhy = "보류", "성공확률 미측정 (각도 파일이 필요하다)"
    elif q["success_prob"] < HOLD_P:
        verdict, vwhy = "보류", ("무잡음 성공확률 %.4f%% < %.1f%% — 양자가"
                                 " 최적해를 사실상 못 찾는다"
                                 % (q["success_prob"] * 100, HOLD_P * 100))
    elif ratio is None:
        verdict, vwhy = "보류", "고전 대비 시간을 재지 못했다"
    elif ratio > SPEED_BAND:
        verdict, vwhy = "보류", ("고전(MILP)이 %s배 빠르다 — 이 크기에서"
                                 " 양자를 쓸 이유가 없다" % _x(ratio))
    elif ratio > SPEED_WIN:
        verdict, vwhy = "조건부", ("고전이 아직 %s배 빠르다 (%.0f배 이내)"
                                   % (_x(ratio), SPEED_BAND))
    elif q["success_prob"] < ADOPT_P:
        verdict, vwhy = "조건부", ("시간은 앞서나 성공확률 %.2f%% 이 채택선"
                                   " %.1f%% 미만" % (q["success_prob"] * 100,
                                                     ADOPT_P * 100))
    else:
        verdict, vwhy = "채택", ("양자가 고전보다 빠르고 성공확률 %.2f%% >="
                                 " %.1f%%" % (q["success_prob"] * 100,
                                              ADOPT_P * 100))

    # (5) 재검토 조건 — 판정을 뒤집으려면 무엇이 바뀌어야 하는가
    trig = []
    if ratio is not None and ratio > SPEED_WIN:
        need = cc.get("shot_seconds_needed")
        if need:
            trig.append("샷 시간이 %s 이하로 내려가면 (지금 가정 %s)"
                        % (_ms(need), _ms(cc["shot_seconds"])))
    cx = cc.get("crossover", {})
    if cx.get("nearest"):
        near = min((r for r in cx["rows"] if r.get("n_crossover")),
                   key=lambda r: r["n_crossover"])
        trig.append("결제 건수가 %s건을 넘으면 [%s]"
                    % (format(int(round(near["n_crossover"])), ","),
                       near.get("definition", "?")))
    return dict(grade=grade, grade_why=why, platforms=plat, recommend=rec,
                run=run, verdict=verdict, verdict_why=vwhy, triggers=trig)


def _x(r):
    """배율을 읽기 쉽게."""
    return ("%s" % format(int(round(r)), ",")) if r >= 10 else "%.1f" % r


def _ms(s):
    if s >= 60:
        return "%.1f 분" % (s / 60)
    if s >= 1:
        return "%.2f 초" % s
    if s >= 1e-3:
        return "%.3g ms" % (s * 1e3)
    return "%.3g us" % (s * 1e6)


def print_pace(pc, p2, cc):
    print("\n[PACE 처방]")
    print("  인코딩 등급: %s — %s" % (pc["grade"], pc["grade_why"]))
    print("  권고 플랫폼: %s" % pc["recommend"])
    for name, ok, note in pc["platforms"]:
        print("      %-16s %-8s %s" % (name, ok, note))
    r = pc["run"]
    if r:
        print("  실행 설정  : 변형 %s / p=%d / 워름eps %s / backend %s"
              % (r["variant"], r["layers"], r["warm_eps"], r["backend"]))
        print("               샷 %s (최적 상태 %d회 기대) — 실기 예측 성공확률"
              " %.2f~%.2f%%"
              % (format(r["shots"], ","), TARGET_HITS,
                 r["pred_lo"] * 100, r["pred_hi"] * 100))
        print("               예측은 무잡음값 x 감쇠계수 %.2f~%.2f (파스칼 실측)."
              " 벗어나면 모형의 한계로 기록한다."
              % NOISE_L)
    else:
        print("  실행 설정  : 없음 (성공확률 미측정)")

    # ── 고전 대비 — 판정의 근거 ────────────────────────────────────────
    print("  고전 대비  :")
    print("      고전(MILP)  %s   (%d회 중앙값, 첫 회 %s 는 예열이라 버림)"
          % (_ms(cc["t_milp"]), cc["repeat"] - 1, _ms(cc["t_milp_first"])))
    if cc.get("t_quantum") is not None:
        print("      양자        %s   (%s샷 x %s/샷)"
              % (_ms(cc["t_quantum"]), format(cc["shots"], ","),
                 _ms(cc["shot_seconds"])))
        print("      -> 고전이 %s배 빠르다   ※ 샷 시간은 <가정>이다"
              " (파스칼 실측으로 교체 예정)" % _x(cc["ratio"]))
    cx = cc.get("crossover", {})
    if cx.get("rows"):
        print("      기록된 교차점 (%s):" % cx["file"])
        for r in cx["rows"]:
            print("        %-24s %s건"
                  % (r.get("definition", "?"),
                     format(int(round(r["n_crossover"])), ",")))
        f = cx.get("fit") or {}
        if f:
            npts = f.get("n_points")
            print("        적합 %s  (a=%.3g, b=%.3f, R2=%.3f%s)%s"
                  % (f.get("form", "?"), f.get("a", float("nan")),
                     f.get("b", float("nan")), f.get("r2", float("nan")),
                     ", 점 %d개" % npts if npts else "",
                     "" if cx.get("fit_ok") else
                     "  ★R2 낮음 — 이 교차점은 신뢰 구간이 넓다"))

    print("  최종 판정  : %s — %s" % (pc["verdict"], pc["verdict_why"]))
    for t in pc.get("triggers", []):
        print("      재검토 조건: %s" % t)

    print("\n  ※ 등급·판정선은 <규약>이지 측정값이 아니다."
          " 파일 상단 상수에 전부 적어 두었다.")
    print("     난이도의 정의는 금액 축(1 - 탐욕/최적)이다."
          " 유동성 축은 gridlock_scan 이 따로 잰다.")


# ============================================================================
# 자가검사 — 알려진 기준값과 대조한다. 항상 돌리고, 결과를 한 줄로 남긴다.
# ============================================================================
def _dig(d, path):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def run_self_check(instance, ctx, p2):
    """KNOWN_VALUES 에 이 인스턴스가 있으면 항목별로 대조한다. 없으면 None."""
    spec = KNOWN_VALUES.get(os.path.basename(instance))
    if not spec:
        return None
    q = p2.get("quantum", {})
    rows = []
    for name, path, want, tol, src in spec:
        # 성공확률 기준값은 p=1 / 워름0.10 조합에서만 뜻이 있다
        if name.startswith("성공확률") and not (
                q.get("available") and q.get("layers") == 1
                and q.get("variant") == "워름0.10"):
            continue
        got = _dig(ctx, path)
        if got is None:
            state = None                      # 측정 자체가 없음 -> SKIP
        else:
            state = abs(float(got) - want) <= tol
        rows.append((name, got, want, state, src))
    return rows


def print_check_table(rows):
    print("[자가검사] 알려진 값과 항목별 대조 (출처: 인수인계 부록)")
    for name, got, want, state, src in rows:
        if state is None:
            g, mark = "없음      ", "SKIP"   # 한글2자(폭4)+공백6 = 폭10, %-10.5g 와 정렬
        else:
            g, mark = "%-10.5g" % float(got), ("PASS" if state else "★FAIL")
        print("  %-22s 측정 %s 기대 %-8.5g %-6s %s"
              % (name, g, want, mark, src))
    if any(r[3] is None for r in rows):
        print("  ※ SKIP 은 실패가 아니라 해당 값을 측정할 수 없었다는 뜻이다.")
        print("     격자 관련 항목은 pulser 가 설치돼 있어야 측정된다 —")
        print("     `pip install -r requirements.txt` 로 설치하면 전부 측정된다.")


def print_check_summary(rows, audit_ok):
    """★ 화면 마지막 한 줄 — 이 실행의 값들이 검증됐다는 표시."""
    if rows:
        n_pass = sum(1 for r in rows if r[3] is True)
        n_fail = sum(1 for r in rows if r[3] is False)
        n_skip = sum(1 for r in rows if r[3] is None)
        if n_fail == 0 and n_skip == 0:
            print("[자가검사] %d개 항목 전부 통과 — 인수인계 부록의 기준값과"
                  " 일치한다 (항목별 확인: --self-check)" % len(rows))
        elif n_fail == 0:
            print("[자가검사] %d개 통과 / 실패 0 / 건너뜀 %d — 측정된 항목은"
                  " 전부 기준값과 일치한다." % (n_pass, n_skip))
            print("           건너뛴 항목은 pulser 미설치 때문이며 실패가 아니다"
                  " (`pip install -r requirements.txt`).")
        else:
            print("[자가검사] ★ 실패 %d개 (통과 %d / 건너뜀 %d) — --self-check 로"
                  " 어느 항목인지 확인할 것" % (n_fail, n_pass, n_skip))
    elif audit_ok is True:
        print("[자가검사] 이 인스턴스의 기준값 목록은 없다."
              " 정답지(audit.e_best) 대조는 일치.")
    elif audit_ok is False:
        print("[자가검사] ★ 정답지(audit.e_best) 불일치.")
    else:
        print("[자가검사] 이 인스턴스에는 기준값도 정답지(audit)도 없다."
              " 대조하지 못했다.")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Problem Spectroscopy 3탐침 + PACE 처방")
    ap.add_argument("--instance", default="shock_instance.json")
    ap.add_argument("--angles", default="ionq_shock_s30.json")
    ap.add_argument("--launch-result", default="ionq_launch_result.json",
                    help="기록된 클라우드 실행 결과 (읽기만 한다)")
    ap.add_argument("--crossover", default="crossover_result_v2.json",
                    help="기록된 교차점 계산 결과 (읽기만 한다). v2 는 예열"
                         " 이상치를 제거한 판이다 — v1 은 R^2 0.178 이었다")
    ap.add_argument("--shot-seconds", type=float, default=SHOT_SECONDS,
                    help="샷 하나에 걸리는 시간. ★실측이 아니라 가정이다")
    ap.add_argument("--variant", default=None, help="생략하면 각도 파일의 최고 변형")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--max-qubits", type=int, default=24,
                    help="전수 계산 상한. 넘으면 중단한다")
    ap.add_argument("--self-check", action="store_true",
                    help="shock_instance.json 의 알려진 값과 대조")
    ap.add_argument("--json", default=None, help="결과를 이 경로에 저장")
    args = ap.parse_args()

    print(BAR)
    print("Q-settle 진단 — Problem Spectroscopy 3탐침 + PACE 처방")
    print(BAR)

    inst, W, raw = load_instance(args.instance)
    Q_sym, const, npay, n, _ = C.build_qubo(inst, W)
    if n > args.max_qubits:
        sys.exit("FAIL: %d큐빗 > 상한 %d. 전수 계산이 감당 못 한다." %
                 (n, args.max_qubits))

    ref = C.exact_reference(inst, W)
    print("\n[인스턴스] %s" % args.instance)
    print("  은행 %d / 결제 %d / 큐빗 %d (결제 %d + 슬랙 %d) / weights %s"
          % (len(inst.banks), npay, n, npay, n - npay, W))
    print("  최적 금액 %.1f / 최적 에너지 %.3f / 찍기 기준 %.3f"
          % (ref["best_settle"], ref["e_best"], ref["e_rand"]))
    aud = raw.get("audit", {})
    audit_ok = None
    if aud.get("e_best") is not None:
        d = abs(float(ref["e_best"]) - float(aud["e_best"]))
        audit_ok = bool(d < 1e-6)
        print("  정답지 대조 %s (계산 %.3f / audit %.3f)"
              % ("일치" if audit_ok else "★불일치", ref["e_best"],
                 float(aud["e_best"])))

    # 전수 점수표는 한 번만 만들어 탐침 2·3 이 공유한다
    diag = G.qubo_diag(Q_sym, const, n)
    opt_mask = diag <= diag.min() + 1e-6

    print(SUB)
    p1, Qg, flips, constg = probe1(Q_sym, const, n)
    p2 = probe2(inst, Q_sym, const, n, npay, diag, opt_mask, ref, args)
    p3 = probe3(Q_sym, diag, opt_mask)
    print_probe1(p1, n)
    print_probe2(p2)
    print_probe3(p3, n)
    print(SUB)
    cc = classical_compare(inst, p2, args)
    pc = pace(p1, p2, p3, cc, n, npay, args)
    print_pace(pc, p2, cc)

    checks = run_self_check(args.instance,
                            dict(ref=ref, p1=p1, p2=p2, p3=p3), p2)
    if args.self_check and checks:
        print(SUB)
        print_check_table(checks)

    if args.json:
        json.dump(dict(instance=args.instance, qubits=n, npay=npay,
                       weights=list(W), reference={k: v for k, v in ref.items()
                                                   if k != "best_x"},
                       probe1=p1, probe2=p2, probe3=p3,
                       classical=cc, pace=pc,
                       self_check=[dict(name=a, got=b, want=c, pass_=d,
                                        source=e) for a, b, c, d, e
                                   in (checks or [])]),
                  open(args.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1, default=str)
        print("\n저장: %s" % args.json)

    print(SUB)
    print_check_summary(checks, audit_ok)
    print(BAR)


if __name__ == "__main__":
    main()
