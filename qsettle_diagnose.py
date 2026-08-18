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
ADOPT_P = 0.010           # 성공확률 — 이상이면 채택 (1,000샷에 10회 이상)
HOLD_P = 0.001            # 이상이면 보류, 미만이면 부적합
NOISE_L = (0.15, 0.45)    # 실기 감쇠 계수 범위 (파스칼 실측, 부록 §13-3)
TARGET_HITS = 20          # 실기 샷 수 권고 기준 — 최적 상태 기대 관측 횟수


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
    gx, _ = greedy(inst, "value")
    gv = C.raw_objectives(inst, gx)["settle"]
    best_settle = float(ref["best_settle"])
    out["greedy"] = dict(greedy_settle=gv, best_settle=best_settle,
                         hardness=1.0 - gv / max(best_settle, 1e-9))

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
# PACE 처방 — 측정값에 규약을 적용한다 (규약은 전부 여기 명시)
# ============================================================================
def pace(p1, p2, p3, n, npay, args):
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
        run["shots"] = int(math.ceil(TARGET_HITS / max(ps, 1e-12)))
        run["pred_lo"] = ps * NOISE_L[0]
        run["pred_hi"] = ps * NOISE_L[1]
    # (4) 최종 판정
    if not q.get("available"):
        verdict, vwhy = "판정 보류", "성공확률 미측정 (각도 파일 필요)"
    elif q["success_prob"] >= ADOPT_P:
        verdict, vwhy = "채택", ("무잡음 성공확률 %.2f%% >= %.1f%%"
                                 % (q["success_prob"] * 100, ADOPT_P * 100))
    elif q["success_prob"] >= HOLD_P:
        verdict, vwhy = "보류", ("무잡음 성공확률 %.2f%% — 채택선 %.1f%% 미만"
                                 % (q["success_prob"] * 100, ADOPT_P * 100))
    else:
        verdict, vwhy = "부적합", ("무잡음 성공확률 %.4f%% < %.1f%%"
                                   % (q["success_prob"] * 100, HOLD_P * 100))
    return dict(grade=grade, grade_why=why, platforms=plat, recommend=rec,
                run=run, verdict=verdict, verdict_why=vwhy)


def print_pace(pc, p2):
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
    print("  최종 판정  : %s — %s" % (pc["verdict"], pc["verdict_why"]))
    print("\n  ※ 등급·판정선은 <규약>이지 측정값이 아니다."
          " 파일 상단 상수에 전부 적어 두었다.")
    print("     난이도의 정의는 금액 축(1 - 탐욕/최적)이다."
          " 유동성 축은 gridlock_scan 이 따로 잰다.")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Problem Spectroscopy 3탐침 + PACE 처방")
    ap.add_argument("--instance", default="shock_instance.json")
    ap.add_argument("--angles", default="ionq_shock_s30.json")
    ap.add_argument("--launch-result", default="ionq_launch_result.json",
                    help="기록된 클라우드 실행 결과 (읽기만 한다)")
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
    if aud.get("e_best") is not None:
        d = abs(float(ref["e_best"]) - float(aud["e_best"]))
        print("  정답지 대조 %s (계산 %.3f / audit %.3f)"
              % ("일치" if d < 1e-6 else "★불일치", ref["e_best"],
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
    pc = pace(p1, p2, p3, n, npay, args)
    print_pace(pc, p2)

    if args.self_check:
        print(SUB)
        print("[자가검사] shock_instance.json 의 알려진 값과 대조 (출처: 인수인계 부록)")
        lat = p1.get("lattice", {})
        placed = lat.get("placed", {})
        nan = float("nan")
        checks = [
            ("최적 에너지", float(ref["e_best"]), -11.0, 1e-6, "§24-5"),
            ("게이지 후 음수 결합 수", float(p1["gauge"]["n_neg_left"]), 0.0, 0.5,
             "§25-3"),
            ("음수 결합 비율(개수)", p3["neg_count_ratio"], 0.436, 0.005, "§25-3"),
            ("격자 실현 오차", float(placed.get("rel_error_median", nan)),
             0.97, 0.02, "§25-3"),
            ("축퇴", float(p3["degeneracy"]), 2.0, 0.5, "§25-3"),
            ("준위 간격", p3["level_gap"], 1.5, 1e-6, "§25-3"),
        ]
        q = p2.get("quantum", {})
        if (q.get("available") and q["layers"] == 1
                and q["variant"] == "워름0.10"):
            checks.append(("성공확률 p=1 워름0.10", q["success_prob"], 0.04737,
                           5e-4, "§24-3"))
        allok = True
        for name, got, want, tol, src in checks:
            ok = abs(got - want) <= tol
            allok &= ok
            print("  %-22s 측정 %-10.5g 기대 %-8.5g %-6s %s"
                  % (name, got, want, "PASS" if ok else "★FAIL", src))
        print("  결과: %s" % ("전부 통과" if allok else "★불일치 있음"))

    if args.json:
        json.dump(dict(instance=args.instance, qubits=n, npay=npay,
                       weights=list(W), reference={k: v for k, v in ref.items()
                                                   if k != "best_x"},
                       probe1=p1, probe2=p2, probe3=p3, pace=pc),
                  open(args.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1, default=str)
        print("\n저장: %s" % args.json)
    print(BAR)


if __name__ == "__main__":
    main()
