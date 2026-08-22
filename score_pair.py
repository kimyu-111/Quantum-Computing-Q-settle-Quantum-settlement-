"""
score_pair.py — 격자 부적합도 통제쌍 채점 (2026-08-22, v2: lift + bootstrap)

지표 정의 (사전선언과 1:1)
  S       = (e_worst - 평균E) / (e_worst - e_best)     높을수록 좋다. 최적만 나오면 1.0
  S_rand  = 균등분포의 S. 전수(2^n)에서 계산한 인스턴스 상수
  lift    = (S_obs - S_rand) / (1 - S_rand)            무작위=0, 최적=1, 무작위 이하<0
  Δlift   = lift(FRIENDLY) - lift(UNFRIENDLY)
  판정     = Δlift 의 bootstrap 95% CI (표본 복원추출 10,000회)

왜 lift 인가 — 함정 22
  두 인스턴스의 에너지 폭이 2033.5 vs 757.5 (2.68배) 라 원점수 직접 비교는
  금지된 비교다(예선 B1↔B2 전례). 무작위 기준점수도 0.6859 vs 0.7086 으로
  이미 0.0227 벌어져 있어, ΔS 는 그만큼 비친화에 유리한 편향을 안고 시작한다.
  lift 는 각 인스턴스를 자기 무작위 기준과 최적 상한으로 정규화해 이를 상쇄한다.

정합 게이트 (검사 함수 = 채점 함수)
  이 스크립트의 전수 에너지와 cloud1_fetch.score_counts 의 energy_score 가
  같은 값을 내는지 실행 시마다 무작위 표본으로 대조한다. 어긋나면 즉시 중단.
  (span_check.py 가 비대각을 2회 세어 틀렸던 사고의 재발 방지 게이트)

사용
  에뮬 채점:  python score_pair.py --in pasqal_..._emu_pair.json
  실기 채점:  python score_pair.py --in pasqal_..._qpu_pair.json --emu-ref pasqal_..._emu_pair.json
"""
import argparse
import json
import sys
from math import comb

import numpy as np

import qs_core as C
import qs_bridge as B
import qs_toy as T

# cloud1_pasqal / cloud1_fetch 는 pulser·pasqal_cloud 를 끌어온다.
# 그 두 패키지가 없는 환경(심사용 최소 설치)에서도 채점은 되어야 하므로
# 실패하면 아래 rebuild_local() 로 같은 순서를 재현한다.
# 두 경로가 같은 결과를 내는지는 정합 게이트와 audit 대조가 보장한다.
try:
    import cloud1_pasqal as CP
    HAVE_CP = True
except Exception:
    CP = None
    HAVE_CP = False
try:
    import cloud1_fetch as CF
    HAVE_CF = True
except Exception:
    CF = None
    HAVE_CF = False

STAGE_SRC = {"FRIENDLY": "shock_friendly.json", "UNFRIENDLY": "shock_unfriendly.json"}


def rebuild_local(stage):
    """cloud1_pasqal.build_stage_problem 의 FRIENDLY/UNFRIENDLY 분기와 동일 순서.
    JSON -> build_qubo -> 정답지 대조 -> to_step_convention -> gauge_transform."""
    import os
    fn = STAGE_SRC.get(stage)
    if fn is None or not os.path.exists(fn):
        sys.exit("★%s 재구성 불가: %s 가 없다" % (stage, fn))
    raw = json.load(open(fn, encoding="utf-8"))
    inst = C.Instance(list(raw["banks"]), [tuple(p) for p in raw["payments"]],
                      dict(raw["balances"]), set(raw["banks"]), dict(raw["meta"]))
    W = tuple(raw["weights"])
    Q, c, npay, n, _ = C.build_qubo(inst, W)
    N = 1 << n
    X = ((np.arange(N)[:, None] >> np.arange(n)) & 1).astype(float)
    E = np.einsum("si,si->s", X @ Q, X) + c
    aud = raw.get("audit", {}).get("e_best")
    if aud is None or abs(float(E.min()) - float(aud)) > 1e-6:
        sys.exit("★%s 정답지 불일치: 계산 %.6f vs audit %s" % (stage, E.min(), aud))
    Qs = B.to_step_convention(Q)
    Q2, fl, resid, c2, meta = B.gauge_transform(Qs, c)
    info = dict(n_qubits=n, seed=stage.lower(), source=fn, weights=list(W),
                friendliness=raw.get("friendliness", {}).get("score"))
    return Q2, c2, info, "로컬 재구성(pulser 없이)"


def build_problem(stage):
    if HAVE_CP:
        return CP.build_stage_problem(stage, None, 12)
    return rebuild_local(stage)

MDE_LIFT = 0.05      # 사전 고정: 에뮬 lift 가 이보다 작으면 실기/에뮬 비율은 '불안정'으로 기록
B_BOOT = 10000
SEED = 20260822


def full_energies(Q, const):
    """qs_toy.qubo_energy 와 동일 규약의 전수 에너지 (step 규약: 비대각 0.5배)."""
    n = Q.shape[0]
    N = 1 << n
    X = ((np.arange(N)[:, None] >> np.arange(n)) & 1).astype(float)
    lin = X @ np.diag(Q)
    off = Q - np.diag(np.diag(Q))
    return lin + 0.5 * np.einsum("si,si->s", X @ off, X) + const


def consistency_gate(Q, const, E, rng):
    """검사 함수(이 파일)와 채점 함수(cloud1_fetch/qs_toy)가 같은 값을 내는가."""
    n = Q.shape[0]
    for k in rng.integers(0, 1 << n, size=16):
        x = np.array([(int(k) >> i) & 1 for i in range(n)], dtype=float)
        ref = T.qubo_energy(Q, x, const)
        if abs(ref - E[int(k)]) > 1e-9:
            sys.exit("★정합 게이트 실패: 상태 %d 에서 검사식 %.6f vs 채점식 %.6f\n"
                     "  이 스크립트를 신뢰할 수 없다 — 수정 전 사용 금지" % (k, E[int(k)], ref))


def bitorder_gate(Q, counts, n, stage):
    """비트순서 검증. QUBO 상 교환해도 행렬이 그대로인 변수쌍은 물리적으로
    구분 불가능하므로 여기확률이 같아야 한다. 정순보다 역순이 더 잘 맞으면
    비트열 해석이 뒤집힌 것이다 (2026-08-22 검증에서 정순 확정)."""
    from itertools import combinations
    occ_f = np.zeros(n); occ_r = np.zeros(n); tot = 0
    for b, v in counts.items():
        bb = str(b).replace(" ", "")
        if len(bb) != n:
            continue
        x = np.array([1.0 if ch == "1" else 0.0 for ch in bb])
        occ_f += x * v; occ_r += x[::-1] * v; tot += v
    if tot == 0:
        return None
    occ_f /= tot; occ_r /= tot
    pairs = []
    for i, j in combinations(range(n), 2):
        P = np.arange(n); P[i], P[j] = j, i
        if np.allclose(Q[np.ix_(P, P)], Q, atol=1e-9):
            pairs.append((i, j))
    if not pairs:  # 완전 교환쌍이 없으면 준동등군으로 대체
        off = Q - np.diag(np.diag(Q)); dg = np.diag(Q)
        sig = {}
        for i in range(n):
            sig.setdefault((round(dg[i], 6), tuple(sorted(np.round(off[i], 6)))), []).append(i)
        for g in sig.values():
            if len(g) > 1:
                pairs += list(combinations(g, 2))
    if not pairs:
        return None
    df = float(np.mean([abs(occ_f[i] - occ_f[j]) for i, j in pairs]))
    dr = float(np.mean([abs(occ_r[i] - occ_r[j]) for i, j in pairs]))
    if dr < df:
        sys.exit("★[%s] 비트순서 경고: 동등 변수쌍 %d개에서 역순이 더 일치한다\n"
                 "   정순 평균편차 %.4f > 역순 %.4f — 채점 규약을 재확인할 것" % (stage, len(pairs), df, dr))
    return dict(pairs=len(pairs), dev_forward=round(df, 4), dev_reverse=round(dr, 4))


def counts_to_energies(counts, E, n):
    """counts(비트열->횟수) -> 표본별 에너지 배열. 규약: b[i] = x[i] (score_counts 와 동일)."""
    vals, dropped = [], 0
    for bits, c in counts.items():
        b = str(bits).replace(" ", "")
        if len(b) != n or any(ch not in "01" for ch in b):
            dropped += int(c)
            continue
        k = sum((b[i] == "1") << i for i in range(n))
        vals.extend([E[k]] * int(c))
    return np.array(vals, dtype=float), dropped


def fisher_two_sided(a, b, c, d):
    n = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c
    def pr(x): return comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)
    p0 = pr(a); tot = 0.0
    for x in range(max(0, c1 - r2), min(r1, c1) + 1):
        px = pr(x)
        if px <= p0 + 1e-12:
            tot += px
    return min(1.0, tot)


def analyze_stage(rec, stage, rng):
    counts = rec.get("counts")
    if not counts:
        sys.exit("★%s 에 counts 가 없다. --wait 없이 제출했다면 cloud1_fetch.py 로 먼저 회수할 것" % stage)
    Q, const, info, note = build_problem(stage)
    if Q is None:
        sys.exit("★%s 재구성 실패: %s" % (stage, note))
    want = rec.get("instance", {}).get("seed")
    if want is not None and info.get("seed") != want:
        sys.exit("★%s 재구성 불일치: 기대 %s / 실제 %s" % (stage, want, info.get("seed")))

    E = full_energies(Q, const)
    consistency_gate(Q, const, E, rng)

    e_best, e_worst = float(E.min()), float(E.max())
    span = e_worst - e_best
    s_rand = float((e_worst - E.mean()) / span)
    bo = bitorder_gate(Q, counts, Q.shape[0], stage)
    samp, dropped = counts_to_energies(counts, E, Q.shape[0])
    if samp.size == 0:
        sys.exit("★%s 유효 표본 0 (버려짐 %d)" % (stage, dropped))

    s_obs = float((e_worst - samp.mean()) / span)
    lift = (s_obs - s_rand) / (1.0 - s_rand)
    hits = int((samp < e_best + 1e-9).sum())

    # 교차 검증: cloud1_fetch.score_counts 와 동일 값이어야 한다
    if HAVE_CF:
        ref = CF.score_counts(counts, Q, const)
        if "error" not in ref and abs(ref["energy_score"] - round(s_obs, 4)) > 5e-4:
            sys.exit("★%s score_counts 대조 실패: %.4f vs %.4f" % (stage, s_obs, ref["energy_score"]))

    return dict(stage=stage, n=int(Q.shape[0]), samples=int(samp.size), dropped=int(dropped),
                e_best=e_best, e_worst=e_worst, span=span, s_rand=round(s_rand, 6),
                energy_score=round(s_obs, 6), lift=round(float(lift), 6),
                success_hits=hits, success_prob=round(hits / samp.size, 6),
                unfitness=rec.get("instance", {}).get("friendliness"),
                bitorder=bo, _samp=samp, _srand=s_rand)


def boot_delta_lift(sf, su, rf, ru, rng):
    """Δlift 의 bootstrap 분포. 각 조건 표본을 독립 복원추출."""
    def lifts(samp, s_rand, e_worst, span):
        idx = rng.integers(0, samp.size, size=(B_BOOT, samp.size))
        means = samp[idx].mean(axis=1)
        s = (e_worst - means) / span
        return (s - s_rand) / (1.0 - s_rand)
    lf = lifts(sf["_samp"], sf["_srand"], sf["e_worst"], sf["span"])
    lu = lifts(su["_samp"], su["_srand"], su["e_worst"], su["span"])
    d = lf - lu
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(d.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--emu-ref", default=None,
                    help="실기 채점 시 비교할 에뮬 결과 JSON (부 예측 2: 실기/에뮬 lift 비율)")
    ap.add_argument("--counts-from", default=None,
                    help="cloud1_fetch.py 출력 JSON. --wait 회수가 실패했을 때 counts 를 여기서 채운다. "
                         "batch id 로 대조하며, 실패 시 stage 이름으로 대조한다")
    ap.add_argument("--out", default=None, help="채점 결과 저장 경로 (기본: <in>_scored.json)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    rep = json.load(open(args.infile, encoding="utf-8"))
    recs = {r["stage"]: r for r in rep.get("stages", [])}
    target = rep.get("target", "?")

    # cloud1_fetch.py 는 out["batches"] 구조라 형식이 다르다. counts 만 옮겨 담는다.
    if args.counts_from:
        fr = json.load(open(args.counts_from, encoding="utf-8"))
        by_batch, by_stage = {}, {}
        for b in fr.get("batches", []):
            if b.get("counts"):
                by_batch[str(b.get("batch"))] = b["counts"]
                by_stage[b.get("stage")] = b["counts"]
        filled = []
        for st, rc in recs.items():
            if rc.get("counts"):
                continue
            bid = str(rc.get("batch"))
            if bid in by_batch:
                rc["counts"] = by_batch[bid]; filled.append("%s(batch)" % st)
            elif st in by_stage:
                rc["counts"] = by_stage[st]; filled.append("%s(stage)" % st)
        if not filled and not any(r.get("counts") for r in recs.values()):
            sys.exit("★%s 에서 가져올 counts 가 없다.\n"
                     "  배치가 아직 DONE 이 아닐 수 있다 — cloud1_fetch.py --watch 60 으로 기다릴 것"
                     % args.counts_from)
        print("counts 보충: %s  <- %s\n" % (", ".join(filled) or "없음", args.counts_from))

    print("=" * 76)
    print("통제쌍 채점 v2 (lift + bootstrap) — %s [target=%s]" % (args.infile, target))
    print("=" * 76)

    res = {}
    for st in ("FRIENDLY", "UNFRIENDLY"):
        if st not in recs:
            sys.exit("★%s 단계가 결과에 없다" % st)
        r = analyze_stage(recs[st], st, rng)
        res[st] = r
        print("\n[%s] 격자 부적합도 %.4f (낮을수록 격자 실현이 정확)" % (st, r["unfitness"]))
        print("    표본 %d (버려짐 %d) / span %.1f / S_rand %.4f" % (r["samples"], r["dropped"], r["span"], r["s_rand"]))
        print("    에너지점수 %.4f -> lift %+.4f / 성공 %d회 (%.2f%%)"
              % (r["energy_score"], r["lift"], r["success_hits"], 100 * r["success_prob"]))
        if r["bitorder"]:
            print("    비트순서 게이트: 동등쌍 %d개 편차 정순 %.4f < 역순 %.4f — 통과"
                  % (r["bitorder"]["pairs"], r["bitorder"]["dev_forward"], r["bitorder"]["dev_reverse"]))

    f, u = res["FRIENDLY"], res["UNFRIENDLY"]
    lo, hi, mean = boot_delta_lift(f, u, None, None, rng)
    print("\n" + "-" * 76)
    print("주 지표  Δlift = lift(친화조건) - lift(비친화조건)")
    print("  점추정 %+.4f / bootstrap 95%% CI [%+.4f, %+.4f]  (%d회 재표집)"
          % (f["lift"] - u["lift"], lo, hi, B_BOOT))
    if lo > 0:
        main_verdict = "친화 우세 — 주 예측 지지"
    elif hi < 0:
        main_verdict = "방향 반전 — 주 예측 반증"
    else:
        main_verdict = "구분 불가 (CI 가 0 포함) — 성공도 실패도 아님, 그대로 기록"
    print("  판정: %s" % main_verdict)

    a, c = f["success_hits"], u["success_hits"]
    pfish = fisher_two_sided(a, f["samples"] - a, c, u["samples"] - c)
    print("\n부 지표  성공확률 %d/%d vs %d/%d — Fisher 양측 p = %.4f"
          % (a, f["samples"], c, u["samples"], pfish))

    ratio_note = None
    if args.emu_ref:
        eref = json.load(open(args.emu_ref, encoding="utf-8"))
        # 이미 채점된 *_scored.json 이면 lift 를 그대로 읽는다.
        # 원본 결과 JSON 이면 counts 가 있어야 재계산할 수 있다.
        prescored = all(isinstance(eref.get(k), dict) and "lift" in eref[k]
                        for k in ("FRIENDLY", "UNFRIENDLY"))
        erecs = {} if prescored else {r["stage"]: r for r in eref.get("stages", [])}
        print("\n부 지표  실기 lift / 에뮬 lift (에뮬이 분모, 사전 밴드 0.3~1.5)")
        ratio_note = {}
        for st in ("FRIENDLY", "UNFRIENDLY"):
            if prescored:
                er = {"lift": eref[st]["lift"]}
            elif not erecs.get(st, {}).get("counts"):
                print("  %-11s 에뮬 참조에 counts 도 채점값도 없다 — 건너뜀 "
                      "(채점된 *_scored.json 을 --emu-ref 로 줄 것)" % st)
                ratio_note[st] = "에뮬 참조 자료 부족"
                continue
            else:
                er = analyze_stage(erecs[st], st, np.random.default_rng(SEED + 1))
            if er["lift"] <= 0:
                line = "에뮬 lift %.4f <= 0 — 무작위 이하, 비율 정의 불가" % er["lift"]
            elif er["lift"] < MDE_LIFT:
                line = ("에뮬 lift %.4f < 최소실질효과 %.2f — 비율 불안정, 해석 보류"
                        % (er["lift"], MDE_LIFT))
            else:
                rt = res[st]["lift"] / er["lift"]
                inb = 0.3 <= rt <= 1.5
                line = "%.4f / %.4f = %.3f배 — %s" % (res[st]["lift"], er["lift"], rt,
                                                      "밴드 안" if inb else "밴드 밖")
            print("  %-11s %s" % (st, line))
            ratio_note[st] = line

    if target == "emu":
        print("\n" + "=" * 76)
        if hi < 0:
            print("집행 판정: ★중단·상의 — 에뮬 Δlift 95% CI 상한이 0 미만 (방향 반전)")
        else:
            print("집행 판정: 100+100 실기 집행 (CI 가 0 을 포함해도 계획대로 — 사전선언 규칙)")
        print("=" * 76)

    outp = args.out or (args.infile.rsplit(".json", 1)[0] + "_scored.json")
    save = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
    save["delta_lift"] = {"point": round(f["lift"] - u["lift"], 6), "ci95": [round(lo, 6), round(hi, 6)],
                          "boot_mean": round(mean, 6), "B": B_BOOT, "seed": SEED}
    save["fisher_p"] = round(pfish, 6)
    save["main_verdict"] = main_verdict
    if ratio_note: save["ratio_vs_emu"] = ratio_note
    json.dump(save, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n저장: %s" % outp)


if __name__ == "__main__":
    main()
