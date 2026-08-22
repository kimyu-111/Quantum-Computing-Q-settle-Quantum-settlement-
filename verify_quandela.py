# -*- coding: utf-8 -*-
"""verify_quandela.py — 퀀델라 실기 결과를 원자료에서 검증한다.

토큰·크레딧 불필요. 필요 파일: real_instances.py · quandela_v3_result.json
검증 내용
  1. 각 조건의 최빈 비트열을 직접 채점 — 최적해인가, 규칙 위반인가
  2. 요약 통계 상호 정합 (샷당 정답률 = 생존율 x 회수율 등)
  3. 무작위 기준 2 / C(8,3) 재계산
"""
import json, sys
from itertools import combinations
from math import comb
from real_instances import REAL_INSTANCES

R = json.load(open("quandela_v3_result.json", encoding="utf-8"))
SCN = [s for s in REAL_INSTANCES if s["name"] == R["instance"]["name"]][0]


def score(choice, sc):
    banks, pays, liq = sc["banks"], sc["payments"], sc["liquidity"]
    flow = {b: 0 for b in banks}
    for take, (src, dst, amt) in zip(choice, pays):
        if take:
            flow[src] += amt; flow[dst] -= amt
    settled = sum(amt for take, (_, _, amt) in zip(choice, pays) if take)
    viol = sum(max(0, flow[b] - liq[b]) for b in banks)
    return settled, viol


def best_at_k(sc, k):
    pays = sc["payments"]; n = len(pays); bv, b = -1, []
    for idx in combinations(range(n), k):
        ch = tuple(1 if i in idx else 0 for i in range(n))
        s, v = score(ch, sc)
        if v > 0: continue
        if s > bv: bv, b = s, [ch]
        elif s == bv: b.append(ch)
    return bv, b


fail = []
print("=" * 74)
print("퀀델라 실기 검증 — %s / %s" % (R["platform"], R["instance"]["name"]))
print("=" * 74)

vK, setsK = best_at_k(SCN, 3)
N = comb(len(SCN["payments"]), 3)
print("\n[1] 정답지")
print("    전체 최적 %d / 3광자 조건부 최적 %d / 정답 조합 %d개 / 전체 조합 %d"
      % (max(score(tuple(int(c) for c in format(m, "08b")[::-1]), SCN)[0]
             for m in range(256)
             if score(tuple(int(c) for c in format(m, "08b")[::-1]), SCN)[1] == 0),
         vK, len(setsK), N))
if vK != SCN["opt_at_3"]: fail.append("3광자 최적 불일치")
rb = len(setsK) / N
print("    무작위 기준 %d/%d = %.6f  (보고 %.6f) %s"
      % (len(setsK), N, rb, R["random_base"], "OK" if abs(rb - R["random_base"]) < 1e-9 else "FAIL"))
if abs(rb - R["random_base"]) >= 1e-9: fail.append("무작위 기준 불일치")

print("\n[2] 최빈 비트열 직접 채점")
for tag in ("off", "on", "random"):
    r = R["results"][tag]
    s, v = score(r["top1"], SCN)
    sel = [i for i, x in enumerate(r["top1"]) if x]
    is_opt = (v == 0 and s == vK)
    ok = (is_opt == r["top1_hit"])
    if not ok: fail.append("%s top1_hit 불일치" % tag)
    print("    %-7s %s 결제%s 금액%2d 위반%d -> %-12s 보고 %-5s %s"
          % (tag, "".join(map(str, r["top1"])), sel, s, v,
             "최적" if is_opt else ("합법·비최적" if v == 0 else "규칙 위반"),
             r["top1_hit"], "OK" if ok else "FAIL"))

print("\n[3] 요약 통계 상호 정합")
off, on = R["results"]["off"], R["results"]["on"]
checks = [("샷당 정답률 OFF", off["pp"] * off["success"], 0.000141, 2e-6),
          ("샷당 정답률 ON", on["pp"] * on["success"], 0.005622, 2e-6),
          ("Recycling 개선 배수", (on["pp"] * on["success"]) / (off["pp"] * off["success"]), 40.0, 0.5),
          ("생존율 재현도", off["pp"] / R["baseline_v2"]["pp"], 0.95, 0.01)]
for n, a, b, tol in checks:
    ok = abs(a - b) <= tol
    if not ok: fail.append(n)
    print("    %-22s 계산 %-12.6f 보고 %-10s %s" % (n, a, b, "OK" if ok else "FAIL"))

t = off["pp"] ** (1 / 3)
print("\n[4] 투과율 역산")
print("    3광자 생존율 %.8f -> t = %.4f (%.2f%%)   보고서 명시 5.77%%" % (off["pp"], t, 100 * t))
print("    12광자 t^12 = %.3e -> 샘플 1건 %s일 (샷 0.2us)"
      % (t ** 12, format((1 / t ** 12) * 0.2e-6 / 86400, ",.0f")))

print("\n" + "=" * 74)
print("실패 %d건 %s" % (len(fail), fail if fail else ""))
sys.exit(1 if fail else 0)
