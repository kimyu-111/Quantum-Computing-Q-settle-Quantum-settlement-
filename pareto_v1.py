# -*- coding: utf-8 -*-
# PARETO_V1 — 본선 데이터 파레토 프론티어 측정
# 축: A = 처리 금액(최대화) / L = 유동성 사용(최소화, 은행별 순유출의 양수부 합)
import json, ast, itertools
from fractions import Fraction

# ---------- 공통 ----------
def analyze(payments, balances):
    banks = sorted({p[0] for p in payments} | {p[1] for p in payments} | set(balances))
    n = len(payments); feas = []
    for m in range(1 << n):
        net = {b: 0 for b in banks}; A = 0
        for k, (a, b, amt) in enumerate(payments):
            if (m >> k) & 1:
                net[a] += amt; net[b] -= amt; A += amt
        if all(net[b] <= balances.get(b, 0) for b in banks):
            feas.append((m, A, sum(v for v in net.values() if v > 0)))
    pts = {}
    for m, A, L in feas:
        pts.setdefault((A, L), []).append(m)
    front = sorted([p for p in pts
                    if not any(q[0] >= p[0] and q[1] <= p[1] and q != p for q in pts)],
                   key=lambda t: (t[1], t[0]))
    return feas, front, pts

def supported(front):
    """(L,A) 평면 위쪽 오목 껍질 위의 점 = 가중합(단일 스칼라화)으로 도달 가능한 점"""
    if len(front) <= 2:
        return set(front)
    hull = []
    for A, L in front:                      # L 오름차순
        while len(hull) >= 2:
            (l1, a1), (l2, a2) = hull[-2], hull[-1]
            if (a2 - a1) * (L - l2) <= (A - a2) * (l2 - l1):
                hull.pop()
            else:
                break
        hull.append((L, A))
    return {(a, l) for l, a in hull}

def hypervolume(front, L_ref):
    area = 0; prevA = 0
    for A, L in front:
        area += (A - prevA) * (L_ref - L); prevA = A
    return area

def weightsum_recover(feas, lam):
    """가중합 A - lam*L 최대화가 고르는 점"""
    best = max(feas, key=lambda t: (t[1] - lam * t[2]))
    return (best[1], best[2])

# ---------- 인스턴스 로드 ----------
RI = ast.literal_eval(open("real_instances_block.txt", encoding="utf-8").read())
sh = json.load(open("shock_instance.json", encoding="utf-8"))
st = json.load(open("shock_stress70.json", encoding="utf-8"))

CASES = []
for r in RI:
    CASES.append(dict(name=r["name"], src="퀀델라12",
                      pays=[tuple(p) for p in r["payments"]], bal=dict(r["liquidity"]),
                      chk_opt=r["optimal"], diff=r["difficulty"]))
CASES.append(dict(name="평시18q", src="IonQ 1차",
                  pays=[(p[0], p[1], p[2]) for p in sh["payments"]], bal=dict(sh["balances"]),
                  chk_opt=11, diff=None))
CASES.append(dict(name="장애20q", src="IonQ 2차",
                  pays=[(p[0], p[1], p[2]) for p in st["payments"]], bal=dict(st["balances"]),
                  chk_opt=16, diff=None))

# ---------- 측정 ----------
print("=" * 96)
print("파레토 프론티어 — 14개 인스턴스 전수 열거")
print("=" * 96)
print("%-10s %-8s %6s %8s %6s %6s %7s %9s" %
      ("인스턴스", "출처", "난이도", "실행가능", "프론티어", "지지", "비지지", "최적검증"))
rows = []
for c in CASES:
    feas, front, pts = analyze(c["pays"], c["bal"])
    sup = supported(front)
    unsup = [p for p in front if p not in sup]
    bestA = max(A for _, A, _ in feas)
    ok = "일치" if bestA == c["chk_opt"] else "★불일치 %s" % bestA
    d = "%.1f%%" % (c["diff"] * 100) if c["diff"] is not None else "—"
    print("%-10s %-8s %6s %8d %6d %6d %7d %9s" %
          (c["name"], c["src"], d, len(feas), len(front), len(sup), len(unsup), ok))
    rows.append(dict(c=c, feas=feas, front=front, sup=sup, unsup=unsup, pts=pts, bestA=bestA))
    assert bestA == c["chk_opt"], "검증 실패: %s" % c["name"]

tf = sum(len(r["front"]) for r in rows); ts = sum(len(r["sup"]) for r in rows)
print("-" * 96)
print("합계: 프론티어 %d점 = 지지 %d + 비지지 %d  →  가중합이 원리적으로 못 닿는 점 %.1f%%"
      % (tf, ts, tf - ts, 100 * (tf - ts) / tf))

# ---------- 가중합 스윕 대 ε-제약 ----------
print("\n" + "=" * 96)
print("가중합 스윕이 실제로 몇 점을 회수하는가 (lam 0~50, 501단계)")
print("=" * 96)
print("%-10s %8s %8s %8s   %s" % ("인스턴스", "프론티어", "가중합", "회수율", "가중합이 놓친 점 (A, L)"))
tot_f = tot_w = 0
for r in rows:
    got = {weightsum_recover(r["feas"], lam / 10.0) for lam in range(0, 501)}
    got &= set(r["front"])
    miss = [p for p in r["front"] if p not in got]
    tot_f += len(r["front"]); tot_w += len(got)
    print("%-10s %8d %8d %7.0f%%   %s" %
          (r["c"]["name"], len(r["front"]), len(got), 100 * len(got) / len(r["front"]),
           miss[:4] if miss else "—"))
print("-" * 96)
print("전체 회수율: %d / %d = %.1f%%" % (tot_w, tot_f, 100 * tot_w / tot_f))

json.dump([{"name": r["c"]["name"], "front": r["front"], "sup": sorted(r["sup"]),
            "unsup": r["unsup"], "nfeas": len(r["feas"])} for r in rows],
          open("pareto_all.json", "w"), ensure_ascii=False)
print("\n저장: pareto_all.json")
