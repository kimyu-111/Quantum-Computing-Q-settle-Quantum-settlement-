# -*- coding: utf-8 -*-
"""make_eps.py — ε-제약 인스턴스 생성 (v8 3-4의 A급 스칼라화)

원리: 유동성 사용량 L = sum_b max(0, 순유출_b) 인데, 잔고가 0인 은행은
      순유출이 항상 0 이하라 L에 기여하지 못한다. 따라서 잔고>0 은행의
      잔고를 e 로 조이면 L <= e 와 동치다. 보조 변수가 필요 없다.

사용:
  python make_eps.py --base shock_instance.json --eps 0 --out shock_eps0.json
"""
import argparse, json, itertools, sys

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="shock_instance.json")
ap.add_argument("--eps", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

r = json.load(open(a.base, encoding="utf-8"))
bal0 = dict(r["balances"])
pays = [(p[0], p[1], p[2]) for p in r["payments"]]
banks = sorted(set(bal0) | {p[0] for p in pays} | {p[1] for p in pays})
pos = [b for b in banks if bal0.get(b, 0) > 0]
Lmax = sum(bal0[b] for b in pos)

print("[원 인스턴스] %s" % a.base)
print("  결제 %d건 / 은행 %d곳 / 잔고>0 은행 %d곳 %s (L 최대 %d)"
      % (len(pays), len(banks), len(pos), pos, Lmax))
if a.eps > Lmax:
    print("  ★ eps=%d 는 L 최대 %d 보다 크다 — 원 문제와 같아진다" % (a.eps, Lmax))


def enumerate_all(bal):
    feas = []
    for m in range(1 << len(pays)):
        net = {b: 0 for b in banks}; A = 0
        for k, (s, t, amt) in enumerate(pays):
            if (m >> k) & 1:
                net[s] += amt; net[t] -= amt; A += amt
        if all(net[b] <= bal.get(b, 0) for b in banks):
            feas.append((m, A, sum(v for v in net.values() if v > 0)))
    return feas


# eps 를 잔고>0 은행에 배분하는 모든 방법 중 최적 A 를 주는 배분을 고른다
best = None
for alloc in itertools.product(*[range(min(bal0[b], a.eps) + 1) for b in pos]):
    if sum(alloc) > a.eps:
        continue
    bal = {b: 0 for b in banks}
    for b, e in zip(pos, alloc):
        bal[b] = e
    fe = enumerate_all(bal)
    if not fe:
        continue
    bA = max(A for _, A, _ in fe)
    if best is None or bA > best[0]:
        best = (bA, dict(bal), fe, alloc)

if best is None:
    print("★ 실행가능 해가 없다"); sys.exit(1)

bA, bal, feas, alloc = best
optL = min(L for _, A, L in feas if A == bA)
opts = [m for m, A, L in feas if A == bA]
single = sum(1 for k in range(len(pays))
             if all((1 << k) == m for m in [1 << k]) and
             pays[k][2] <= bal.get(pays[k][0], 0))

print("\n[eps=%d 조인 잔고] %s   (배분 %s)" % (a.eps, bal, dict(zip(pos, alloc))))
print("  실행가능 조합 %d / 최적 처리금액 %d / 그때 유동성 사용 %d"
      % (len(feas), bA, optL))
print("  최적 결제조합 %d개: %s"
      % (len(opts), [format(m, "0%db" % len(pays)) for m in opts]))
print("  단독 처리 가능 %d건" % single)

out = dict(r)
out["balances"] = bal
out["eps_constraint"] = dict(base=a.base, eps=a.eps, alloc=dict(zip(pos, alloc)),
                             L_max_original=Lmax)
out["audit"] = dict(k_opt=bA, n_feasible=len(feas), single=single,
                    n_opt_combo=len(opts), L_at_opt=optL,
                    best_combo=[format(m, "0%db" % len(pays)) for m in opts])
out["note"] = "eps-constraint instance: L <= %d via balance tightening" % a.eps
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n저장: %s" % a.out)
print("다음: qsrun.py 로 e_best/audit 채우고 -> ionq_shock_exp.py 로 각도 탐색")