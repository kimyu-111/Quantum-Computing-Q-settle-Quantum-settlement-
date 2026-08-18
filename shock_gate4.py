# SHOCK_GATE_V4
# shock_gate4.py - Instance 객체 직접 조립판
#   Instance fields: amounts, balances, banks, core, delays, meta, payments
#   JSON payments = [src, dst, amount, delay_w] -> payments/amounts/delays 로 분해
#   core 는 JSON 에 없음 -> 후보 여러 개를 지문으로 판정
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_gate4.py > .\shock_gate4_log.txt 2>&1

import os, sys, json, copy, inspect, collections, itertools
import numpy as np
import qs_core as C

TOL = 1e-6
EXP_N, EXP_MIN, EXP_DEG, EXP_GAP = 18, -11.0, 2, 1.5
FIELDS = ["amounts", "balances", "banks", "core", "delays", "meta", "payments"]

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

def all_energies(Q, const):
    n = Q.shape[0]; N = 1 << n; E = np.empty(N); ar = np.arange(n)
    for s in range(0, N, 65536):
        idx = np.arange(s, min(N, s + 65536), dtype=np.int64)
        X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
        E[s:s + len(idx)] = (X @ Q * X).sum(1) + const
    return E

def summ(E):
    emin = float(E.min()); ties = np.where(E < emin + TOL)[0]
    ab = E[E > emin + TOL]; e2 = float(ab.min()) if ab.size else float("nan")
    return emin, len(ties), e2, e2 - emin, ties

def bits(i, n):
    return "".join(str((int(i) >> k) & 1) for k in range(n))

def offdiag_of(Q):
    B = Q + Q.T
    return B - np.diag(np.diag(B))

def negfrac(Q):
    b = offdiag_of(Q)[np.triu_indices(Q.shape[0], 1)]
    nz = np.abs(b) > 1e-9
    return float((b < -1e-9).sum()) / max(int(nz.sum()), 1), int(nz.sum())

def coloring(Boff):
    n = Boff.shape[0]; color = -np.ones(n, int); parent = -np.ones(n, int)
    for s0 in range(n):
        if color[s0] != -1: continue
        color[s0] = 0; dq = collections.deque([s0])
        while dq:
            u = dq.popleft()
            for v in range(n):
                if v == u or abs(Boff[u, v]) <= 1e-9: continue
                want = color[u] ^ (1 if Boff[u, v] < 0 else 0)
                if color[v] == -1:
                    color[v] = want; parent[v] = u; dq.append(v)
                elif color[v] != want:
                    return False, color, (u, v), parent
    return True, color, None, parent

def find_cycle(parent, bad):
    u, v = bad
    def up(x):
        p = [x]
        while parent[p[-1]] != -1: p.append(parent[p[-1]])
        return p
    pu, pv = up(u), up(v); su = set(pu)
    anc = next(x for x in pv if x in su)
    return pu[:pu.index(anc) + 1] + list(reversed(pv[:pv.index(anc)]))

def my_gauge(Q, const, f):
    a = Q.diagonal().astype(float); B = offdiag_of(Q); fv = f.astype(float)
    a_new = (1.0 - 2.0 * fv) * (a + B @ fv)
    Bn = np.where(f[:, None] != f[None, :], -B, B)
    c_new = const + float(a @ fv) + 0.5 * float(fv @ B @ fv)
    return np.diag(a_new) + np.triu(Bn, 1), c_new

def pick_Q(res):
    for it in (res if isinstance(res, (tuple, list)) else [res]):
        try: a = np.asarray(it, dtype=float)
        except Exception: continue
        if a.ndim == 2 and a.shape[0] == a.shape[1] >= 2: return a
    return None

def pick_const(res, Q):
    if not isinstance(res, (tuple, list)): return 0.0
    for it in res[1:]:
        if isinstance(it, (int, float)) and not isinstance(it, bool):
            if not (isinstance(it, int) and it == Q.shape[0]): return float(it)
    return 0.0

print("=" * 64)
print("STEP 0: reference Instance field shapes")
ref = C.gen_instance(n_banks=4, core_frac=0.5, seed=0)
print("  type:", type(ref).__name__, "| module:", type(ref).__module__)
try:
    print("  __init__:", safe(inspect.signature(type(ref).__init__)))
except Exception as e:
    print("  __init__ sig unavailable:", safe(repr(e))[:80])
for f in FIELDS:
    v = getattr(ref, f, "<missing>")
    print("  %-10s %-12s %s" % (f, type(v).__name__, safe(v)[:150]))

raw = json.load(open("shock_instance.json", encoding="utf-8"))
pay_raw = raw["payments"]
print("  json payments (%d):" % len(pay_raw))
for i, p in enumerate(pay_raw):
    print("    %2d %s" % (i, safe(p)))
print("  json balances:", safe(raw["balances"]))
print("  json meta:", safe(raw["meta"]))
print("  json audit:", safe(raw.get("audit")))

banks = list(raw["banks"])
amounts = [p[2] for p in pay_raw]
delays_w = [p[3] for p in pay_raw]
W = tuple(raw.get("weights", (1.0, 0.0, 0.5)))

pay_variants = [
    ("pairs_name", [(p[0], p[1]) for p in pay_raw]),
    ("pairs_idx", [(banks.index(p[0]), banks.index(p[1])) for p in pay_raw]),
    ("full4", [list(p) for p in pay_raw]),
    ("triple_name", [(p[0], p[1], p[2]) for p in pay_raw]),
]
delay_variants = [("w", list(delays_w)),
                  ("zeros", [0.0] * len(pay_raw)),
                  ("backlog01", [1.0 if d and d > 1.0 else 0.0 for d in delays_w])]
core_variants = [("all", set(banks)), ("list", list(banks)), ("empty", set())]

print("=" * 64)
print("STEP 1: assemble Instance and match fingerprint (n=18, min=-11, deg=2, gap=1.5)")
Q = const = None; recipe = None; tried = 0
for (pn, pv), (dn, dv), (cn, cv) in itertools.product(pay_variants, delay_variants, core_variants):
    obj = copy.copy(ref)
    obj.banks = banks
    obj.balances = dict(raw["balances"])
    obj.meta = dict(raw["meta"])
    obj.payments = pv
    obj.amounts = list(amounts)
    obj.delays = dv
    obj.core = cv
    for call, args in ((("inst,w,pen"), (obj, W, 20.0)), (("inst,w"), (obj, W))):
        tried += 1
        try:
            res = C.build_qubo(*args)
        except Exception as e:
            if tried <= 8 or "MATCH" in str(recipe):
                print("  %-11s %-9s %-5s %-10s -> %s" % (pn, dn, cn, call, safe(repr(e))[:80]))
            continue
        Qc = pick_Q(res)
        if Qc is None:
            print("  %-11s %-9s %-5s %-10s -> no matrix" % (pn, dn, cn, call)); continue
        cc = pick_const(res, Qc)
        m0, dg, _, gp, _ = summ(all_energies(Qc, cc))
        nf, _ = negfrac(Qc)
        fit = (Qc.shape[0] == EXP_N and dg == EXP_DEG and abs(gp - EXP_GAP) < 1e-4
               and abs(m0 - EXP_MIN) < 1e-4)
        print("  %-11s %-9s %-5s %-10s -> n=%d min=%.3f deg=%d gap=%.3f negf=%.3f %s"
              % (pn, dn, cn, call, Qc.shape[0], m0, dg, gp, nf, "<< MATCH" if fit else ""))
        if fit:
            Q, const = Qc, cc
            recipe = dict(payments=pn, delays=dn, core=cn, call=call,
                          weights=list(W), penalty=(20.0 if "pen" in call else None))
            inst_final = obj
            break
    if Q is not None: break

if Q is None:
    print("STEP1 FAIL after %d attempts. Paste whole log." % tried)
    sys.exit(1)

n = Q.shape[0]
E = all_energies(Q, const)
emin, deg, e2, gap, ties = summ(E)
nf, ntot = negfrac(Q)
print("  recipe:", json.dumps(recipe))
print("  n=%d min=%.6f deg=%d gap=%.6f negfrac=%.3f nonzero=%d" % (n, emin, deg, gap, nf, ntot))
print("  optimal states (var0 left):", [bits(i, n) for i in ties[:4]])
aud = raw.get("audit", {})
print("  audit cross-check: e_best=%s (ours %.3f) k_opt=%s single=%s n_feasible=%s violation=%s"
      % (aud.get("e_best"), emin, aud.get("k_opt"), aud.get("single"),
         aud.get("n_feasible"), aud.get("violation")))
for fn in ("exact_reference", "brute_truth_full"):
    try:
        print("  %s ->" % fn, safe(getattr(C, fn)(inst_final, W))[:180])
    except Exception as e:
        print("  %s skipped: %s" % (fn, safe(repr(e))[:100]))

np.savez("shock_qubo.npz", Q=Q, const=np.array([const]))
json.dump(recipe, open("shock_build_recipe.json", "w"), indent=1)
print("  saved shock_qubo.npz + shock_build_recipe.json")
print("GATE STEP1: PASS")

print("=" * 64)
print("STEP 2: gauge (qs_core tools + independent check)")
for fn in ("neg_weight_ratio", "check_balance"):
    try:
        print("  %s ->" % fn, safe(getattr(C, fn)(Q))[:160])
    except Exception as e:
        print("  %s failed: %s" % (fn, safe(repr(e))[:120]))

Boff = offdiag_of(Q)
ok, color, bad, parent = coloring(Boff)
print("  independent balanced check:", ok)
if not ok:
    cyc = find_cycle(parent, bad); m = len(cyc)
    signs = ["-" if Boff[cyc[i], cyc[(i + 1) % m]] < 0 else "+" for i in range(m)]
    print("GATE STEP2: FAIL - odd-negative cycle, exact gauge impossible")
    print("  cycle vars:", [int(x) for x in cyc], "| signs:", signs, "| negatives:", signs.count("-"))
    print("  -> IonQ-only today. Deck: tool-selection evidence.")
    sys.exit(2)

results = []
try:
    fl = C._min_neg_flips(Q, restarts=30, seed=0)
    print("  _min_neg_flips ->", safe(fl)[:160])
    Qa, ca = C.apply_flips(Q, const, fl)
    results.append(("qs_core", np.asarray(Qa, float), float(ca), np.asarray(fl).tolist()))
except Exception as e:
    print("  qs_core gauge path failed:", safe(repr(e))[:140])
fm = (color == 1)
Qm, cm = my_gauge(Q, const, fm)
results.append(("independent", Qm, cm, fm.astype(int).tolist()))

best = None
for tag, Qg, cg, fl in results:
    Eg = all_energies(Qg, cg)
    same = np.allclose(np.sort(E), np.sort(Eg), atol=1e-6)
    b = offdiag_of(Qg)[np.triu_indices(n, 1)]
    neg = int((b < -1e-9).sum()); pos = b[np.abs(b) > 1e-9]
    print("  [%-11s] spectrum=%s neg=%d pos=[%.3f, %.3f] dyn=%.1f"
          % (tag, same, neg, pos.min(), pos.max(), pos.max() / max(pos.min(), 1e-12)))
    if same and neg == 0 and best is None:
        best = (tag, Qg, cg, fl)

if best is None:
    print("GATE STEP2: FAIL - no valid gauge output. Paste this log.")
    sys.exit(2)

tag, Qg, cg, fl = best
np.savez("shock_qubo_gauged.npz", Q=Qg, const=np.array([cg]), flip=np.array(fl))
json.dump(dict(source=tag, n=int(n), min_energy=emin, degeneracy=int(deg), gap=gap,
               neg_frac_before=nf, flip=list(np.asarray(fl).tolist()), recipe=recipe,
               note="measured y -> problem x via qs_core.decode_flips(bits, flip)"),
          open("shock_gauge_report.json", "w"), indent=1)
print("GATE STEP2: PASS via %s -> shock_qubo_gauged.npz + shock_gauge_report.json" % tag)
print("  next: paste log -> STEP 3 atom placement.")
print("=" * 64)