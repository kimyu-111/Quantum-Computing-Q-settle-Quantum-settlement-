# SHOCK_GATE_V5
# shock_gate5.py - 확정 규약판
#   Instance(banks, payments, balances, core, meta=None)   payments = (src, dst, amount, delay_w)
#   amounts / delays 는 생성자가 파생 (대입 불가)
#   build_qubo(inst, weights=(1,0,0), penalty=20.0) -> (Q, const, npay, n, _)
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_gate5.py > .\shock_gate5_log.txt 2>&1

import sys, json, collections
import numpy as np
import qs_core as C

TOL = 1e-6
EXP_N, EXP_MIN, EXP_DEG, EXP_GAP = 18, -11.0, 2, 1.5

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
    return np.diag(a_new) + np.triu(Bn, 1), const + float(a @ fv) + 0.5 * float(fv @ B @ fv)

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

raw = json.load(open("shock_instance.json", encoding="utf-8"))
banks = list(raw["banks"])
payments = [tuple(p) for p in raw["payments"]]
balances = dict(raw["balances"])
meta = dict(raw["meta"])
W = tuple(raw.get("weights", (1.0, 0.0, 0.5)))
aud = raw.get("audit", {})

print("=" * 64)
print("STEP 1: Instance(...) + build_qubo, core unknown -> try candidates")
print("  banks=%d payments=%d weights=%s" % (len(banks), len(payments), W))

core_cands = [("all", set(banks)), ("empty", set()), ("list_all", list(banks)),
              ("first3", set(banks[:3])), ("none", None)]
Q = const = None; recipe = None; inst_ok = None
for cn, cv in core_cands:
    try:
        inst = C.Instance(banks, payments, balances, cv, meta)
    except Exception as e:
        print("  core=%-9s Instance() -> %s" % (cn, safe(repr(e))[:110])); continue
    print("  core=%-9s built. amounts=%s delays=%s"
          % (cn, safe(getattr(inst, "amounts", None))[:40], safe(getattr(inst, "delays", None))[:40]))
    for call, args in (("w+pen", (inst, W, 20.0)), ("w", (inst, W))):
        try:
            res = C.build_qubo(*args)
        except Exception as e:
            print("    %-6s build_qubo -> %s" % (call, safe(repr(e))[:110])); continue
        Qc = pick_Q(res)
        if Qc is None:
            print("    %-6s -> no matrix" % call); continue
        cc = pick_const(res, Qc)
        m0, dg, _, gp, _ = summ(all_energies(Qc, cc))
        nf, _ = negfrac(Qc)
        fit = (Qc.shape[0] == EXP_N and dg == EXP_DEG and abs(gp - EXP_GAP) < 1e-4
               and abs(m0 - EXP_MIN) < 1e-4)
        print("    %-6s -> n=%d min=%.3f deg=%d gap=%.3f negf=%.3f %s"
              % (call, Qc.shape[0], m0, dg, gp, nf, "<< MATCH" if fit else ""))
        if fit:
            Q, const, inst_ok = Qc, cc, inst
            recipe = dict(core=cn, call=call, weights=list(W),
                          penalty=(20.0 if call == "w+pen" else "default"))
            break
    if Q is not None: break

if Q is None:
    print("STEP1 FAIL. Paste whole log.")
    sys.exit(1)

n = Q.shape[0]
E = all_energies(Q, const)
emin, deg, e2, gap, ties = summ(E)
nf, ntot = negfrac(Q)
print("  recipe:", json.dumps(recipe))
print("  n=%d min=%.6f deg=%d gap=%.6f negfrac=%.3f nonzero=%d" % (n, emin, deg, gap, nf, ntot))
print("  optimal states (var0 left):", [bits(i, n) for i in ties[:4]])
print("  audit: e_best=%s k_opt=%s single=%s n_feasible=%s violation=%s"
      % (aud.get("e_best"), aud.get("k_opt"), aud.get("single"),
         aud.get("n_feasible"), aud.get("violation")))
bx = aud.get("best_x")
if bx:
    try:
        print("  feasible(best_x)=%s total_violation=%s raw_objectives=%s"
              % (safe(C.feasible(inst_ok, bx)), safe(C.total_violation(inst_ok, bx)),
                 safe(C.raw_objectives(inst_ok, bx))[:80]))
    except Exception as e:
        print("  audit fn check skipped:", safe(repr(e))[:100])
try:
    print("  milp_best_settle ->", safe(C.milp_best_settle(inst_ok))[:160])
except Exception as e:
    print("  milp skipped:", safe(repr(e))[:100])

np.savez("shock_qubo.npz", Q=Q, const=np.array([const]))
json.dump(recipe, open("shock_build_recipe.json", "w"), indent=1)
print("GATE STEP1: PASS -> shock_qubo.npz + shock_build_recipe.json")

print("=" * 64)
print("STEP 2: gauge")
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
    same = np.allclose(np.sort(E), np.sort(all_energies(Qg, cg)), atol=1e-6)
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
print("=" * 64)