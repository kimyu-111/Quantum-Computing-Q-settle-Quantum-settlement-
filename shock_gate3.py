# SHOCK_GATE_V3
# shock_gate3.py - 교착 인스턴스 파스칼 게이트 (qs_core 실제 API 반영판)
#   확정 규약: C.build_qubo(inst, weights) -> (Q, const, npay, n, _)   [qsrun.py:76]
#   게이지는 qs_core 자체 도구(check_balance / _min_neg_flips / apply_flips) 사용 + 독립 교차검증
# 실행:
#   cd C:\Users\kimyo\Desktop\qsettle
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_gate3.py > .\shock_gate3_log.txt 2>&1

import os, sys, json, types, inspect, collections, dataclasses
import numpy as np
import qs_core as C

TOL = 1e-6
EXP_N, EXP_MIN, EXP_DEG, EXP_GAP, EXP_NEGF = 18, -11.0, 2, 1.5, 0.436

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
    above = E[E > emin + TOL]; e2 = float(above.min()) if above.size else float("nan")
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
    a = Q.diagonal().astype(float); Boff = offdiag_of(Q); fv = f.astype(float)
    a_new = (1.0 - 2.0 * fv) * (a + Boff @ fv)
    Bnew = np.where(f[:, None] != f[None, :], -Boff, Boff)
    c_new = const + float(a @ fv) + 0.5 * float(fv @ Boff @ fv)
    return np.diag(a_new) + np.triu(Bnew, 1), c_new

def pick_Q(res):
    items = list(res) if isinstance(res, (tuple, list)) else [res]
    for it in items:
        try: a = np.asarray(it, dtype=float)
        except Exception: continue
        if a.ndim == 2 and a.shape[0] == a.shape[1] >= 2: return a
    return None

def pick_const(res, Q):
    if not isinstance(res, (tuple, list)): return 0.0
    for it in res[1:]:
        if isinstance(it, (int, float)) and not isinstance(it, bool):
            if not (isinstance(it, int) and it == Q.shape[0]):
                return float(it)
    return 0.0

def deep_ns(o):
    if isinstance(o, dict): return types.SimpleNamespace(**{k: deep_ns(v) for k, v in o.items()})
    if isinstance(o, list): return [deep_ns(v) for v in o]
    return o

print("=" * 64)
print("STEP 0: instance json + reference instance shape")
raw = json.load(open("shock_instance.json", encoding="utf-8"))
print("  json type:", type(raw).__name__)
if isinstance(raw, dict):
    for k, v in raw.items():
        d = ("list[%d] %s" % (len(v), safe(v[:6]))) if isinstance(v, list) else \
            ("dict[%d] keys=%s" % (len(v), safe(list(v)[:8]))) if isinstance(v, dict) else safe(v)[:70]
        print("    %-16s %s" % (safe(k), d))

ref = None
try:
    ref = C.gen_instance(n_banks=4, core_frac=0.5, seed=0)
    print("  gen_instance -> type:", type(ref).__name__)
    if dataclasses.is_dataclass(ref):
        print("  dataclass fields:", [f.name for f in dataclasses.fields(ref)])
    elif hasattr(ref, "_fields"):
        print("  namedtuple fields:", list(ref._fields))
    elif isinstance(ref, dict):
        print("  dict keys:", safe(list(ref)))
    else:
        print("  attrs:", [a for a in dir(ref) if not a.startswith("_")][:25])
except Exception as e:
    print("  gen_instance failed:", safe(repr(e))[:160])

# weights / penalty 후보
w_json = None
for k in ("weights", "w"):
    if isinstance(raw, dict) and k in raw: w_json = tuple(raw[k]); break
W = [w for w in ([w_json] if w_json else []) + [(1.0, 0.0, 0.5), (1.0, 0.0, 0.0)] if w]
P = [20.0]
if isinstance(raw, dict) and "penalty" in raw: P = [float(raw["penalty"]), 20.0]
print("  weights to try:", W, "| penalty:", P)

# inst 후보 만들기
inner = raw
if isinstance(raw, dict):
    for k in ("inst", "instance", "problem"):
        if isinstance(raw.get(k), dict): inner = raw[k]; break
cands = [("dict", inner), ("SimpleNamespace", deep_ns(inner))]
if ref is not None and not isinstance(ref, dict):
    try:
        fields = [f.name for f in dataclasses.fields(ref)] if dataclasses.is_dataclass(ref) else list(getattr(ref, "_fields", []))
        if fields and isinstance(inner, dict):
            kw = {f: inner[f] for f in fields if f in inner}
            print("  reclass fields matched: %d/%d %s" % (len(kw), len(fields), safe(list(kw))))
            if len(kw) == len(fields):
                cands.append(("same-class", type(ref)(**kw)))
            elif dataclasses.is_dataclass(ref) and kw:
                cands.append(("dataclass-replace", dataclasses.replace(ref, **kw)))
    except Exception as e:
        print("  reclass failed:", safe(repr(e))[:140])

print("=" * 64)
print("STEP 1: build_qubo(inst, weights[, penalty])")
Q = const = None; recipe = None
for tag, inst in cands:
    for w in W:
        for pen in P:
            for call, args in (("(inst,w,pen)", (inst, w, pen)), ("(inst,w)", (inst, w))):
                try:
                    res = C.build_qubo(*args)
                except Exception as e:
                    print("  %-18s %-14s w=%s pen=%s -> %s" % (tag, call, w, pen, safe(repr(e))[:110]))
                    continue
                Qc = pick_Q(res)
                if Qc is None:
                    print("  %-18s %-14s -> no matrix" % (tag, call)); continue
                cc = pick_const(res, Qc)
                E0 = all_energies(Qc, cc)
                m0, dg, _, gp, _ = summ(E0)
                nf, _ = negfrac(Qc)
                fit = (Qc.shape[0] == EXP_N and dg == EXP_DEG and abs(gp - EXP_GAP) < 1e-4
                       and abs(m0 - EXP_MIN) < 1e-4)
                print("  %-18s %-14s w=%s pen=%s -> n=%d min=%.3f deg=%d gap=%.3f negf=%.3f %s"
                      % (tag, call, w, pen, Qc.shape[0], m0, dg, gp, nf, "<< MATCH" if fit else ""))
                if fit:
                    Q, const = Qc, cc
                    recipe = dict(inst_form=tag, call=call, weights=list(w), penalty=pen)
                if Q is not None: break
            if Q is not None: break
        if Q is not None: break
    if Q is not None: break

if Q is None:
    print("STEP1 FAIL: no combination matched. Paste whole log.")
    sys.exit(1)

n = Q.shape[0]
E = all_energies(Q, const)
emin, deg, e2, gap, ties = summ(E)
nf, ntot = negfrac(Q)
print("  MATCH recipe:", json.dumps(recipe))
print("  n=%d min=%.6f deg=%d gap=%.6f negfrac=%.3f nonzero=%d" % (n, emin, deg, gap, nf, ntot))
print("  optimal states (var0 left):", [bits(i, n) for i in ties[:4]])
try:
    er = C.exact_reference(cands[[c[0] for c in cands].index(recipe["inst_form"])][1],
                           tuple(recipe["weights"]))
    print("  exact_reference ->", safe(er)[:200])
except Exception as e:
    print("  exact_reference skipped:", safe(repr(e))[:120])
np.savez("shock_qubo.npz", Q=Q, const=np.array([const]))
json.dump(recipe, open("shock_build_recipe.json", "w"), indent=1)
print("  saved shock_qubo.npz + shock_build_recipe.json")
print("GATE STEP1: PASS")

print("=" * 64)
print("STEP 2: gauge (qs_core tools + independent check)")
try:
    print("  neg_weight_ratio:", C.neg_weight_ratio(Q))
except Exception as e:
    print("  neg_weight_ratio failed:", safe(repr(e))[:120])
try:
    cb = C.check_balance(Q)
    print("  qs_core check_balance ->", safe(cb)[:200])
except Exception as e:
    cb = None
    print("  check_balance failed:", safe(repr(e))[:140])

Boff = offdiag_of(Q)
ok, color, bad, parent = coloring(Boff)
print("  independent balanced check:", ok)
if not ok:
    cyc = find_cycle(parent, bad); m = len(cyc)
    signs = ["-" if Boff[cyc[i], cyc[(i + 1) % m]] < 0 else "+" for i in range(m)]
    print("GATE STEP2: FAIL - odd-negative cycle, exact gauge impossible")
    print("  cycle vars:", cyc, "| signs:", signs, "| negatives:", signs.count("-"))
    print("  -> IonQ-only today. Deck: tool-selection evidence.")
    sys.exit(2)

f_mine = (color == 1)
flips = None
try:
    flips = C._min_neg_flips(Q, restarts=30, seed=0)
    print("  _min_neg_flips ->", safe(flips)[:160])
except Exception as e:
    print("  _min_neg_flips failed:", safe(repr(e))[:140])

results = []
if flips is not None:
    try:
        Qa, ca = C.apply_flips(Q, const, flips)
        results.append(("qs_core", np.asarray(Qa, float), float(ca), flips))
    except Exception as e:
        print("  apply_flips failed:", safe(repr(e))[:140])
Qm, cm = my_gauge(Q, const, f_mine)
results.append(("independent", Qm, cm, f_mine.astype(int).tolist()))

best = None
for tag, Qg, cg, fl in results:
    Eg = all_energies(Qg, cg)
    same = np.allclose(np.sort(E), np.sort(Eg), atol=1e-6)
    b = offdiag_of(Qg)[np.triu_indices(n, 1)]
    neg = int((b < -1e-9).sum())
    pos = b[np.abs(b) > 1e-9]
    print("  [%s] spectrum_preserved=%s negatives=%d pos_range=[%.3f, %.3f] dyn=%.1f"
          % (tag, same, neg, pos.min(), pos.max(), pos.max() / max(pos.min(), 1e-12)))
    if same and neg == 0 and best is None:
        best = (tag, Qg, cg, fl)

if best is None:
    print("GATE STEP2: FAIL - no valid gauge output. Paste this log.")
    sys.exit(2)

tag, Qg, cg, fl = best
np.savez("shock_qubo_gauged.npz", Q=Qg, const=np.array([cg]), flip=np.array(fl))
json.dump(dict(source=tag, n=int(n), min_energy=emin, degeneracy=int(deg), gap=gap,
               neg_frac_before=nf, flip=list(np.asarray(fl).tolist()),
               recipe=recipe,
               note="measured y -> problem x via qs_core.decode_flips(bits, flip)"),
          open("shock_gauge_report.json", "w"), indent=1)
print("GATE STEP2: PASS via %s -> shock_qubo_gauged.npz + shock_gauge_report.json" % tag)
print("  next: paste log -> STEP 3 atom placement script.")
print("=" * 64)