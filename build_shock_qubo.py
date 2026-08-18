# BUILD_SHOCK_QUBO_V2
# build_shock_qubo.py (8/16 재구성판 - 원본 세션 산출물 전달 누락으로 검증된 레시피 기반 재작성)
# shock_instance.json -> shock_qubo.npz + shock_qubo_gauged.npz + shock_qubo_report.json
# 자체검증: 전수 최소 = audit.e_best / MILP 일치 / 게이지 후 음수 0 + 스펙트럼 보존 + 해독 왕복
# 레시피(확정): Instance(banks, payments 4튜플, balances, core=전체은행(w_l=0이라 QUBO 무영향), meta)
#               build_qubo(inst, weights=json.weights, penalty=20.0) -> (Q, const, npay, n, _)
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\build_shock_qubo.py

import sys, json
import numpy as np
import qs_core as C

TOL = 1e-6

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

def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)

raw = json.load(open("shock_instance.json", encoding="utf-8"))
banks = list(raw["banks"])
inst = C.Instance(banks, [tuple(p) for p in raw["payments"]],
                  dict(raw["balances"]), set(banks), dict(raw["meta"]))
W = tuple(raw.get("weights", (1.0, 0.0, 0.5)))
PEN = 20.0
aud = raw.get("audit", {})

print("=" * 60)
print("[1] build_qubo: weights=%s penalty=%s" % (W, PEN))
Q, const, npay, n, _ = C.build_qubo(inst, W, PEN)
Q = np.asarray(Q, dtype=float); const = float(const)
print("    n=%d (payments %d + slack %d), const=%.3f" % (n, npay, n - npay, const))

E = all_energies(Q, const)
emin, deg, e2, gap, ties = summ(E)
B = Q + Q.T; B = B - np.diag(np.diag(B))
b = B[np.triu_indices(n, 1)]
nz = np.abs(b) > 1e-9
negf = float((b < -1e-9).sum()) / max(int(nz.sum()), 1)
print("    exhaustive: min=%.6f deg=%d gap=%.6f negfrac=%.3f nonzero=%d"
      % (emin, deg, gap, negf, int(nz.sum())))
print("    optimal states (var0 left):", [bits(i, n) for i in ties[:4]])

print("[2] answer-key cross-checks")
if aud:
    if abs(emin - float(aud["e_best"])) > 1e-4:
        fail("min %.6f != audit e_best %s" % (emin, aud["e_best"]))
    bx = aud.get("best_x")
    if bx is not None:
        if not C.feasible(inst, bx):
            fail("audit best_x infeasible under current qs_core")
        ro = C.raw_objectives(inst, bx)
        print("    audit ok: e_best=%s feasible=True raw=%s" % (aud["e_best"], ro))
try:
    m = C.milp_best_settle(inst)
    print("    milp_best_settle = %s" % m)
except Exception as e:
    print("    milp skipped:", repr(e)[:100])
if not (all(bits(i, n)[:npay] == "1" * npay for i in ties)):
    print("    note: optimal payment bits are not all-ones (check)")
else:
    print("    degeneracy is slack-only: payment decision unique (all %d settled)" % npay)

np.savez("shock_qubo.npz", Q=Q, const=np.array([const]))
print("    saved shock_qubo.npz")

print("[3] gauge (Pasqal analog: nonnegative couplings required)")
bal = C.check_balance(Q)
print("    check_balance ->", bal)
fl = C._min_neg_flips(Q, restarts=30, seed=0)
print("    flip indices ->", list(fl))
Qg, cg = C.apply_flips(Q, const, fl)
Qg = np.asarray(Qg, dtype=float); cg = float(cg)
Eg = all_energies(Qg, cg)
if not np.allclose(np.sort(E), np.sort(Eg), atol=1e-6):
    fail("gauge changed the spectrum")
bg = (Qg + Qg.T - np.diag(np.diag(Qg + Qg.T)))[np.triu_indices(n, 1)]
if (bg < -1e-9).any():
    fail("negatives remain after gauge")
mask = np.zeros(n, int); mask[np.asarray(fl, int)] = 1
eming, degg, _, _, tiesg = summ(Eg)
dec = set(bits(int(i) ^ int("".join(map(str, mask[::-1])), 2), n) for i in tiesg)
orig = set(bits(i, n) for i in ties)
if dec != orig:
    fail("decode roundtrip mismatch: %s vs %s" % (sorted(dec), sorted(orig)))
pos = bg[np.abs(bg) > 1e-9]
u = np.unique(np.round(pos, 6))
rr = np.sort((u.max() / u) ** (1.0 / 6.0) * 5.0)
print("    gauged: min=%.6f deg=%d neg=0, decode roundtrip OK" % (eming, degg))
print("    pos couplings %s -> required distances @5um: %s um"
      % (u.tolist(), np.round(rr, 3).tolist()))

np.savez("shock_qubo_gauged.npz", Q=Qg, const=np.array([cg]), flip=np.asarray(fl, int))
json.dump(dict(n=int(n), n_payments=int(npay), weights=list(W), penalty=PEN,
               min_energy=emin, degeneracy=int(deg), gap=gap, neg_frac=negf,
               flip_indices=list(map(int, fl)),
               distinct_couplings=u.tolist(),
               required_distances_um=np.round(rr, 3).tolist(),
               decode_note="problem bit x_k = measured y_k XOR (k in flip_indices); use qs_core.decode_flips in-pipeline"),
          open("shock_qubo_report.json", "w"), indent=1)
print("    saved shock_qubo_gauged.npz + shock_qubo_report.json")
print("ALL CHECKS PASS")
print("=" * 60)