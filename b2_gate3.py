# b2_gate2.py — B2 재현 제출 전 동일성 게이트 v2
# rebuild_problem(stage, device, max_qubits, want_seed) 시그니처 대응판.
# 실행:  python -X utf8 -u b2_gate2.py > b2_gate2_log.txt 2>&1

import sys, json, itertools, inspect, re
import numpy as np

B2_SEED = 9
EXPECT_QUBITS = 5
EXPECT_MIN_E = -0.8
EXPECT_STATE = "11110"
TOL = 1e-6
MQ_TRY = (24, 100, 60, 12)

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

import cloud1_fetch as F
import cloud1_pasqal as CP

SRC = inspect.getsource(F)
LINES = SRC.splitlines()

def grep(pat, label, ctx=2, maxhits=6):
    print("--- grep [%s] ---" % label)
    hits = 0
    for i, ln in enumerate(LINES):
        if re.search(pat, ln):
            for j in range(max(0, i - ctx), min(len(LINES), i + ctx + 1)):
                print("%5d| %s" % (j + 1, safe(LINES[j])))
            print("     |")
            hits += 1
            if hits >= maxhits:
                break
    if hits == 0:
        print("  (no match)")

print("=" * 60)
print("STEP 0: how does cloud1_fetch get its device?")
grep(r"rebuild_problem\s*\(", "rebuild_problem call sites", ctx=4)
grep(r"[Dd]evice", "device mentions", ctx=1, maxhits=10)
grep(r"max_qubits", "max_qubits mentions", ctx=1, maxhits=6)
grep(r"PasqalCloud|fetch_available|FRESNEL", "cloud/device fetch", ctx=2, maxhits=6)

print("=" * 60)
print("STEP 1: collect device candidates")
cands = []

def add(label, obj):
    for l, _ in cands:
        if l == label:
            return
    cands.append((label, obj))
    print("  candidate:", label, "| class:", type(obj).__name__)

# (a) module-level Device instances
for mod, mn in ((F, "F"), (CP, "CP")):
    for name in dir(mod):
        if name.startswith("_"):
            continue
        try:
            obj = getattr(mod, name)
        except Exception:
            continue
        if "Device" in type(obj).__name__:
            add("%s.%s" % (mn, name), obj)

# (b) getter functions
for fname in ("get_device", "load_device", "fetch_device", "make_device",
              "device", "get_fresnel", "fresnel_device", "get_cloud_device"):
    for mod, mn in ((F, "F"), (CP, "CP")):
        fn = getattr(mod, fname, None)
        if callable(fn):
            try:
                d = fn()
                add("%s.%s()" % (mn, fname), d)
            except Exception as e:
                print("  getter %s.%s failed: %s" % (mn, fname, safe(repr(e))[:100]))

# (c) PasqalCloud instances -> fetch_available_devices
try:
    from pulser_pasqal import PasqalCloud
    for mod, mn in ((F, "F"), (CP, "CP")):
        for name in dir(mod):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            if isinstance(obj, PasqalCloud):
                print("  found PasqalCloud instance:", mn + "." + name)
                try:
                    devs = obj.fetch_available_devices()
                    for k, v in dict(devs).items():
                        print("    cloud offers:", safe(k), type(v).__name__)
                        if "FRESNEL" in str(k).upper():
                            add("%s.%s[%s]" % (mn, name, k), v)
                except Exception as e:
                    print("  fetch_available_devices failed:", safe(repr(e))[:140])
except Exception as e:
    print("  PasqalCloud import failed:", safe(repr(e))[:100])

# cloud-sourced candidates first
cands.sort(key=lambda t: 0 if "[" in t[0] else 1)

if not cands:
    print("FAIL: no device candidate found. Paste the STEP 0 grep output.")
    sys.exit(1)

print("=" * 60)
print("STEP 2: rebuild B2 (stage='B2', want_seed=%d)" % B2_SEED)
got = None
for label, dev in cands:
    for mq in MQ_TRY:
        try:
            Q, const, info, note = F.rebuild_problem("B2", dev, mq, B2_SEED)
        except Exception as e:
            print("  raise  %-32s mq=%-4s %s" % (label, mq, safe(repr(e))[:110]))
            continue
        if note:
            print("  reject %-32s mq=%-4s note: %s" % (label, mq, safe(note)[:150]))
            continue
        Qa = None
        try:
            Qa = np.asarray(Q, dtype=float)
        except Exception:
            if hasattr(Q, "toarray"):
                Qa = np.asarray(Q.toarray(), dtype=float)
        if Qa is None or Qa.ndim != 2:
            print("  reject %-32s mq=%-4s Q not a matrix (%s)" % (label, mq, type(Q).__name__))
            continue
        got = (label, mq, Qa, float(const or 0.0), info)
        print("  OK     %-32s mq=%-4s n=%d seed=%s"
              % (label, mq, Qa.shape[0], safe(dict(info).get("seed"))))
        break
    if got:
        break

if not got:
    print("FAIL: no (device, max_qubits) combo reproduced seed %d. Paste this log." % B2_SEED)
    sys.exit(1)

label, mq, Q, const, info = got

print("=" * 60)
print("STEP 3: anchors")

def spectrum(Qm, c=0.0):
    n = Qm.shape[0]
    out = []
    for bits in itertools.product([0, 1], repeat=n):
        x = np.array(bits, dtype=float)
        out.append((float(x @ Qm @ x) + c, "".join(map(str, bits))))
    out.sort(key=lambda t: t[0])
    return out

spec = spectrum(Q, const)
e0 = spec[0][0]
ties = [s for e, s in spec if abs(e - e0) < TOL]
print("n_states=%d  min=%.6f  argmin={%s}  degeneracy=%d"
      % (len(spec), e0, ",".join(ties[:4]), len(ties)))
print("lowest 5:", ["%.4f" % e for e, _ in spec[:5]])

g1 = Q.shape[0] == EXPECT_QUBITS
g2 = abs(e0 - EXPECT_MIN_E) < 1e-4
g3 = (EXPECT_STATE in ties) or (EXPECT_STATE[::-1] in ties)
print("G1 qubits==5     :", "PASS" if g1 else "FAIL (%d)" % Q.shape[0])
print("G2 min==-0.8     :", "PASS" if g2 else "FAIL (%.6f)" % e0)
print("G3 11110 optimal :", "PASS" if g3 else "FAIL {%s}" % ",".join(ties[:4]))

print("=" * 60)
if g1 and g2 and g3:
    np.savez("b2_resubmit_qubo.npz", Q=Q, const=np.array([const]))
    meta = {"source": label, "max_qubits": mq, "want_seed": B2_SEED,
            "min_energy": e0, "optimal_states": ties,
            "info": {k: safe(v) for k, v in dict(info).items()}}
    json.dump(meta, open("b2_resubmit_meta.json", "w"), indent=1)
    print("GATE: PASS")
    print("saved: b2_resubmit_qubo.npz + b2_resubmit_meta.json")
    print("-> submit THIS matrix, shots=150, FRESNEL_CAN1, same pulse path as original B2.")
elif g1 and g2 and not g3:
    print("GATE: HOLD - same instance by seed+energy, but optimal bitstring differs")
    print("-> gauge/coordinate mismatch. Do NOT submit. Paste this log.")
else:
    print("GATE: FAIL - do not submit. Paste this log.")
print("=" * 60)
