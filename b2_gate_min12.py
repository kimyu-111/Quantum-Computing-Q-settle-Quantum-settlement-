import os, sys, json, itertools
import numpy as np
import cloud1_fetch as F
from pulser_pasqal import PasqalCloud

SEED, NQ, EMIN, EST, TOL = 9, 5, -0.8, "11110", 1e-6

u = os.environ.get("PASQAL_USER"); p = os.environ.get("PASQAL_PASS"); pr = os.environ.get("PASQAL_PROJECT")
print("creds:", bool(u), bool(p), bool(pr))
if not (u and p and pr):
    print("FAIL: set PASQAL_USER / PASQAL_PASS / PASQAL_PROJECT first"); sys.exit(1)

devs = dict(PasqalCloud(username=u, password=p, project_id=pr).fetch_available_devices())
print("offers:", [str(k) for k in devs])
device = next((d for k, d in devs.items() if "fresnel_can1" in str(k).lower()), None)
if device is None:
    print("FAIL: FRESNEL_CAN1 not offered"); sys.exit(1)

got = None
for mq in (12,):
    Q, const, info, note = F.rebuild_problem("B2", device, mq, SEED)
    if note:
        print("reject mq=%s %s" % (mq, str(note).encode("ascii", "backslashreplace").decode()[:150])); continue
    got = (mq, np.asarray(Q, dtype=float), float(const or 0.0), info)
    print("OK mq=%s n=%d seed=%s" % (mq, got[1].shape[0], dict(info).get("seed"))); break
if not got:
    print("FAIL: seed %d not reproduced" % SEED); sys.exit(1)

mq, Q, const, info = got
spec = sorted(((float(np.array(b, dtype=float) @ Q @ np.array(b, dtype=float)) + const,
                "".join(map(str, b))) for b in itertools.product([0, 1], repeat=Q.shape[0])))
e0 = spec[0][0]; ties = [s for e, s in spec if abs(e - e0) < TOL]
print("min=%.6f argmin=%s deg=%d" % (e0, ",".join(ties[:4]), len(ties)))
print("lowest5:", ["%.4f" % e for e, _ in spec[:5]])

g1, g2 = Q.shape[0] == NQ, abs(e0 - EMIN) < 1e-4
g3 = EST in ties or EST[::-1] in ties
print("G1", g1, "| G2", g2, "| G3", g3)
if g1 and g2 and g3:
    np.savez("b2_resubmit_qubo.npz", Q=Q, const=np.array([const]))
    json.dump({"max_qubits": mq, "min_energy": e0, "optimal_states": ties}, open("b2_resubmit_meta.json", "w"), indent=1)
    print("GATE: PASS -> b2_resubmit_qubo.npz saved. submit shots=150, FRESNEL_CAN1, original pulse path.")
else:
    print("GATE: FAIL/HOLD -> do not submit. paste this log.")
