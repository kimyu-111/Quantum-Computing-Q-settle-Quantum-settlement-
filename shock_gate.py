# SHOCK_GATE_V1
# shock_gate.py - 교착 인스턴스 파스칼 게이트
#   STEP 0: 파일 존재 + qs_core 174줄 패치 상태
#   STEP 1: build_shock_qubo.py 실행 + 전수검증 앵커 5개 (n=18, min=-11, deg=2, gap=1.5, neg~43.6%)
#   STEP 2: 게이지(부호 반전) 가능 판정 -> 가능하면 shock_qubo_gauged.npz 저장, 불가면 위반 사이클 출력
# 실행:
#   cd C:\Users\kimyo\Desktop\qsettle
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_gate.py > .\shock_gate_log.txt 2>&1

import os, sys, json, glob, time, subprocess, collections
import numpy as np

TOL = 1e-6
EXP_N, EXP_MIN, EXP_DEG, EXP_GAP, EXP_NEGF = 18, -11.0, 2, 1.5, 0.436

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

def all_energies(Q, const):
    n = Q.shape[0]
    N = 1 << n
    E = np.empty(N)
    ar = np.arange(n)
    for s in range(0, N, 65536):
        idx = np.arange(s, min(N, s + 65536), dtype=np.int64)
        X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
        E[s:s + len(idx)] = (X @ Q * X).sum(1) + const
    return E

def spectrum_summary(E):
    emin = float(E.min())
    ties = np.where(E < emin + TOL)[0]
    above = E[E > emin + TOL]
    e2 = float(above.min()) if above.size else float("nan")
    return emin, len(ties), e2, (e2 - emin), ties

def bits(i, n):
    return "".join(str((int(i) >> k) & 1) for k in range(n))

def signed_coloring(Boff):
    n = Boff.shape[0]
    color = -np.ones(n, dtype=int)
    parent = -np.ones(n, dtype=int)
    for s0 in range(n):
        if color[s0] != -1:
            continue
        color[s0] = 0
        dq = collections.deque([s0])
        while dq:
            u = dq.popleft()
            for v in range(n):
                if v == u or abs(Boff[u, v]) <= 1e-9:
                    continue
                want = color[u] ^ (1 if Boff[u, v] < 0 else 0)
                if color[v] == -1:
                    color[v] = want
                    parent[v] = u
                    dq.append(v)
                elif color[v] != want:
                    return False, color, (u, v), parent
    return True, color, None, parent

def find_cycle(parent, bad_edge):
    u, v = bad_edge
    def up(x):
        p = [x]
        while parent[p[-1]] != -1:
            p.append(parent[p[-1]])
        return p
    pu, pv = up(u), up(v)
    su = set(pu)
    anc = next(x for x in pv if x in su)
    cyc = pu[:pu.index(anc) + 1] + list(reversed(pv[:pv.index(anc)]))
    return cyc

def apply_gauge(Q, const, f):
    a = Q.diagonal().astype(float)
    Bfull = Q + Q.T
    Boff = Bfull - np.diag(np.diag(Bfull))
    fv = f.astype(float)
    a_new = (1.0 - 2.0 * fv) * (a + Boff @ fv)
    xor = (f[:, None] != f[None, :])
    Bnew = np.where(xor, -Boff, Boff)
    c_new = const + float(a @ fv) + 0.5 * float(fv @ Boff @ fv)
    Qp = np.diag(a_new) + np.triu(Bnew, 1)
    return Qp, c_new

def main():
    print("=" * 64)
    print("STEP 0: files + qs_core patch status")
    need = ["shock_instance.json", "build_shock_qubo.py", "qs_core.py"]
    miss = [f for f in need if not os.path.exists(f)]
    for f in need:
        print("  %-24s %s" % (f, "OK" if os.path.exists(f) else "MISSING"))
    if miss:
        print("FAIL: missing files above. Stop.")
        sys.exit(1)

    src = open("qs_core.py", encoding="utf-8", errors="replace").read()
    lines = src.splitlines()
    despaced = src.replace(" ", "")
    newpat = "sum(max(0" in despaced
    oldpat = "ifnotsw:" in despaced
    print("  qs_core: new-pattern(sum(max(0..)=%s / old-pattern(if not sw:)=%s" % (newpat, oldpat))
    print("  -> %s" % ("PATCHED (probably)" if newpat else "NOT PATCHED (probably) - anchors below will catch it"))
    anchor = None
    for i, l in enumerate(lines):
        t = l.replace(" ", "")
        if "sum(max(0" in t or "ifnotsw:" in t:
            anchor = i
            break
    if anchor is not None:
        for i in range(max(0, anchor - 4), min(len(lines), anchor + 8)):
            print("  %4d| %s" % (i + 1, safe(lines[i])))

    print("=" * 64)
    print("STEP 1: run build_shock_qubo.py + independent verification")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", "-u", "build_shock_qubo.py"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900)
    except subprocess.TimeoutExpired:
        print("FAIL: build_shock_qubo.py timeout(900s). Stop.")
        sys.exit(1)
    print("  returncode:", r.returncode)
    for l in (r.stdout or "").splitlines()[-20:]:
        print("  |", safe(l))
    if r.returncode != 0:
        for l in (r.stderr or "").splitlines()[-15:]:
            print("  E|", safe(l))
        print("FAIL: build_shock_qubo.py error. Stop.")
        sys.exit(1)

    npz_path = "shock_qubo.npz"
    if not os.path.exists(npz_path):
        cands = [p for p in glob.glob("*.npz") if os.path.getmtime(p) >= t0 - 1]
        if not cands:
            print("FAIL: no npz produced. Stop.")
            sys.exit(1)
        npz_path = max(cands, key=os.path.getmtime)
        print("  note: shock_qubo.npz not found, using newest npz:", npz_path)

    z = np.load(npz_path, allow_pickle=True)
    print("  npz:", npz_path, "keys:", list(z.files))
    Q, qkey = None, None
    for k in z.files:
        a = z[k]
        if getattr(a, "ndim", 0) == 2 and a.shape[0] == a.shape[1]:
            Q, qkey = np.asarray(a, dtype=float), k
            break
    if Q is None:
        print("FAIL: no square matrix in npz. Stop.")
        sys.exit(1)
    const, ckey = 0.0, None
    for k in z.files:
        if "const" in k.lower():
            const, ckey = float(np.asarray(z[k]).ravel()[0]), k
            break
    onedim = [k for k in z.files if np.ndim(z[k]) == 1 and z[k].shape[0] == Q.shape[0]]
    if np.abs(Q.diagonal()).max() < 1e-12 and len(onedim) == 1:
        Q = Q + np.diag(np.asarray(z[onedim[0]], dtype=float))
        print("  note: zero diagonal -> added 1D array '%s' to diag" % onedim[0])
    print("  Q key=%s shape=%s | const key=%s value=%.6f" % (qkey, Q.shape, ckey, const))

    n = Q.shape[0]
    E = all_energies(Q, const)
    emin, deg, e2, gap, ties = spectrum_summary(E)
    print("  n=%d  min=%.6f  deg=%d  next=%.6f  gap=%.6f" % (n, emin, deg, e2, gap))
    print("  optimal states (var0 left):", [bits(i, n) for i in ties[:4]])

    Bfull = Q + Q.T
    Boff = Bfull - np.diag(np.diag(Bfull))
    iu = np.triu_indices(n, 1)
    b = Boff[iu]
    nz = np.abs(b) > 1e-9
    ntot, nneg = int(nz.sum()), int((b < -1e-9).sum())
    negf = nneg / ntot if ntot else 0.0
    print("  couplings: nonzero=%d neg=%d frac=%.3f | diag [%.2f, %.2f] | offdiag [%.2f, %.2f]"
          % (ntot, nneg, negf, Q.diagonal().min(), Q.diagonal().max(),
             b[nz].min() if ntot else 0, b[nz].max() if ntot else 0))

    a1 = n == EXP_N
    a2 = abs(emin - EXP_MIN) < 1e-4
    a3 = deg == EXP_DEG
    a4 = abs(gap - EXP_GAP) < 1e-4
    a5 = abs(negf - EXP_NEGF) < 0.03
    for name, ok, val in (("A1 n=18", a1, n), ("A2 min=-11.0", a2, round(emin, 6)),
                          ("A3 deg=2", a3, deg), ("A4 gap=1.5", a4, round(gap, 6)),
                          ("A5 negfrac~0.436 (soft)", a5, round(negf, 3))):
        print("  %-26s %s (%s)" % (name, "PASS" if ok else "FAIL", val))
    if not (a1 and a2 and a3 and a4):
        print("GATE STEP1: FAIL - QUBO differs from the verified instance.")
        print("  most likely cause: qs_core patch state (see STEP 0). Stop.")
        sys.exit(1)
    print("GATE STEP1: PASS")

    print("=" * 64)
    print("STEP 2: gauge feasibility (all couplings -> nonnegative?)")
    ok, color, bad, parent = signed_coloring(Boff)
    if not ok:
        cyc = find_cycle(parent, bad)
        m = len(cyc)
        signs, negs = [], 0
        for i in range(m):
            u, v = cyc[i], cyc[(i + 1) % m]
            s = "-" if Boff[u, v] < 0 else "+"
            negs += (s == "-")
            signs.append(s)
        print("GATE STEP2: FAIL - no gauge exists (cycle with odd negative edges)")
        print("  cycle vars:", cyc)
        print("  edge signs:", signs, "| negative edges in cycle:", negs)
        print("  -> exact Pasqal analog embedding impossible for this instance.")
        print("     Today: IonQ-only. Deck: tool-selection evidence (constraint 1 axis).")
        sys.exit(2)

    f = (color == 1)
    print("  gauge exists. flip set (%d vars):" % int(f.sum()), np.where(f)[0].tolist())
    Qp, cnew = apply_gauge(Q, const, f)
    E2 = all_energies(Qp, cnew)
    same = np.allclose(np.sort(E), np.sort(E2), atol=1e-6)
    emin2, deg2, e22, gap2, ties2 = spectrum_summary(E2)
    b2 = (Qp + Qp.T - np.diag(np.diag(Qp + Qp.T)))[iu]
    nneg2 = int((b2 < -1e-9).sum())
    pos = b2[np.abs(b2) > 1e-9]
    print("  spectrum preserved: %s | min=%.6f deg=%d gap=%.6f" % (same, emin2, deg2, gap2))
    print("  couplings after gauge: neg=%d | pos range [%.3f, %.3f] | dyn ratio %.1f | distinct %d"
          % (nneg2, pos.min(), pos.max(), pos.max() / max(pos.min(), 1e-12),
             np.unique(np.round(pos, 6)).size))
    if not same or nneg2 > 0:
        print("GATE STEP2: FAIL - transform check failed. Paste this log.")
        sys.exit(2)

    np.savez("shock_qubo_gauged.npz", Q=Qp, const=np.array([cnew]), flip=f.astype(int))
    rep = dict(source_npz=npz_path, n=int(n), min_energy=emin, degeneracy=int(deg),
               gap=gap, neg_frac_before=negf,
               flip_mask=f.astype(int).tolist(),
               note="measured bit y -> problem bit x = y XOR flip (var0 = leftmost in printed strings)",
               pos_coupling_range=[float(pos.min()), float(pos.max())])
    json.dump(rep, open("shock_gauge_report.json", "w"), indent=1)
    print("GATE STEP2: PASS -> saved shock_qubo_gauged.npz + shock_gauge_report.json")
    print("  next: STEP 3 (atom placement). Paste this log to get the placement script.")
    print("=" * 64)

if __name__ == "__main__":
    main()