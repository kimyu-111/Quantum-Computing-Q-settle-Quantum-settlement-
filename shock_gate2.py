# SHOCK_GATE_V2
# shock_gate2.py - 교착 인스턴스 파스칼 게이트 (빌더 부재 대응판)
#   STEP 0: 파일/패치 확인 + shock_instance.json 구조 출력
#   STEP 1: build_shock_qubo.py 있으면 실행, 없으면 qs_core 자동 탐색으로 QUBO 재구성
#           지문 검증: n=18, deg=2, gap=1.5, negfrac~0.436 (오프셋 무관), min=-11 정렬
#   STEP 2: 게이지 판정 -> shock_qubo_gauged.npz 또는 위반 사이클 출력
# 실행:
#   cd C:\Users\kimyo\Desktop\qsettle
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\shock_gate2.py > .\shock_gate2_log.txt 2>&1

import os, sys, json, glob, time, re, inspect, subprocess, collections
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

def offdiag(Q):
    B = Q + Q.T
    return B - np.diag(np.diag(B))

def negfrac_of(Q):
    b = offdiag(Q)[np.triu_indices(Q.shape[0], 1)]
    nz = np.abs(b) > 1e-9
    return (float((b < -1e-9).sum()) / max(int(nz.sum()), 1)), int(nz.sum())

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
    return pu[:pu.index(anc) + 1] + list(reversed(pv[:pv.index(anc)]))

def apply_gauge(Q, const, f):
    a = Q.diagonal().astype(float)
    Boff = offdiag(Q)
    fv = f.astype(float)
    a_new = (1.0 - 2.0 * fv) * (a + Boff @ fv)
    xor = (f[:, None] != f[None, :])
    Bnew = np.where(xor, -Boff, Boff)
    c_new = const + float(a @ fv) + 0.5 * float(fv @ Boff @ fv)
    return np.diag(a_new) + np.triu(Bnew, 1), c_new

def normalize_result(res):
    items = list(res.values()) if isinstance(res, dict) else \
            (list(res) if isinstance(res, (tuple, list)) else [res])
    Q = None
    for it in items:
        try:
            a = np.asarray(it, dtype=float)
        except Exception:
            continue
        if a.ndim == 2 and a.shape[0] == a.shape[1] and a.shape[0] >= 2:
            Q = a
            break
    return Q

def grepfile(path, pat, ctx=2, maxhits=5):
    print("--- grep [%s] in %s ---" % (pat, path))
    if not os.path.exists(path):
        print("  (file missing)")
        return
    ls = open(path, encoding="utf-8", errors="replace").read().splitlines()
    hits = 0
    for i, l in enumerate(ls):
        if re.search(pat, l, re.I):
            for j in range(max(0, i - ctx), min(len(ls), i + ctx + 1)):
                print("  %5d| %s" % (j + 1, safe(ls[j])))
            print("       |")
            hits += 1
            if hits >= maxhits:
                break
    if hits == 0:
        print("  (no match)")

def main():
    print("=" * 64)
    print("STEP 0: files + qs_core patch + instance structure")
    for f in ("shock_instance.json", "qs_core.py"):
        ok = os.path.exists(f)
        print("  %-24s %s" % (f, "OK" if ok else "MISSING"))
        if not ok:
            print("FAIL: required file missing. Stop.")
            sys.exit(1)
    has_builder = os.path.exists("build_shock_qubo.py")
    print("  %-24s %s" % ("build_shock_qubo.py", "OK" if has_builder else "MISSING -> auto-build mode"))

    src = open("qs_core.py", encoding="utf-8", errors="replace").read()
    despaced = src.replace(" ", "")
    print("  qs_core patch: new-pattern=%s old-pattern=%s"
          % ("sum(max(0" in despaced, "ifnotsw:" in despaced))

    inst = json.load(open("shock_instance.json", encoding="utf-8"))
    if isinstance(inst, dict):
        for k, v in inst.items():
            d = ("list len %d" % len(v)) if isinstance(v, list) else \
                ("dict len %d" % len(v)) if isinstance(v, dict) else safe(v)[:60]
            print("  inst[%s] = %s" % (safe(k), d))
    weights = None
    if isinstance(inst, dict):
        for k in ("weights", "w", "wgt"):
            if k in inst:
                weights = tuple(inst[k])
                break
    wlist = []
    for w in ([weights] if weights else []) + [(1.0, 0.0, 0.5)]:
        if w and w not in wlist:
            wlist.append(w)
    print("  weights to try:", wlist)

    Q, const, recipe = None, 0.0, None

    print("=" * 64)
    if has_builder:
        print("STEP 1: run build_shock_qubo.py")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-X", "utf8", "-u", "build_shock_qubo.py"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900)
        print("  returncode:", r.returncode)
        for l in (r.stdout or "").splitlines()[-15:]:
            print("  |", safe(l))
        if r.returncode != 0:
            for l in (r.stderr or "").splitlines()[-12:]:
                print("  E|", safe(l))
            print("FAIL: builder error. Stop.")
            sys.exit(1)
        p = "shock_qubo.npz"
        if not os.path.exists(p):
            c = [x for x in glob.glob("*.npz") if os.path.getmtime(x) >= t0 - 1]
            if not c:
                print("FAIL: no npz produced. Stop.")
                sys.exit(1)
            p = max(c, key=os.path.getmtime)
        z = np.load(p, allow_pickle=True)
        print("  npz:", p, "keys:", list(z.files))
        for k in z.files:
            a = z[k]
            if getattr(a, "ndim", 0) == 2 and a.shape[0] == a.shape[1]:
                Q = np.asarray(a, dtype=float)
                break
        for k in z.files:
            if "const" in k.lower():
                const = float(np.asarray(z[k]).ravel()[0])
                break
        recipe = dict(mode="builder", npz=p)
    else:
        print("STEP 1: auto-build via qs_core introspection")
        grepfile("qsrun.py", r"qubo", 2, 4)
        grepfile("qs_ionq.py", r"qubo", 2, 4)
        grepfile("qs_pasqal.py", r"qubo", 2, 4)
        import qs_core as QC
        funcs = [(n, f) for n, f in inspect.getmembers(QC, inspect.isfunction)
                 if getattr(f, "__module__", "") == QC.__name__]
        print("  qs_core functions:")
        for n, f in funcs[:40]:
            try:
                sg = str(inspect.signature(f))
            except Exception:
                sg = "(?)"
            print("    %-28s %s" % (n, safe(sg)[:70]))
        cands = [(n, f) for n, f in funcs if re.search(r"qubo|build|encode|matr|ham", n, re.I)]
        print("  candidates:", [n for n, _ in cands])
        for n, f in cands:
            try:
                params = list(inspect.signature(f).parameters)
            except Exception:
                params = []
            pats = [("(inst)", (inst,), {}, None)]
            for w in wlist:
                pats.append(("(inst,w)", (inst, w), {}, w))
            if isinstance(inst, dict):
                kw = {k: inst[k] for k in params if k in inst}
                if kw:
                    if "weights" in params:
                        for w in wlist:
                            k2 = dict(kw)
                            k2["weights"] = w
                            pats.append(("(**kwmap,w)", (), k2, w))
                    else:
                        pats.append(("(**kwmap)", (), kw, None))
            for tag, a, k, wu in pats:
                try:
                    res = f(*a, **k)
                except Exception as e:
                    print("  try %-24s %-12s -> %s" % (n, tag, type(e).__name__))
                    continue
                Qc = normalize_result(res)
                if Qc is None or not (10 <= Qc.shape[0] <= 20):
                    print("  try %-24s %-12s -> no usable Q" % (n, tag))
                    continue
                E0 = all_energies(Qc, 0.0)
                m0, dg, _, gp, _ = spectrum_summary(E0)
                nf, _ = negfrac_of(Qc)
                fit = (Qc.shape[0] == EXP_N and dg == EXP_DEG
                       and abs(gp - EXP_GAP) < 1e-4 and abs(nf - EXP_NEGF) < 0.03)
                print("  try %-24s %-12s -> n=%d deg=%d gap=%.3f negf=%.3f %s"
                      % (n, tag, Qc.shape[0], dg, gp, nf, "<< MATCH" if fit else ""))
                if fit:
                    Q = Qc
                    const = EXP_MIN - m0
                    recipe = dict(mode="auto", function=n, call=tag,
                                  weights=list(wu) if wu else None,
                                  const_inferred=const)
                    break
            if Q is not None:
                break
        if Q is None:
            print("AUTO-BUILD FAILED: no candidate matched the fingerprint.")
            print("-> paste this WHOLE log; the exact builder will be written from it.")
            sys.exit(3)
        np.savez("shock_qubo.npz", Q=Q, const=np.array([const]))
        json.dump(recipe, open("shock_build_recipe.json", "w"), indent=1)
        print("  saved shock_qubo.npz (const inferred; deg/gap/negfrac are offset-free anchors)")

    n = Q.shape[0]
    E = all_energies(Q, const)
    emin, deg, e2, gap, ties = spectrum_summary(E)
    nf, ntot = negfrac_of(Q)
    print("  n=%d min=%.6f deg=%d gap=%.6f negfrac=%.3f nonzero=%d" % (n, emin, deg, gap, nf, ntot))
    print("  optimal states (var0 left):", [bits(i, n) for i in ties[:4]])
    checks = [("A1 n=18", n == EXP_N, n), ("A2 min=-11.0", abs(emin - EXP_MIN) < 1e-4, round(emin, 6)),
              ("A3 deg=2", deg == EXP_DEG, deg), ("A4 gap=1.5", abs(gap - EXP_GAP) < 1e-4, round(gap, 6)),
              ("A5 negfrac~0.436(soft)", abs(nf - EXP_NEGF) < 0.03, round(nf, 3))]
    for nm, ok, val in checks:
        print("  %-26s %s (%s)" % (nm, "PASS" if ok else "FAIL", val))
    if not all(ok for nm, ok, _ in checks[:4]):
        print("GATE STEP1: FAIL. If qs_core old-pattern=True above, patch line 174 first. Stop.")
        sys.exit(1)
    print("GATE STEP1: PASS", "(recipe: %s)" % json.dumps(recipe) if recipe else "")

    print("=" * 64)
    print("STEP 2: gauge feasibility")
    Boff = offdiag(Q)
    ok, color, bad, parent = signed_coloring(Boff)
    if not ok:
        cyc = find_cycle(parent, bad)
        m = len(cyc)
        signs = ["-" if Boff[cyc[i], cyc[(i + 1) % m]] < 0 else "+" for i in range(m)]
        print("GATE STEP2: FAIL - odd-negative cycle, no exact gauge")
        print("  cycle vars:", cyc, "| signs:", signs, "| negatives:", signs.count("-"))
        print("  -> today: IonQ-only. Deck: tool-selection evidence.")
        sys.exit(2)
    f = (color == 1)
    print("  gauge exists. flip set (%d):" % int(f.sum()), np.where(f)[0].tolist())
    Qp, cnew = apply_gauge(Q, const, f)
    E2 = all_energies(Qp, cnew)
    same = np.allclose(np.sort(E), np.sort(E2), atol=1e-6)
    nf2, _ = negfrac_of(Qp)
    b2 = offdiag(Qp)[np.triu_indices(n, 1)]
    pos = b2[np.abs(b2) > 1e-9]
    print("  spectrum preserved: %s | negatives after: %d" % (same, int((b2 < -1e-9).sum())))
    print("  pos coupling range [%.3f, %.3f] dyn-ratio %.1f distinct %d"
          % (pos.min(), pos.max(), pos.max() / max(pos.min(), 1e-12),
             np.unique(np.round(pos, 6)).size))
    if not same or (b2 < -1e-9).any():
        print("GATE STEP2: FAIL - transform check failed. Paste this log.")
        sys.exit(2)
    np.savez("shock_qubo_gauged.npz", Q=Qp, const=np.array([cnew]), flip=f.astype(int))
    json.dump(dict(n=int(n), min_energy=emin, degeneracy=int(deg), gap=gap,
                   neg_frac_before=nf, flip_mask=f.astype(int).tolist(),
                   note="measured y -> problem x = y XOR flip (var0 leftmost)",
                   recipe=recipe),
              open("shock_gauge_report.json", "w"), indent=1)
    print("GATE STEP2: PASS -> shock_qubo_gauged.npz + shock_gauge_report.json")
    print("  next: paste log -> STEP 3 atom placement script.")
    print("=" * 64)

if __name__ == "__main__":
    main()