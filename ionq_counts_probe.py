# IONQ_COUNTS_PROBE_V1
# ionq_counts_probe.py — 시뮬 counts 를 직접 받아 최적 상태가 실제로 나오는지 확인한다.
#
# 상황: 에너지점수는 로컬 예측과 정합(0.737 vs 0.778)한데 성공확률만 0.
#       회로는 맞고 채점 쪽이 의심된다. counts 를 손에 쥐고 직접 세어본다.
#
# 하는 일
#   1. cloud2_ionq 와 같은 경로로 회로를 만든다 (인스턴스 -> QUBO -> step -> 게이지 -> 이징)
#   2. IonQ 시뮬레이터에 제출해 counts 를 받는다 (무료)
#   3. counts 를 게이지 좌표 최적해와 직접 대조한다
#      - 비트 순서 두 가지 모두 시도
#      - 에너지 상위/하위 분포도 출력
#   4. counts 를 파일로 저장한다
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_counts_probe.py > .\ionq_probe_log.txt 2>&1

import os, sys, json, math
import numpy as np
from qiskit import transpile

import qs_core as C
import qs_bridge as B
import cloud2_ionq as CI

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

key = os.environ.get("IONQ_API_KEY")
if not key:
    print("FAIL: IONQ_API_KEY 필요"); sys.exit(1)

INST = "shock_instance.json"
ANGLES = "ionq_shock_s30.json"
LAYERS = 1
EPS = 0.10
SHOTS = 4000

# ---- 인스턴스 ----
r = json.load(open(INST, encoding="utf-8"))
banks = list(r["banks"])
inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(banks), dict(r["meta"]))
W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
Qs, const, npay, n, _ = C.build_qubo(inst, W)
Q_step = B.to_step_convention(Qs)
Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
flips = np.asarray(flips, dtype=bool)
print("큐빗 %d | const 원본 %.1f -> 게이지 %.1f | flip %d개"
      % (n, const, constg, int(flips.sum())))

# ---- 전 상태 에너지 (게이지 좌표) ----
N = 1 << n
ar = np.arange(n)
Ug = np.triu(Qg, 1) + np.diag(np.diag(Qg))
Eg = np.empty(N)
for s in range(0, N, 1 << 16):
    idx = np.arange(s, min(N, s + (1 << 16)), dtype=np.int64)
    X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
    Eg[s:s + len(idx)] = np.einsum("si,ij,sj->s", X, Ug, X) + constg
e_best = float(Eg.min())
opt = set(np.where(Eg < e_best + 1e-6)[0].tolist())
bits_of = lambda i: "".join(str((int(i) >> k) & 1) for k in range(n))
print("게이지 최소 %.6f | 최적 상태 %d개" % (e_best, len(opt)))
print("  최적(변수0 왼쪽):", [bits_of(i) for i in sorted(opt)])
print("  최적(Qiskit 표기, 변수0 오른쪽):", [bits_of(i)[::-1] for i in sorted(opt)])

# ---- 각도 + 워름 ----
rows = [x for x in json.load(open(ANGLES, encoding="utf-8"))["rows"]
        if x.get("angles") and x.get("p") == LAYERS and x.get("energy_score") is not None]
best = max(rows, key=lambda x: x["energy_score"])
a = np.asarray(best["angles"], float)
print("각도: 변형 %s / 시드 %s / 점수 %.4f"
      % (safe(best.get("variant")), best.get("seed"), best["energy_score"]))

h, J, off = CI.qubo_to_ising(Qg)
span = CI.energy_span(h, J) if hasattr(CI, "energy_span") else (Eg.max() - Eg.min())
gam = a[:LAYERS] / max(span, 1e-12)
bet = a[LAYERS:]
c0 = np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_step)), const), float)
c0 = np.where(flips, 1.0 - c0, c0)
th = 2 * np.arcsin(np.sqrt(np.clip(c0, EPS, 1 - EPS)))
print("span %.1f | 감마 보정 %.3e | theta [%.3f, %.3f]"
      % (span, gam[0], th.min(), th.max()))

qc = CI.build_qaoa(h, J, gam, bet, thetas=th)
qc_t = transpile(qc, basis_gates=["rz", "ry", "rx", "rxx"],
                 optimization_level=1, seed_transpiler=42)
print("회로: 깊이 %d / 게이트 %d" % (qc_t.depth(), sum(qc_t.count_ops().values())))

# ---- 제출 (무료) ----
from qiskit_ionq import IonQProvider
backend = IonQProvider(key).get_backend("simulator")
print("제출 중...")
counts = backend.run(qc_t, shots=SHOTS).get_counts()
print("회수: 고유 상태 %d개 / 총 %d샷" % (len(counts), sum(counts.values())))
json.dump({k: int(v) for k, v in counts.items()},
          open("ionq_probe_counts.json", "w"), indent=0)

# ---- 직접 대조 ----
tot = sum(counts.values())
print()
print("[대조] 비트 순서 두 가지로 최적 적중 세기")
for tag, conv in (("뒤집음 (현재 score 방식)", lambda s: s[::-1]),
                  ("그대로", lambda s: s)):
    hit = 0
    emin_seen = 1e18
    for bs, c in counts.items():
        t = conv(bs.replace(" ", ""))
        idx = int(t[::-1], 2)          # t[0]=변수0 -> 정수 인덱스
        e = Eg[idx]
        emin_seen = min(emin_seen, e)
        if idx in opt:
            hit += c
    print("  %-24s 적중 %5d/%d = %.5f | 관측 최소 에너지 %.3f"
          % (tag, hit, tot, hit / tot, emin_seen))

print()
print("[분포] 상위 8개 상태의 에너지")
top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
for bs, c in top:
    t = bs.replace(" ", "")[::-1]
    idx = int(t[::-1], 2)
    print("  %s  %4d회 (%.3f)  에너지 %9.3f  %s"
          % (bs, c, c / tot, Eg[idx], "★최적" if idx in opt else ""))

print()
print("[검산] 최적 상태가 counts 에 있는가")
for i in sorted(opt):
    b_fwd = bits_of(i)          # 변수0 왼쪽
    b_rev = b_fwd[::-1]         # Qiskit 표기
    print("  변수0왼쪽 %s -> counts 에 %s" % (b_fwd, counts.get(b_fwd, 0)))
    print("  Qiskit표기 %s -> counts 에 %s" % (b_rev, counts.get(b_rev, 0)))
print()
print("저장: ionq_probe_counts.json")