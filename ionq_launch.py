# IONQ_LAUNCH_V4
# ionq_launch.py — 검증된 경로로 IonQ 에 제출한다.
#
# 왜 이 파일인가
#   cloud2_ionq.py 는 패치를 세 번 거치며 회로가 어긋났다(게이트 145 vs 163).
#   ionq_counts_probe.py 로 만든 회로는 시뮬에서 성공확률 2.98%(119/4000)를 실측했다.
#   그 검증된 경로를 그대로 쓴다.
#
# 안전장치
#   · 기본은 시뮬레이터(무료). 실기는 --target qpu --live --confirm-usd 를 모두 줘야 한다.
#   · 제출 전 회로·과금 근거를 출력하고, --live 가 없으면 그 자리에서 멈춘다.
#   · 정답지 대조(e_best) 실패 시 자동 중단.
#
# 실행
#   시뮬(무료):
#     & ...\python.exe -X utf8 -u .\ionq_launch.py --target sim --shots 4000
#   실기:
#     & ...\python.exe -X utf8 -u .\ionq_launch.py --target qpu --shots 1000 --live --confirm-usd 40

import os, sys, json, math, argparse
import numpy as np
from qiskit import transpile

import qs_core as C
import qs_bridge as B
import cloud2_ionq as CI          # qubo_to_ising / build_qaoa / energy_span 만 빌려 쓴다

def slack_layout_fixed(inst):
    """잔고 0 + 수취 0 은행도 제약을 받게 한다 (qsrun / gridlock_scan 과 동일).
       이 패치가 없으면 반칙 답이 최적으로 계산된다 — 실측: 스트레스 20큐빗에서
       e_best -18.0(위반량 2.0) vs 패치 후 -15.5(위반 0)."""
    npay = len(inst.payments); n = npay; specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank); rhs = inst.balances[bank]
        if sum(max(0.0, float(x)) for x in c) <= rhs:
            continue
        sw = C.slack_weights(c, rhs)
        idxs = list(range(n, n + len(sw))); n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


C.slack_layout = slack_layout_fixed
ap = argparse.ArgumentParser()
ap.add_argument("--target", choices=["none", "sim", "qpu"], default="sim")
ap.add_argument("--instance", default="shock_instance.json")
ap.add_argument("--angles", default="ionq_shock_s30.json")
ap.add_argument("--angle-variant", default=None, help="생략하면 점수 최고")
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--warm-eps", type=float, default=0.10)
ap.add_argument("--shots", type=int, default=4000)
ap.add_argument("--backend", default="ionq_qpu")
ap.add_argument("--noise", default=None, help="시뮬에서 잡음 모형 (예: forte-1)")
ap.add_argument("--live", action="store_true")
ap.add_argument("--confirm-usd", type=float, default=None)
ap.add_argument("--seed-transpiler", type=int, default=42)
ap.add_argument("--out", default="ionq_launch_result.json")
ap.add_argument("--fetch", default=None, help="제출한 job id 로 결과만 회수·채점")
ap.add_argument("--no-warm", action="store_true",
                help="워름스타트를 끄고 표준 QAOA(|+> 초기 + RX 믹서)로 쏜다. "
                     "비워름 변형(기본·꼬리평균·어닐링출발·사다리) 각도를 쓸 때 필수.")
ap.add_argument("--debias", action="store_true", help="IonQ 디바이어싱을 켠다")
args = ap.parse_args()

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

print("=" * 76)
print("IonQ 발사 스크립트 (검증 경로)")
print("=" * 76)

key = os.environ.get("IONQ_API_KEY")
if not key:
    sys.exit("FAIL: IONQ_API_KEY 필요")

# ---- 1. 인스턴스 ----
r = json.load(open(args.instance, encoding="utf-8"))
banks = list(r["banks"])
inst = C.Instance(banks, [tuple(p) for p in r["payments"]],
                  dict(r["balances"]), set(banks), dict(r["meta"]))
W = tuple(r.get("weights", (1.0, 0.0, 0.5)))
Qs, const, npay, n, _ = C.build_qubo(inst, W)
ref = C.exact_reference(inst, W)
aud = r.get("audit", {})
print("\n[인스턴스] %s" % args.instance)
print("  큐빗 %d (결제 %d + 슬랙 %d) / weights %s" % (n, npay, n - npay, W))
print("  e_best 계산 %.1f / audit %s" % (ref["e_best"], aud.get("e_best")))
if aud.get("e_best") is not None and abs(float(ref["e_best"]) - float(aud["e_best"])) > 1e-6:
    sys.exit("  ★정답지 불일치 — 중단")
print("  정답지 일치 확인")

# ---- 2. 규약 변환 + 게이지 ----
Q_step = B.to_step_convention(Qs)
Qg, flips, resid, constg, meta = B.gauge_transform(Q_step, const)
flips = np.asarray(flips, dtype=bool)
if not meta.get("all_removed", False):
    sys.exit("  ★게이지 후에도 음수 결합 잔존 — 중단")
print("  게이지 통과 (flip %d개, 잔여 음수비 %.4f)" % (int(flips.sum()), resid))

# ---- 3. 전수 최적 상태 (판정 기준) ----
N = 1 << n
ar = np.arange(n)
Ug = np.triu(Qg, 1) + np.diag(np.diag(Qg))
Eg = np.empty(N)
for s in range(0, N, 1 << 16):
    idx = np.arange(s, min(N, s + (1 << 16)), dtype=np.int64)
    X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
    Eg[s:s + len(idx)] = np.einsum("si,ij,sj->s", X, Ug, X) + constg
e_best, e_rand = float(Eg.min()), float(Eg.mean())
opt = set(np.where(Eg < e_best + 1e-6)[0].tolist())
print("  게이지 좌표 최소 %.3f / 최적 상태 %d개 / 무작위 기준 %.2e"
      % (e_best, len(opt), len(opt) / N))

# ---- 4. 각도 + 워름 ----
rows = [x for x in json.load(open(args.angles, encoding="utf-8"))["rows"]
        if x.get("angles") and x.get("p") == args.layers
        and x.get("energy_score") is not None
        and (args.angle_variant is None or x.get("variant") == args.angle_variant)]
if not rows:
    sys.exit("  ★%s 에서 p=%d 각도를 못 찾음" % (args.angles, args.layers))
best = max(rows, key=lambda x: x["energy_score"])
a = np.asarray(best["angles"], float)
# 규약 이중 적용 수정 (2026-08-18): cloud2_ionq.qubo_to_ising 은 첫 줄에서
# sym_to_upper 를 적용하는데, Qg 는 이미 step 규약(비대각 한 번)이라
# 결합이 2배가 된다. 대칭 규약으로 되돌려 넘긴다.
# 검증: 기울기 1.0000 / 잔차 1e-12 / 최적해 보존 (평시·장애·eps0 전부)
h, J, off = CI.qubo_to_ising(C.upper_to_sym(B._step_to_upper(Qg)))
span = CI.energy_span(h, J)
gam, bet = a[:args.layers] / max(span, 1e-12), a[args.layers:]
c0 = np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_step)), const), float)
c0 = np.where(flips, 1.0 - c0, c0)
# ---- 회로 구조 게이트 (2026-08-18 3차 사고) ----
# 비워름 변형 각도를 워름 회로에 태우면 검증한 회로와 다른 것이 나간다.
import qs_ionq as _QI
_v = best.get("variant")
if _v in _QI.VARIANTS:
    _need_warm = _QI.VARIANTS[_v][2] is not None
    if _need_warm == args.no_warm:
        sys.exit("  ★회로 구조 불일치 — 변형 '%s' 는 %s 인데 회로는 %s 다.\n"
                 "    %s" % (safe(_v),
                             "워름" if _need_warm else "비워름",
                             "비워름" if args.no_warm else "워름",
                             "--no-warm 을 빼라" if _need_warm else "--no-warm 을 붙여라"))          # ★ 게이지 좌표로 이동 (재완화 금지)
if args.no_warm: c0 = np.full(n, 0.5)
th = 2 * np.arcsin(np.sqrt(np.clip(c0, args.warm_eps, 1 - args.warm_eps)))
print("\n[각도] %s / 변형 %s / 시드 %s / 시뮬 점수 %.4f"
      % (args.angles, safe(best.get("variant")), best.get("seed"), best["energy_score"]))
print("  span %.1f | 감마 %.4f -> 보정 %.3e | theta [%.3f, %.3f]"
      % (span, a[0], gam[0], th.min(), th.max()))

# ---- 5. 회로 ----
qc = CI.build_qaoa(h, J, gam, bet, thetas=th)
qc_t = transpile(qc, basis_gates=["rz", "ry", "rx", "rxx"],
                 optimization_level=1, seed_transpiler=args.seed_transpiler)
ops = dict(qc_t.count_ops())
g_all = sum(v for k, v in ops.items() if k != "measure")
g_two = sum(v for k, v in ops.items() if k in ("rxx", "cx", "ms", "zz"))
print("\n[회로] 깊이 %d / 게이트 %d / 2큐빗 %d" % (qc_t.depth(), g_all, g_two))
print("  %s" % safe(ops))
print("  과금 근거: 1큐빗 게이트샷 %s / 2큐빗 %s"
      % (format((g_all - g_two) * args.shots, ","), format(g_two * args.shots, ",")))

report = dict(instance=args.instance, qubits=n, npay=npay, weights=list(W),
              e_best=e_best, degeneracy=len(opt), span=span,
                  circuit_structure=("no_warm" if args.no_warm else "warm"),
              angles=dict(file=args.angles, variant=best.get("variant"),
                          seed=best.get("seed"), sim_score=best["energy_score"],
                          raw=[float(v) for v in a]),
              circuit=dict(depth=qc_t.depth(), gates=g_all, two_qubit=g_two, ops=ops),
              shots=args.shots, layers=args.layers, warm_eps=args.warm_eps,
              seed_transpiler=args.seed_transpiler, target=args.target)

def judge(counts, tag):
    tot = sum(counts.values())
    hit = 0; acc = 0.0; emin = 1e18
    for bs, c in counts.items():
        idx = int(bs.replace(" ", ""), 2)     # 오른쪽이 큐빗0 (Qiskit)
        e = float(Eg[idx])
        acc += e * c
        emin = min(emin, e)
        if idx in opt:
            hit += c
    em = acc / tot
    es = (e_rand - em) / (e_rand - e_best)
    print("  [%s] 샷 %d / 고유 %d | 성공 %d = %.5f (무작위 대비 %.0f배)"
          % (tag, tot, len(counts), hit, hit / tot, (hit / tot) / (len(opt) / N)))
    print("        에너지점수 %.4f | 관측 최소 %.3f" % (es, emin))
    return dict(shots=tot, unique=len(counts), hits=hit,
                success_prob=hit / tot, energy_score=es, min_energy=emin)

from qiskit_ionq import IonQProvider, ErrorMitigation
provider = IonQProvider(key)

# --fetch 가 있으면 제출하지 않고 이미 낸 job 결과만 가져와 채점한다
if args.fetch:
    backend = provider.get_backend(args.backend)
    job = backend.retrieve_job(args.fetch)
    print("\n[회수] job %s / 상태 %s" % (args.fetch, job.status()))
    counts = job.get_counts()
    report["qpu_result"] = judge(counts, "qpu")
    json.dump({k: int(v) for k, v in counts.items()},
              open("ionq_qpu_counts_%s.json" % args.fetch[:8], "w"), indent=0)
    json.dump(report, open(args.out, "w"), indent=1, default=str)
    print("\n저장: %s" % args.out)
    sys.exit(0)

if args.target == "none":
    print("\n연결 확인만. 아무것도 제출하지 않았다.")
elif args.target == "sim":
    print("\n[시뮬레이터] 무료")
    backend = provider.get_backend("simulator")
    kw = {"shots": args.shots}
    if args.noise:
        kw["noise_model"] = args.noise
    counts = backend.run(qc_t, **kw).get_counts()
    report["noise"] = args.noise
    report["sim"] = judge(counts, "sim" + (("/" + args.noise) if args.noise else "/ideal"))
    counts_path = args.out.replace(".json", "") + "_counts.json"
    json.dump({k: int(v) for k, v in counts.items()},
              open(counts_path, "w"), indent=0)
    print("  counts 저장: %s" % counts_path)
else:
    print("\n[실기] 백엔드 %s / 샷 %d" % (args.backend, args.shots))
    if not args.live:
        print("  [중단] --live 가 있어야 제출한다.")
        print("  비용 확인 후: --target qpu --live --confirm-usd 금액")
        json.dump(report, open(args.out, "w"), indent=1, default=str)
        sys.exit(0)
    if args.confirm_usd is None:
        sys.exit("  [중단] --confirm-usd 로 예상 비용을 명시할 것")
    print("  확인 비용 $%.2f" % args.confirm_usd)
    backend = provider.get_backend(args.backend)
    job = backend.run(qc_t, shots=args.shots,
                        error_mitigation=(ErrorMitigation.DEBIASING if args.debias
                                    else ErrorMitigation.NO_DEBIASING))
    jid = str(job.job_id())
    print("  제출 성공. job id = %s" % jid)
    report["qpu"] = dict(job_id=jid, backend=args.backend, shots=args.shots,
                                confirm_usd=args.confirm_usd, debiasing=bool(args.debias))

json.dump(report, open(args.out, "w"), indent=1, default=str)
print("\n저장: %s" % args.out)
print("=" * 76)