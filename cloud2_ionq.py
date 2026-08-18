"""
cloud2_ionq.py — IonQ 클라우드 (무료 시뮬레이터 -> 비용 견적 -> 실기)

★ 안전 설계 — $900 은 되돌릴 수 없다
   · 기본 동작은 '연결 확인'뿐이다.
   · 시뮬레이터(--target sim)는 무료다. 마음껏 쓴다.
   · 실기(--target qpu)는 --live 와 --confirm-usd 를 둘 다 줘야 제출된다.

★ 확인된 제약 (검색으로 확인, 계정 열리면 재확인할 것)
   · 클라우드 시뮬레이터는 이상·잡음 모두 무료
   · Forte 계열 실기는 36큐빗이지만 <시뮬레이션은 최대 29큐빗>
     -> 기획서 4-4 의 "노이즈 시뮬레이터 36큐빗"은 실행 불가.
        29로 낮추고 그 사유를 덱에 한 줄 적을 것 (변경 자체는 감점 아님).
   · noise_model="ideal" 로 두면 샷이 아니라 '확률'이 돌아온다.
     측정 분포 그림을 만들려면 반드시 잡음 모형을 지정할 것.
   · job 당 최소 과금이 있다. 작은 job 을 여러 번 던지는 것이 가장 비싼 패턴.
     실기는 한 번에 몰아서 제출한다.

★ 기획서 4-5 규율 적용
   잡음 감쇠량은 512샷 1회로는 측정되지 않는다 (3회 측정에서 부호가 뒤집혔다).
   그래서 이 스크립트는 시드 여러 개를 돌려 중앙값과 사분위로 집계한다.

사용법
   1) 연결 확인만
      python cloud2_ionq.py

   2) 무료 시뮬레이터 — 잡음 재측정 (오늘 밤에 돌릴 것)
      python cloud2_ionq.py --target sim --qubits 12 --seeds 30

   3) 실기 (비용 확인 후)
      python cloud2_ionq.py --target qpu --qubits 12 --live --confirm-usd 25

환경변수 권장:
   export IONQ_API_KEY="..."
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import qs_core as C
import qs_bridge as B
import qs_toy as T

from qiskit import QuantumCircuit, transpile

# ── 공식 「본선 기간 중 양자컴퓨팅 사용 안내」 표 기준 (2026-08-14) ─────────
#   Forte Enterprise 1        QPU        36 Qubits
#   Forte                     QPU        36 Qubits
#   Forte Enterprise 1 Noisy  시뮬레이터  36 Qubits   <- 잡음 시뮬은 36 까지 된다
#   Forte Noisy               시뮬레이터  36 Qubits
#   Aria 1 / Aria 2 Noisy     시뮬레이터  25 Qubits
#   Ideal Simulator           시뮬레이터  29 Qubits   <- 이상 시뮬만 29
#
# ★ 정정: 이전에 "IonQ 시뮬 상한은 29큐빗"이라고 안내했으나 그건 이상
#   시뮬레이터에만 해당한다. 잡음 시뮬은 36큐빗까지 가능하므로
#   기획서 4-4 의 "노이즈 시뮬레이터 36큐빗"은 <수정할 필요가 없다>.
SIM_MAX_QUBITS = {"ideal": 29, "forte-1": 36, "forte-enterprise-1": 36,
                  "aria-1": 25, "aria-2": 25}
IONQ_SIM_MAX_QUBITS = 36        # 잡음 시뮬 기준 최대
BUDGET_USD = 900.0
WEIGHTS = (1.0, 0.3, 0.0)
OUT = "cloud2_ionq_result.json"


# ============================================================================
# 회로 만들기 (step3 과 동일한 정의를 쓴다 — 일관성)
# ============================================================================
def qubo_to_ising(Q):
    """QUBO(x in {0,1}) -> Ising(z in {-1,+1}).  x = (1 - z)/2"""
    Q = C.sym_to_upper(Q) 
    n = Q.shape[0]
    a = np.diag(Q).copy()
    b = Q - np.diag(np.diag(Q))
    h = np.zeros(n)
    J = np.zeros((n, n))
    off = 0.0
    for i in range(n):
        h[i] += -a[i] / 2.0
        off += a[i] / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            if b[i, j] == 0:
                continue
            J[i, j] += b[i, j] / 4.0
            h[i] -= b[i, j] / 4.0
            h[j] -= b[i, j] / 4.0
            off += b[i, j] / 4.0
    return h, J, off


def energy_span(h, J):
    """h, J 로 정의된 이징 에너지의 (최대-최소). 감마 척도 보정에 쓴다.
       qs_ionq 는 에너지를 0~1 로 정규화한 뒤 각도를 최적화하므로,
       원본 스케일 회로에서는 감마를 이 값으로 나눠야 같은 의미가 된다."""
    n = len(h)
    h = np.asarray(h, float)
    Ju = np.triu(np.asarray(J, float), 1)
    lo, hi = np.inf, -np.inf
    ar = np.arange(n)
    for s in range(0, 1 << n, 1 << 16):
        idx = np.arange(s, min(1 << n, s + (1 << 16)), dtype=np.int64)
        X = ((idx[:, None] >> ar[None, :]) & 1).astype(float)
        Z = 1.0 - 2.0 * X
        E = Z @ h + np.einsum("si,ij,sj->s", Z, Ju, Z)
        lo = min(lo, float(E.min())); hi = max(hi, float(E.max()))
    return hi - lo


def build_qaoa(h, J, gammas, betas, thetas=None):
    """thetas 가 주어지면 워름스타트로 만든다.
       시작상태 Ry(theta_i)|0>, 믹서 Ry(-t) Rz(2b) Ry(t)
       — qs_ionq.warm_state / apply_warm_mixer 와 같은 회로다.
       추가되는 건 전부 단일큐빗이라 2큐빗 게이트 수는 변하지 않는다."""
    n = len(h)
    qc = QuantumCircuit(n, n)
    if thetas is None:
        qc.h(range(n))
    else:
        for i in range(n):
            qc.ry(float(thetas[i]), i)
    for g, bt in zip(gammas, betas):
        for i in range(n):
            if abs(h[i]) > 1e-12:
                qc.rz(2 * g * h[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-12:
                    qc.rzz(2 * g * J[i, j], i, j)
        if thetas is None:
            qc.rx(2 * bt, range(n))
        else:
            for i in range(n):
                t = float(thetas[i])
                qc.ry(-t, i)
                qc.rz(2 * bt, i)
                qc.ry(t, i)
    qc.measure(range(n), range(n))
    return qc


def score(counts, Q, const, inst=None, weights=WEIGHTS):
    """
    에너지점수와 성공확률.

    ★ 기준점 정정 (2026-08-14)
      처음에는 '최악 상태'를 0점으로 잡았는데, 그러면 벌점 항 때문에 최악이
      극단값이 되어 무작위로 찍어도 0.80 이 나온다. 전부 1 근처로 몰려
      방법을 못 가른다 (실측 확인).
      팀 코드 qs_ionq.score_counts 는 <무작위 평균>을 0점으로 잡는다.
        energy_score = (e_rand - e_mean) / (e_rand - e_best)
        1.0 = 최적만큼 / 0.0 = 찍기와 같음 / 음수 = 찍기보다 못함
      기획서 확정 수치(워름스타트 0.945, 게이트 0.89 등)가 전부 이 잣대다.
      비교 가능해야 하므로 여기서도 같은 정의를 쓴다.

    Qiskit 비트열은 왼쪽이 최상위 큐빗이라 뒤집는다.
    """
    n = Q.shape[0]
    es = np.array([T.qubo_energy(Q, np.array([(k >> i) & 1 for i in range(n)], float), const)
                   for k in range(1 << n)])
    e_best = float(es.min())
    e_rand = float(es.mean())          # 균등 분포의 기대 에너지 = 찍기 기준선
    if inst is not None:
        try:
            ref = C.exact_reference(inst, weights)
            if ref.get("e_best") is not None:
                e_best, e_rand = float(ref["e_best"]), float(ref["e_rand"])
        except Exception:
            pass

    total = sum(counts.values())
    acc = hit = 0.0
    for bits, c in counts.items():
        x = np.array([int(ch) for ch in bits.replace(" ", "")[::-1]], dtype=float)
        e = T.qubo_energy(Q, x, const)
        acc += e * c
        if abs(e - e_best) < 1e-9:
            hit += c
    e_mean = acc / total
    span = (e_rand - e_best) or 1.0
    return {"energy_score": (e_rand - e_mean) / span,      # qs_core 와 같은 정의
            "energy_score_def": "(e_rand - e_mean)/(e_rand - e_best), 0=찍기 1=최적",
            "success_prob": hit / total,
            "mean_energy": e_mean, "e_best": e_best, "e_rand": e_rand}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key")
    ap.add_argument("--target", choices=["none", "sim", "qpu"], default="none")
    ap.add_argument("--qubits", type=int, default=12, help="문제 크기 상한")
    ap.add_argument("--instance", default=None,
                    help="교착 인스턴스 JSON 경로. 주면 합성 탐색 대신 이 문제를 쓴다")
    ap.add_argument("--angles", default=None,
                    help="시뮬 최적 각도 JSON (ionq_shock_full.json). 없으면 무작위")
    ap.add_argument("--angle-variant", default=None,
                    help="각도를 고를 변형 이름 (예: 워름0.10). 생략하면 점수 최고")
    ap.add_argument("--warm-eps", type=float, default=None,
                    help="워름스타트 eps. 0.10 권장. 생략하면 평범한 |+> 시작")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=30,
                    help="시드 개수. 기획서 4-5 규율은 30")
    ap.add_argument("--noise", default="forte-1",
                    help="잡음 모형. 'ideal' 은 샷 대신 확률을 돌려주니 주의")
    ap.add_argument("--backend", default="qpu.forte-1", help="실기 백엔드 이름")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-usd", type=float, default=None)
    ap.add_argument("--seed-transpiler", type=int, default=42,
                    help="이걸 고정하지 않으면 게이트 수가 실행마다 달라진다")
    ap.add_argument("--opt-level", type=int, default=1, choices=[0, 1, 2, 3],
                    help="IonQ 권고는 0~1. 높이면 공격적 재합성으로 회로가 뒤틀린다")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    print("=" * 76)
    print("IonQ 클라우드")
    print("=" * 76)

    cap = SIM_MAX_QUBITS.get(args.noise, IONQ_SIM_MAX_QUBITS)
    if args.qubits > cap:
        print(f"[경고] {args.qubits}큐빗은 잡음 모형 '{args.noise}' 의 상한 "
              f"{cap} 초과.")
    if args.qubits > SIM_MAX_QUBITS["ideal"]:
        print(f"[참고] 이상 시뮬 상한은 {SIM_MAX_QUBITS['ideal']}큐빗이므로 "
              "무잡음 비교는 그 크기까지만 가능하다.")

    key = args.api_key or os.environ.get("IONQ_API_KEY", "")
    if not key:
        sys.exit("API 키가 없다. --api-key 또는 IONQ_API_KEY 환경변수를 설정할 것")

    from qiskit_ionq import IonQProvider
    provider = IonQProvider(key)
    print("사용 가능한 백엔드:")
    print("  ※ 공용 프로젝트 확인 필수 — 「사용 안내」에 따르면 초대 수락 시")
    print("    개인 프로젝트가 자동 생성되고, KISTI 담당자가 별도의 공용")
    print("    프로젝트를 만들어 리소스를 할당한다. 본선 과제는 <공용 프로젝트>")
    print("    에서 실행해야 한다. 콘솔에서 프로젝트 이름을 반드시 확인할 것.")
    try:
        for b in provider.backends():
            # qiskit-ionq 1.1.x 는 name 이 문자열 속성이다 (메서드 아님).
            nm = b.name if isinstance(getattr(b, "name", None), str) else b.name()
            print(f"  {nm}")
    except Exception as e:
        print(f"  목록 조회 실패: {type(e).__name__}: {e}")

    if args.target == "none":
        print("\n연결 확인만 수행했다. 아무것도 제출하지 않았다.")
        print("시뮬레이터 실행: --target sim --qubits 12 --seeds 30")
        return

    # ── 문제 준비 ─────────────────────────────────────────────────────────
    Q_raw = const_raw = info = inst_obj = None
    if args.instance:
        # ---- 교착 인스턴스 직접 적재 -------------------------------------
        _r = json.load(open(args.instance, encoding="utf-8"))
        _banks = list(_r["banks"])
        inst_obj = C.Instance(_banks, [tuple(p) for p in _r["payments"]],
                              dict(_r["balances"]), set(_banks), dict(_r["meta"]))
        _W = tuple(_r.get("weights", WEIGHTS))
        _Qs, const_raw, _npay, _n, _ = C.build_qubo(inst_obj, _W)
        # ★ 대칭형 -> step 규약. 이 줄이 없으면 결합이 절반이 되어 다른 문제가 된다.
        Q_raw = B.to_step_convention(_Qs)
        info = {"n_banks": len(_banks), "n_payments": _npay, "n_qubits": _n,
                "n_slack": _n - _npay, "seed": _r.get("stress_level", "shock"),
                "source": args.instance, "weights": list(_W)}
        _ref = C.exact_reference(inst_obj, _W)
        _aud = _r.get("audit", {})
        print(f"\n[인스턴스] {args.instance}")
        print(f"  큐빗 {_n} (결제 {_npay} + 슬랙 {_n - _npay}) / weights {_W}")
        print(f"  e_best 계산 {_ref.get('e_best')} / audit 기록 {_aud.get('e_best')}")
        if _aud.get("e_best") is not None and _ref.get("e_best") is not None:
            if abs(float(_ref["e_best"]) - float(_aud["e_best"])) > 1e-6:
                sys.exit("  ★정답지 불일치 — qs_core 상태 확인 후 재실행 (제출 중단)")
            print("  정답지 일치 확인")
        if _n > args.qubits:
            print(f"  주의: 큐빗 {_n} > --qubits {args.qubits} "
                  f"(--qubits 는 합성 탐색 상한이라 여기서는 무시된다)")
        # -----------------------------------------------------------------
    for nb in (() if Q_raw is not None else (4, 5, 6)):
        for cf in (0.5, 0.75, 1.0):
            for sd in range(10):
                q, c0, i0, inst_o = B.make_instance(n_banks=nb, seed=sd,
                                                    core_frac=cf, weights=WEIGHTS)
                if 8 <= i0["n_qubits"] <= args.qubits:
                    Q_raw, const_raw, info, inst_obj = q, c0, i0, inst_o
                    break
            if Q_raw is not None:
                break
        if Q_raw is not None:
            break
    if Q_raw is None:
        sys.exit(f"{args.qubits}큐빗 이하 인스턴스를 못 찾았다")

    Q, flips, resid, const, meta = B.gauge_transform(Q_raw, const_raw)
    n = Q.shape[0]
    print(f"\n문제: 은행 {info['n_banks']} / 결제 {info['n_payments']} / 큐빗 {n}")
    print(f"  잔여 음수 무게비 {meta['after']:.4f}")
    print("  ※ 게이트 방식은 음수 결합에 제약이 없다. 중성원자와 갈라지는 지점이며")
    print("    기획서 판정 규칙 2번('잔여 음수 > 0 이면 게이트 권고')의 근거다.")

    h, J, _ = qubo_to_ising(Q)
    rng = np.random.default_rng(0)

    # ---- 감마 척도 보정 -------------------------------------------------
    _span = energy_span(h, J)
    print(f"\n[각도] 에너지 폭(span) {_span:.1f}")
    print("  qs_ionq 는 0~1 정규화 기준으로 각도를 찾는다. 원본 스케일 회로에서는")
    print("  감마를 span 으로 나눠야 같은 위상이 된다. 이 보정이 없으면 회로가")
    print("  사실상 난수가 된다(실측: 무잡음 에너지점수 -0.047, 찍기 0 보다 낮음).")

    # ---- 각도 결정 -------------------------------------------------------
    _gam = _bet = None
    if args.angles:
        _rows = json.load(open(args.angles, encoding="utf-8")).get("rows", [])
        _cand = [r for r in _rows
                 if r.get("angles") and r.get("energy_score") is not None
                 and r.get("p") == args.layers
                 and (args.angle_variant is None or r.get("variant") == args.angle_variant)]
        if not _cand:
            sys.exit(f"  ★{args.angles} 에서 p={args.layers} 조건에 맞는 각도를 못 찾았다")
        _best = max(_cand, key=lambda r: r["energy_score"])
        _a = np.asarray(_best["angles"], float)
        _gam, _bet = _a[:args.layers], _a[args.layers:]
        print(f"  각도 출처: {args.angles} / 변형 {_best.get('variant')} "
              f"/ 시드 {_best.get('seed')} / 시뮬 에너지점수 {_best['energy_score']}")
    else:
        _gam = rng.uniform(0, np.pi, args.layers)
        _bet = rng.uniform(0, np.pi / 2, args.layers)
        print("  각도 출처: 무작위 (--angles 로 시뮬 최적각을 넣는 것을 권장)")
    _gam_scaled = np.asarray(_gam, float) / max(_span, 1e-12)
    print(f"  감마 {np.round(_gam, 4).tolist()} -> 보정 {np.format_float_scientific(_gam_scaled[0], 3)} 등")
    print(f"  베타 {np.round(_bet, 4).tolist()} (믹서 각도는 보정 불필요)")

    # ---- 워름스타트 -------------------------------------------------------
    _th = None
    if args.warm_eps is not None:
        # ★ 게이지 좌표에서 relax_qubo 를 다시 풀면 안 된다.
        #   휴리스틱이라 원본 해의 뒤집힌 버전이 아닌 다른 국소해로 간다(실측 차이 0.8).
        #   원본 좌표에서 최적화한 각도와 어긋나 성공확률만 0 이 된다.
        #   -> 원본에서 풀고 flips 로 옮긴다.
        # ★ step 규약 Q 도 대칭 행렬이라 allclose(Q, Q.T) 로는 규약을 구분할 수 없다.
        #   조건 없이 항상 qs_core 대칭형으로 되돌린 뒤 완화한다.
        #   (step -> upper -> sym 왕복이 원본 대칭형을 정확히 복원함을 검증)
        _c0 = np.asarray(
            C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_raw)), const_raw), float)
        _fl = np.asarray(flips, dtype=bool)
        _c0 = np.where(_fl, 1.0 - _c0, _c0)          # 게이지 좌표로 이동
        _cstar = np.clip(_c0, args.warm_eps, 1 - args.warm_eps)
        _th = 2 * np.arcsin(np.sqrt(_cstar))
        print(f"  워름 시작상태: 원본에서 완화 후 flip {int(_fl.sum())}개 적용 "
              f"(게이지 재완화 금지 - 성공확률 0 원인)")
        print(f"  워름스타트 eps={args.warm_eps} / theta 범위 "
              f"[{_th.min():.3f}, {_th.max():.3f}] (단일큐빗만 추가, 2큐빗 게이트 불변)")
    else:
        print("  워름스타트 미사용 (--warm-eps 0.10 권장, 시뮬에서 2.4배 우위)")

    qc = build_qaoa(h, J, _gam_scaled, _bet, thetas=_th)
    # IonQ 경고 실측: "Transpiler default optimization_level=2. IonQ (QIS)
    # recommends 0-1 to avoid aggressive re-synthesis". 그래서 기본을 1로 둔다.
    qc_t = transpile(qc, basis_gates=["rz", "ry", "rx", "rxx"],
                     optimization_level=args.opt_level,
                     seed_transpiler=args.seed_transpiler)
    ops = dict(qc_t.count_ops())
    gates = sum(v for k, v in ops.items() if k != "measure")
    two_q = sum(v for k, v in ops.items() if k in ("rxx", "cx", "cz"))
    print(f"\n[회로] 깊이 {qc_t.depth()} / 게이트 {gates} / 2큐빗 {two_q}")
    print(f"  과금 근거: 게이트 x shots = {gates} x {args.shots} = {gates*args.shots:,}")
    print(f"  ※ seed_transpiler={args.seed_transpiler} / optimization_level="
          f"{args.opt_level} 로 고정했다.")
    print("    seed 를 고정하지 않으면 실행마다 게이트 수가 달라져 재현성에서 깎이고,")
    print("    optimization_level 을 2 이상으로 두면 IonQ 가 권고하지 않는")
    print("    공격적 재합성이 일어난다 (콘솔 경고로 확인).")

    report = {"target": args.target, "qubits": n, "instance": info,
              "circuit": {"depth": qc_t.depth(), "gates": gates,
                          "two_qubit": two_q, "ops": ops},
              "shots": args.shots, "seed_transpiler": args.seed_transpiler}

    # ── 시뮬레이터 (무료) ─────────────────────────────────────────────────
    if args.target == "sim":
        backend = provider.get_backend("simulator")
        runs = {}
        for label, noise in (("ideal", "ideal"), ("noisy", args.noise)):
            scores = []
            if label == "ideal":
                # ★ 짝비교를 공정하게 만든다 (2026-08-14 실측으로 발견한 문제)
                #   이상 시뮬은 '확률'을 돌려주므로 그대로 쓰면 무한샷 정확값이
                #   되어, 512샷 유한표본인 잡음 쪽과 조건이 달라진다.
                #   실제로 무잡음 n=1 / 잡음 n=30 으로 비교되어 감쇠 판정이
                #   성립하지 않았다. 확률에서 같은 샷 수로 재표집해 개수를 맞춘다.
                print(f"\n[{label}] 이상 시뮬 — 확률을 받아 {args.shots}샷으로 "
                      f"{args.seeds}회 재표집 (잡음 쪽과 같은 조건)")
                probs = None
                try:
                    job = backend.run(qc_t, shots=args.shots, noise_model="ideal")
                    probs = job.get_counts()
                except Exception as e:
                    print(f"    이상 시뮬 실패: {type(e).__name__}: {e}")
                if probs:
                    keys = list(probs.keys())
                    w = np.array([float(probs[k]) for k in keys], dtype=float)
                    w = w / w.sum()
                    for s in range(args.seeds):
                        draw = np.random.default_rng(1000 + s).multinomial(
                            args.shots, w)
                        cts = {k: int(c) for k, c in zip(keys, draw) if c > 0}
                        m = score(cts, Q, const, inst=inst_obj)
                        scores.append(m["energy_score"])
                        if s == 0:
                            print(f"    첫 재표집: 에너지점수 "
                                  f"{m['energy_score']:.4f} / 성공확률 "
                                  f"{m['success_prob']:.4f}")
                    ex = score({k: float(probs[k]) for k in keys}, Q, const,
                               inst=inst_obj)
                    print(f"    무한샷 정확값(참고): {ex['energy_score']:.4f}")
                    runs["ideal_exact"] = ex["energy_score"]
            else:
                print(f"\n[{label}] 잡음 모형 '{noise}' — 시드 {args.seeds}개, "
                      "집계는 중앙값과 사분위 (기획서 4-5 규율)")
                for s in range(args.seeds):
                    try:
                        job = backend.run(qc_t, shots=args.shots,
                                          noise_model=noise)
                        counts = job.get_counts()
                    except Exception as e:
                        print(f"    시드 {s} 실패: {type(e).__name__}: {e}")
                        continue
                    m = score(counts, Q, const, inst=inst_obj)
                    scores.append(m["energy_score"])
                    if s == 0:
                        print(f"    첫 실행: 에너지점수 {m['energy_score']:.4f} / "
                              f"성공확률 {m['success_prob']:.4f}")
                    elif (s + 1) % 10 == 0:
                        print(f"    {s+1}/{args.seeds} 완료")
            if scores:
                a = np.array(scores)
                runs[label] = dict(n=len(a), median=float(np.median(a)),
                                   q25=float(np.percentile(a, 25)),
                                   q75=float(np.percentile(a, 75)),
                                   min=float(a.min()), max=float(a.max()))
                print(f"    집계: 중앙값 {np.median(a):.4f} "
                      f"[{np.percentile(a,25):.4f}, {np.percentile(a,75):.4f}] "
                      f"(n={len(a)})")
        report["sim"] = runs
        if "ideal" in runs and "noisy" in runs:
            d = runs["ideal"]["median"] - runs["noisy"]["median"]
            iqr = runs["noisy"]["q75"] - runs["noisy"]["q25"]
            print(f"\n[감쇠량] 중앙값 차 {d:+.4f} / 잡음 쪽 사분위폭 {iqr:.4f}")
            print("  ※ 점수 0 은 '무작위로 찍은 것과 같음'을 뜻한다.")
            print("    두 값이 모두 0 근처면 회로가 아직 아무 일도 못 하고 있다는 뜻이며,")
            print("    각도를 최적화하지 않은 경우(무작위 각도)에 흔히 나타난다.")
            verdict = ("감쇠가 산포보다 크다 — 보고 가능" if abs(d) > iqr
                       else "감쇠가 산포에 묻힌다 — 이 수치는 덱에 쓰지 말 것")
            print(f"  판정: {verdict}")
            if d < 0:
                print("  ※ 부호가 음수 = 잡음 쪽이 오히려 좋게 나왔다.")
                print("    후보 원인: (가) 무작위 각도라 상태가 최적이 아니어서")
                print("    잡음이 우연히 도움이 됨 (나) 잡음 모형이 실제로 적용되지")
                print("    않음. 확정하려면 워름스타트 각도로 다시 재야 한다.【추측입니다】")
            report["attenuation"] = {"median_diff": d, "noisy_iqr": iqr,
                                     "resolvable": bool(abs(d) > iqr)}

    # ── 실기 ──────────────────────────────────────────────────────────────
    if args.target == "qpu":
        print(f"\n[실기] 백엔드 {args.backend}")
        print("  순서: 시뮬 검증 -> dry run 비용 확인 -> 디바이어싱 결정 -> 제출")
        print("  디바이어싱: QIS 게이트 + shots>=500 이면 기본 켜짐.")
        print("    중간~큰 회로는 최소 과금액을 넘으므로 켜두는 편이 이득이고,")
        print("    얕은 테스트 회로는 꺼야 크레딧이 절약된다.")
        if not args.live:
            print("\n[중단] 실기 제출은 --live 가 있어야 수행된다.")
            print("  먼저 리소스 추정기로 비용을 확인할 것:")
            print("  https://www.ionq.com/programs/research-credits/resource-estimator")
            print(f"  확인 후: --target qpu --live --confirm-usd <예상비용>")
            return
        if args.confirm_usd is None:
            sys.exit("[중단] --confirm-usd 로 예상 비용을 명시할 것")
        if args.confirm_usd > BUDGET_USD * 0.5:
            sys.exit(f"[중단] 예상 비용 ${args.confirm_usd} 가 예산의 절반을 넘는다. "
                     "한 번에 쓰기엔 위험하다. 회로를 줄이거나 샷을 낮출 것")
        print(f"\n[경고] 실기에 제출한다. 예상 ${args.confirm_usd} / 예산 ${BUDGET_USD}")
        for i in range(5, 0, -1):
            print(f"  {i}초 후 시작... (중단하려면 Ctrl+C)", end="\r")
            time.sleep(1)
        print(" " * 50)
        try:
            backend = provider.get_backend(args.backend)
            job = backend.run(qc_t, shots=args.shots)
            print(f"  제출 성공. job id = {job.job_id()}")
            report["qpu"] = {"job_id": str(job.job_id()),
                             "backend": args.backend, "shots": args.shots}
        except Exception as e:
            print(f"  제출 실패: {type(e).__name__}: {e}")
            report["qpu"] = {"error": f"{type(e).__name__}: {e}"}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()