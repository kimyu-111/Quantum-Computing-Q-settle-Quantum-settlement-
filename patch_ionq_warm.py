# PATCH_IONQ_WARM_V1
# patch_ionq_warm.py — cloud2_ionq.py 의 각도 문제 3종을 한 번에 고친다 (편집 4곳)
#
# 문제
#   1. 감마 척도 : build_qaoa 가 원본 h, J 를 그대로 쓴다. 우리 문제의 에너지 폭은 약 1548 인데
#                  감마를 uniform(0, pi) 에서 뽑으니 정규화 기준으로 0~4864 에 해당한다.
#                  1000배 이상 어긋나 회로가 사실상 난수 발생기가 된다.
#                  실측: 무잡음 에너지점수 -0.047 (찍기 0 보다 낮다)
#   2. 최적 각도 : 시뮬에서 찾은 각도를 안 쓰고 매번 무작위로 뽑는다
#   3. 워름스타트: 0.788 을 낸 방식은 시작상태와 믹서를 둘 다 바꾼 것인데 회로는 평범한 |+> + RX 다
#
# 고치는 방법
#   1. 감마를 span(에너지 최대-최소)으로 나눈다  -> qs_ionq 와 같은 척도가 된다
#   2. --angles 로 ionq_shock_full.json 을 읽어 최적 각도를 쓴다
#   3. --warm-eps 를 주면 시작 Ry(theta) + 믹서 Ry(-t)Rz(2b)Ry(t) 로 바꾼다
#      (전부 단일큐빗이라 2큐빗 게이트는 하나도 안 늘어난다 = 과금 불변)
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\patch_ionq_warm.py

import os, sys, shutil, py_compile

SRC = "cloud2_ionq.py"
BAK = "cloud2_ionq.py.bak_warm"

A1 = '''def build_qaoa(h, J, gammas, betas):
    n = len(h)
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for g, bt in zip(gammas, betas):'''

N1 = '''def energy_span(h, J):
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
    for g, bt in zip(gammas, betas):'''

A2 = '''        qc.rx(2 * bt, range(n))'''

N2 = '''        if thetas is None:
            qc.rx(2 * bt, range(n))
        else:
            for i in range(n):
                t = float(thetas[i])
                qc.ry(-t, i)
                qc.rz(2 * bt, i)
                qc.ry(t, i)'''

A3 = '''    h, J, _ = qubo_to_ising(Q)
    rng = np.random.default_rng(0)
    qc = build_qaoa(h, J, rng.uniform(0, np.pi, args.layers),
                    rng.uniform(0, np.pi / 2, args.layers))'''

N3 = '''    h, J, _ = qubo_to_ising(Q)
    rng = np.random.default_rng(0)

    # ---- 감마 척도 보정 -------------------------------------------------
    _span = energy_span(h, J)
    print(f"\\n[각도] 에너지 폭(span) {_span:.1f}")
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
        _Qsym = C.upper_to_sym(B._step_to_upper(Q))
        _cstar = np.clip(np.asarray(C.relax_qubo(_Qsym, 0.0), float),
                         args.warm_eps, 1 - args.warm_eps)
        _th = 2 * np.arcsin(np.sqrt(_cstar))
        print(f"  워름스타트 eps={args.warm_eps} / theta 범위 "
              f"[{_th.min():.3f}, {_th.max():.3f}] (단일큐빗만 추가, 2큐빗 게이트 불변)")
    else:
        print("  워름스타트 미사용 (--warm-eps 0.10 권장, 시뮬에서 2.4배 우위)")

    qc = build_qaoa(h, J, _gam_scaled, _bet, thetas=_th)'''

A4 = '''    ap.add_argument("--layers", type=int, default=2)'''

N4 = '''    ap.add_argument("--angles", default=None,
                    help="시뮬 최적 각도 JSON (ionq_shock_full.json). 없으면 무작위")
    ap.add_argument("--angle-variant", default=None,
                    help="각도를 고를 변형 이름 (예: 워름0.10). 생략하면 점수 최고")
    ap.add_argument("--warm-eps", type=float, default=None,
                    help="워름스타트 eps. 0.10 권장. 생략하면 평범한 |+> 시작")
'''

def main():
    if not os.path.exists(SRC):
        print("FAIL: %s 없음" % SRC); sys.exit(1)
    src = open(SRC, encoding="utf-8").read()

    if "energy_span" in src and "--warm-eps" in src:
        print("이미 패치됨. 변경 없음.")
        return

    for nm, a in (("build_qaoa 머리", A1), ("믹서", A2), ("호출부", A3), ("argparse", A4)):
        c = src.count(a)
        if c != 1:
            print("FAIL: %s 앵커 %d개 (1개여야 함)" % (nm, c)); sys.exit(1)

    shutil.copy2(SRC, BAK); print("백업:", BAK)
    out = src.replace(A1, N1, 1).replace(A2, N2, 1).replace(A3, N3, 1)
    out = out.replace(A4, N4 + A4, 1)
    open(SRC, "w", encoding="utf-8").write(out)

    try:
        py_compile.compile(SRC, doraise=True)
    except Exception as e:
        shutil.copy2(BAK, SRC)
        print("FAIL: 컴파일 오류 -> 원본 복구.", repr(e)[:200]); sys.exit(1)

    print("패치 완료 (4곳). 컴파일 OK.")
    print("되돌리기:  Copy-Item %s %s -Force" % (BAK, SRC))
    print()
    print("검증 실행 (무료):")
    print("  --target sim --instance shock_instance.json --layers 1 \\")
    print("  --angles ionq_shock_full.json --angle-variant 워름0.10 --warm-eps 0.10 \\")
    print("  --seeds 1 --shots 512")
    print()
    print("합격선: 무잡음 에너지점수 0.7 이상. 못 넘으면 실기 발사 금지.")

if __name__ == "__main__":
    main()