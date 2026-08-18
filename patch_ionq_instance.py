# PATCH_IONQ_INSTANCE_V1
# patch_ionq_instance.py — cloud2_ionq.py 에 --instance 옵션을 추가한다 (편집 2곳)
#
#   (1) argparse 에 --instance 추가
#   (2) 문제 준비 블록에서, --instance 가 주어지면 JSON 을 읽어 쓰고 합성 탐색을 건너뛴다
#
# 왜 필요한가
#   현재 cloud2_ionq 는 B.make_instance 로 합성 문제를 만든다. 이건 B1/D/E 가 자명해였던
#   그 경로다(은행 CSV 미포함). 교착 인스턴스를 넣지 않으면 IonQ 결과도 심사평 1에 답을 못 한다.
#
# 규약 주의 (8/16 파스칼 사고의 재발 방지)
#   qs_core.build_qubo 는 대칭형 Q 를 돌려준다. cloud2_ionq / qs_bridge 는 step 규약을 기대한다.
#   그래서 반드시 B.to_step_convention 을 거친다. 이 한 줄을 빼면 결합이 절반이 되어
#   전혀 다른 문제를 풀게 된다(파스칼 SHOCK 배치에서 실제로 발생: 최적 -11 -> -13, 결제 8건 -> 3건).
#
# 원본은 cloud2_ionq.py.bak_instance 로 백업. 재실행하면 이미 패치됨을 알리고 종료.
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\patch_ionq_instance.py

import os, sys, shutil, py_compile

SRC = "cloud2_ionq.py"
BAK = "cloud2_ionq.py.bak_instance"

ANCHOR_ARG = '''    ap.add_argument("--layers", type=int, default=2)'''

NEW_ARG = '''    ap.add_argument("--instance", default=None,
                    help="교착 인스턴스 JSON 경로. 주면 합성 탐색 대신 이 문제를 쓴다")
'''

ANCHOR_LOOP = '''    Q_raw = const_raw = info = inst_obj = None
    for nb in (4, 5, 6):'''

NEW_LOOP = '''    Q_raw = const_raw = info = inst_obj = None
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
        print(f"\\n[인스턴스] {args.instance}")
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
    for nb in (() if Q_raw is not None else (4, 5, 6)):'''

def main():
    if not os.path.exists(SRC):
        print("FAIL: %s 없음. qsettle 폴더에서 실행할 것." % SRC); sys.exit(1)
    src = open(SRC, encoding="utf-8").read()

    if "--instance" in src and "to_step_convention" in src:
        print("이미 패치됨. 변경 없음.")
        print("사용:  --target sim --instance shock_instance.json")
        return

    for name, anchor in (("argparse", ANCHOR_ARG), ("문제 준비 블록", ANCHOR_LOOP)):
        c = src.count(anchor)
        if c != 1:
            print("FAIL: %s 앵커 %d개 (1개여야 함). 수동 편집 필요." % (name, c))
            sys.exit(1)

    shutil.copy2(SRC, BAK)
    print("백업:", BAK)

    out = src.replace(ANCHOR_ARG, NEW_ARG + ANCHOR_ARG, 1)
    out = out.replace(ANCHOR_LOOP, NEW_LOOP, 1)
    open(SRC, "w", encoding="utf-8").write(out)

    try:
        py_compile.compile(SRC, doraise=True)
    except Exception as e:
        shutil.copy2(BAK, SRC)
        print("FAIL: 컴파일 오류 -> 원본 복구함.", repr(e)[:200]); sys.exit(1)

    print("패치 완료 (argparse 1곳 + 문제 준비 1곳). 컴파일 OK.")
    print("되돌리기:  Copy-Item %s %s -Force" % (BAK, SRC))
    print()
    print("다음 실행 (무료, 제출 안 함):")
    print("  --target none --instance shock_instance.json")

if __name__ == "__main__":
    main()