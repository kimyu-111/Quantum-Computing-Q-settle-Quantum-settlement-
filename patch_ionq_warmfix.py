# PATCH_IONQ_WARMFIX_V1
# patch_ionq_warmfix.py — 워름스타트 시작상태를 게이지 좌표로 올바르게 옮긴다 (편집 1곳)
#
# 문제
#   patch_ionq_warm.py 가 넣은 코드는 게이지 변환된 Q 에 relax_qubo 를 "다시" 돌린다.
#   relax_qubo 는 휴리스틱이라 좌표계를 바꾸면 원본 해의 뒤집힌 버전이 아니라
#   전혀 다른 국소해로 간다 (실측: 최대 차이 0.8).
#   그 결과 원본 좌표에서 최적화한 각도와 시작점이 어긋나
#   에너지점수는 정상(0.73)인데 성공확률만 정확히 0 이 된다.
#
# 검증 (18큐빗 교착, 시드30 워름0.10 각도)
#   로컬 원본좌표 기준        p=1 0.04737 / p=2 0.05641
#   현재 패치(게이지 재완화)    p=1 0.00000 / p=2 0.00000
#   수정안(원본완화 -> flip)   p=1 0.04737 / p=2 0.05641   <- 소수점까지 일치
#
# 수정
#   원본 대칭형 Q 에서 relax_qubo 를 풀고, flips 로 게이지 좌표로 옮긴다.
#     c_gauged = where(flips, 1 - c_orig, c_orig)
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\patch_ionq_warmfix.py

import os, sys, shutil, py_compile

SRC = "cloud2_ionq.py"
BAK = "cloud2_ionq.py.bak_warmfix"

ANCHOR = '''        _Qsym = C.upper_to_sym(B._step_to_upper(Q))
        _cstar = np.clip(np.asarray(C.relax_qubo(_Qsym, 0.0), float),
                         args.warm_eps, 1 - args.warm_eps)
        _th = 2 * np.arcsin(np.sqrt(_cstar))'''

NEW = '''        # ★ 게이지 좌표에서 relax_qubo 를 다시 풀면 안 된다.
        #   휴리스틱이라 원본 해의 뒤집힌 버전이 아닌 다른 국소해로 간다(실측 차이 0.8).
        #   원본 좌표에서 최적화한 각도와 어긋나 성공확률만 0 이 된다.
        #   -> 원본에서 풀고 flips 로 옮긴다.
        _c0 = np.asarray(C.relax_qubo(Q_raw, const_raw), float) \\
            if Q_raw.shape == Q.shape and np.allclose(Q_raw, Q_raw.T) \\
            else np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_raw)),
                                         const_raw), float)
        _fl = np.asarray(flips, dtype=bool)
        _c0 = np.where(_fl, 1.0 - _c0, _c0)          # 게이지 좌표로 이동
        _cstar = np.clip(_c0, args.warm_eps, 1 - args.warm_eps)
        _th = 2 * np.arcsin(np.sqrt(_cstar))
        print(f"  워름 시작상태: 원본에서 완화 후 flip {int(_fl.sum())}개 적용 "
              f"(게이지 재완화 금지 - 성공확률 0 원인)")'''

def main():
    if not os.path.exists(SRC):
        print("FAIL: %s 없음" % SRC); sys.exit(1)
    src = open(SRC, encoding="utf-8").read()

    if "게이지 재완화 금지" in src:
        print("이미 패치됨. 변경 없음."); return
    if "_Qsym = C.upper_to_sym" not in src:
        print("FAIL: patch_ionq_warm.py 를 먼저 적용해야 한다."); sys.exit(1)

    c = src.count(ANCHOR)
    if c != 1:
        print("FAIL: 앵커 %d개 (1개여야 함). 아래 블록이 원본과 다른지 확인할 것:" % c)
        print(ANCHOR)
        sys.exit(1)

    shutil.copy2(SRC, BAK); print("백업:", BAK)
    open(SRC, "w", encoding="utf-8").write(src.replace(ANCHOR, NEW, 1))

    try:
        py_compile.compile(SRC, doraise=True)
    except Exception as e:
        shutil.copy2(BAK, SRC)
        print("FAIL: 컴파일 오류 -> 원본 복구.", repr(e)[:200]); sys.exit(1)

    print("패치 완료 (1곳). 컴파일 OK.")
    print("되돌리기:  Copy-Item %s %s -Force" % (BAK, SRC))
    print()
    print("검증 실행 (무료):")
    print("  --target sim --instance shock_instance.json --layers 1 \\")
    print("  --angles ionq_shock_s30.json --angle-variant 워름0.10 --warm-eps 0.10 \\")
    print("  --seeds 1 --shots 4000")
    print()
    print("합격선: 성공확률 4% 이상 (4000샷이면 약 190회). 미달이면 발사 금지.")

if __name__ == "__main__":
    main()