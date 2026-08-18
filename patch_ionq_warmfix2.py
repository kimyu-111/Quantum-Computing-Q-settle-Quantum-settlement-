# PATCH_IONQ_WARMFIX2_V1
# patch_ionq_warmfix2.py — warmfix 의 조건문 버그를 고친다 (편집 1곳)
#
# 문제
#   patch_ionq_warmfix.py 가 넣은 조건:
#       np.allclose(Q_raw, Q_raw.T)
#   step 규약 Q 도 대칭 행렬이라 이 조건이 True 가 된다.
#   그래서 step 규약 Q 를 그대로 relax_qubo 에 넘기는데,
#   relax_qubo 는 qs_core 대칭형을 기대하므로 결합을 2배로 읽는다.
#
# 실측 (18큐빗 교착, 시드26 워름0.10 p=1)
#   step Q 로 완화 (현재)     성공확률 0.00059 / 에너지점수 0.8568
#   대칭형 변환 후 완화 (수정) 성공확률 0.04737 / 에너지점수 0.7783
#   클라우드 관측            성공확률 0.0000  / 에너지점수 0.8333  <- 현재 패치와 같은 패턴
#
# 수정: 조건문을 없애고 항상 대칭형으로 변환한 뒤 완화한다.
#   upper_to_sym(_step_to_upper(Q_step)) 은 원본 대칭형을 정확히 복원한다(검증 완료).
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\patch_ionq_warmfix2.py

import os, sys, shutil, py_compile

SRC = "cloud2_ionq.py"
BAK = "cloud2_ionq.py.bak_warmfix2"

ANCHOR = '''        _c0 = np.asarray(C.relax_qubo(Q_raw, const_raw), float) \\
            if Q_raw.shape == Q.shape and np.allclose(Q_raw, Q_raw.T) \\
            else np.asarray(C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_raw)),
                                         const_raw), float)'''

NEW = '''        # ★ step 규약 Q 도 대칭 행렬이라 allclose(Q, Q.T) 로는 규약을 구분할 수 없다.
        #   조건 없이 항상 qs_core 대칭형으로 되돌린 뒤 완화한다.
        #   (step -> upper -> sym 왕복이 원본 대칭형을 정확히 복원함을 검증)
        _c0 = np.asarray(
            C.relax_qubo(C.upper_to_sym(B._step_to_upper(Q_raw)), const_raw), float)'''

def main():
    if not os.path.exists(SRC):
        print("FAIL: %s 없음" % SRC); sys.exit(1)
    src = open(SRC, encoding="utf-8").read()

    if "규약을 구분할 수 없다" in src:
        print("이미 패치됨. 변경 없음."); return
    if "_c0 = np.asarray" not in src:
        print("FAIL: patch_ionq_warmfix.py 를 먼저 적용해야 한다."); sys.exit(1)

    c = src.count(ANCHOR)
    if c != 1:
        print("FAIL: 앵커 %d개 (1개여야 함). 아래와 다른지 확인:" % c)
        print(ANCHOR); sys.exit(1)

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
    print("검증 (무료):")
    print("  --target sim --instance shock_instance.json --layers 1 \\")
    print("  --angles ionq_shock_s30.json --angle-variant 워름0.10 --warm-eps 0.10 \\")
    print("  --seeds 1 --shots 4000")
    print()
    print("합격선: 성공확률 0.04 근처 (4000샷이면 약 190회).")
    print("        에너지점수는 0.78 근처로 내려간다 - 정상이다.")

if __name__ == "__main__":
    main()