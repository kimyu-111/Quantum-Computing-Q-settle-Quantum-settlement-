# PATCH_SHOCK_V1
# patch_shock_stage.py - cloud1_pasqal.py 에 SHOCK 단계를 추가한다 (편집 2곳)
#   (1) STAGES dict 에 "SHOCK" 항목  -> argparse choices=list(STAGES) 이므로 인자 자동 인정
#   (2) build_stage_problem 말미에 SHOCK 분기 (shock_qubo.npz 로드 -> B.gauge_transform)
# 원본은 cloud1_pasqal.py.bak_shock 으로 백업. 재실행하면 이미 패치됨을 알리고 종료.
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\patch_shock_stage.py

import os, sys, shutil, py_compile

SRC = "cloud1_pasqal.py"
BAK = "cloud1_pasqal.py.bak_shock"

ANCHOR_STAGES = '''    "C":  dict(shots=0,   expect="REJECT", desc="집중도 3.5 이상 조각",'''

NEW_STAGE = '''    "SHOCK": dict(shots=150, expect="ACCEPT", desc="교착 인스턴스 18큐빗 (은행 원장 기반)",
               axis="심사평1 - 문제 정의 교정"),
'''

ANCHOR_TAIL = '''    return None, None, None, f"알 수 없는 단계 {stage}"'''

NEW_BRANCH = '''    if stage == "SHOCK":
        # 교착(장애) 인스턴스 - shock_instance.json 에서 만든 QUBO 를 그대로 싣는다.
        # 정본: build_shock_qubo.py 산출 shock_qubo.npz (게이지 변환 전 원본)
        # 검증치: 18큐빗 / 최적 -11.0 / 축퇴 2 / 간격 1.5 / 음수 결합 43.6%
        import os as _os
        _p = "shock_qubo.npz"
        if not _os.path.exists(_p):
            return None, None, None, "shock_qubo.npz 없음 - build_shock_qubo.py 먼저 실행"
        _z = np.load(_p)
        _Q0 = np.asarray(_z["Q"], dtype=float)
        _c0 = float(np.asarray(_z["const"]).ravel()[0])
        _Q2, _fl, _rs, _c2, _m2 = B.gauge_transform(_Q0, _c0)
        if not _m2.get("all_removed", False):
            return None, None, None, "제약1 - 게이지 변환 후에도 음수 결합 잔존"
        _info = dict(n_qubits=int(_Q0.shape[0]), seed="shock18",
                     concentration=float("nan"), source="shock_qubo.npz")
        return _Q2, _c2, _info, ("교착 인스턴스 18큐빗 (뒤집은 변수 %d개)" % int(np.sum(_fl)))

'''

def main():
    if not os.path.exists(SRC):
        print("FAIL: %s 없음. qsettle 폴더에서 실행할 것." % SRC); sys.exit(1)
    src = open(SRC, encoding="utf-8").read()

    if '"SHOCK"' in src and 'stage == "SHOCK"' in src:
        print("이미 패치됨. 변경 없음.")
        print("테스트:  --target none --stages SHOCK --offline")
        return

    if src.count(ANCHOR_STAGES) != 1:
        print("FAIL: STAGES 앵커 %d개 (1개여야 함). 수동 편집 필요." % src.count(ANCHOR_STAGES)); sys.exit(1)
    if src.count(ANCHOR_TAIL) != 1:
        print("FAIL: build_stage_problem 말미 앵커 %d개. 수동 편집 필요." % src.count(ANCHOR_TAIL)); sys.exit(1)

    shutil.copy2(SRC, BAK)
    print("백업:", BAK)

    out = src.replace(ANCHOR_STAGES, NEW_STAGE + ANCHOR_STAGES, 1)
    out = out.replace(ANCHOR_TAIL, NEW_BRANCH + ANCHOR_TAIL, 1)
    open(SRC, "w", encoding="utf-8").write(out)

    try:
        py_compile.compile(SRC, doraise=True)
    except Exception as e:
        shutil.copy2(BAK, SRC)
        print("FAIL: 컴파일 오류 -> 원본 복구함.", repr(e)[:200]); sys.exit(1)

    print("패치 완료 (STAGES 1곳 + build_stage_problem 1곳). 컴파일 OK.")
    print("되돌리려면:  Copy-Item %s %s -Force" % (BAK, SRC))
    print()
    print("다음 실행 (샷 0, 접속 없음):")
    print("  --target none --stages SHOCK --offline")

if __name__ == "__main__":
    main()