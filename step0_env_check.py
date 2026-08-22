"""
step0_env_check.py — 제일 먼저 이걸 돌린다

내 컴퓨터에 3사 SDK 가 깔려 있는지, 버전이 몇인지 확인하고
없는 것은 설치 명령을 알려준다. 토큰 불필요.

실행:  python step0_env_check.py
"""

import importlib
import sys

CHECKS = [
    ("numpy",             "numpy",              "pip install numpy"),
    ("pulser",            "pulser",             "pip install pulser"),
    ("pulser_simulation", "pulser_simulation",  "pip install pulser-simulation"),
    ("perceval",          "perceval",           "pip install perceval-quandela"),
    ("qiskit",            "qiskit",             "pip install qiskit"),
    ("qiskit_aer",        "qiskit_aer",         "pip install qiskit-aer"),
    ("matplotlib",        "matplotlib",         "pip install matplotlib"),
]

# 계정이 열린 뒤에 필요한 것들 (지금 없어도 정상)
CLOUD_CHECKS = [
    ("pulser_pasqal", "pulser_pasqal", "pip install pulser-pasqal"),
    ("qiskit_ionq",   "qiskit_ionq",   "pip install qiskit-ionq"),
]


def check(items, title, required):
    print(f"\n[{title}]")
    missing = []
    for label, mod, cmd in items:
        try:
            m = importlib.import_module(mod)
            print(f"  OK    {label:22s} {getattr(m, '__version__', '(버전 미표시)')}")
        except Exception as e:
            mark = "없음" if not required else "필요"
            print(f"  {mark}  {label:22s} -> {cmd}")
            missing.append(cmd)
    return missing


def main():
    print("=" * 66)
    print("QRC2026 로컬 환경 점검")
    print(f"Python {sys.version.split()[0]}")
    print("=" * 66)

    missing = check(CHECKS, "지금 당장 필요 (토큰 없이 돌리는 것)", True)
    check(CLOUD_CHECKS, "계정 열린 뒤 필요 (지금 없어도 정상)", False)

    print("\n" + "=" * 66)
    if missing:
        print("설치할 것:")
        print("  pip install " + " ".join(
            sorted({c.replace("pip install ", "") for c in missing})))
    else:
        print("전부 준비됨. step1 부터 순서대로 돌려라.")
        print("  python step2_quandela_local.py")
        print("  (step1/step3 은 개발 저장소 전용이며 본 패키지에 없습니다.")
        print("   파스칼·IonQ 로컬 검증은 qs_selftest.py 와 qsettle_diagnose.py 가 대신합니다.)")
    print("=" * 66)


if __name__ == "__main__":
    main()