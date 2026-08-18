# -*- coding: utf-8 -*-
"""
diag3.py — 왜 호출이 실패하는지 그대로 보여준다.

  cd C:\\Users\\kimyo\\Desktop\\qsettle
  C:/Users/kimyo/miniconda3/envs/qsettle/python.exe diag3.py

출력 전체를 복사해서 클로드에 붙여넣을 것.
"""
import inspect
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import qs_core as C
import cloud1_pasqal as P

print("=" * 66)
print(" [1] build_stage_problem 본문")
print("=" * 66)
try:
    src = inspect.getsource(P.build_stage_problem)
    print(src[:3000])
    if len(src) > 3000:
        print(f"... (총 {len(src)}자, 3000자에서 자름)")
except Exception as e:
    print("소스 못 읽음:", e)

print("\n" + "=" * 66)
print(" [2] STAGE_ALIAS 와 모듈이 쓰는 것들")
print("=" * 66)
print("STAGE_ALIAS =", getattr(P, "STAGE_ALIAS", "없음"))
mods = [n for n in dir(P)
        if not n.startswith("_") and type(getattr(P, n)).__name__ == "module"]
print("import 한 모듈:", mods)
funcs = [n for n in dir(P)
         if not n.startswith("_") and callable(getattr(P, n))
         and getattr(getattr(P, n), "__module__", "") == "cloud1_pasqal"]
print("자체 함수:", funcs)

print("\n" + "=" * 66)
print(" [3] 실제 호출 — 에러를 숨기지 않는다")
print("=" * 66)

devs = []
try:
    import pulser.devices as PD
    for name in ("AnalogDevice", "DigitalAnalogDevice", "MockDevice"):
        dv = getattr(PD, name, None)
        if dv is not None:
            devs.append((name, dv))
except Exception as e:
    print("pulser.devices 실패:", e)
devs.append(("None", None))

for dname, dv in devs:
    print(f"\n--- device = {dname}, max_qubits = 24, stage = 'B1' ---")
    try:
        got = P.build_stage_problem("B1", dv, 24)
        print("  성공. 반환형:", type(got).__name__)
        if isinstance(got, (tuple, list)):
            print("  길이", len(got), "/ 원소 타입:",
                  [type(g).__name__ for g in got])
        elif isinstance(got, dict):
            print("  키:", list(got.keys()))
            print("  값 타입:", {k: type(v).__name__ for k, v in got.items()})
        break
    except Exception:
        lines = traceback.format_exc().strip().splitlines()
        print("  실패:")
        for ln in lines[-4:]:
            print("   ", ln)

print("\n" + "=" * 66)
print(" 위 출력 전체를 복사해서 클로드에 붙여넣을 것")
print("=" * 66)