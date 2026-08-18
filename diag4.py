# -*- coding: utf-8 -*-
"""
diag4.py — B1/B2/D/E 의 "켜진 변수 수" 확인 (심사평 1 증거 마무리)

  cd C:\\Users\\kimyo\\Desktop\\qsettle
  C:/Users/kimyo/miniconda3/envs/qsettle/python.exe diag4.py

build_stage_problem 은 Instance 가 아니라 QUBO 를 돌려주므로(확인 완료),
QUBO 전수탐색으로 최적 상태를 직접 본다.
  켜진 변수 0 = "아무것도 안 하기"가 최적이었다는 뜻 (자명해 확정)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import cloud1_pasqal as P

try:
    from pulser.devices import AnalogDevice as DEV
except Exception:
    DEV = None

print(f"{'단계':<4}{'큐빗':>5}{'최적E':>10}{'축퇴':>5}{'켜짐':>5}   판정")
print("-" * 60)
for stage in ["B1", "B2", "D", "E"]:
    try:
        Q, const, info, note = P.build_stage_problem(stage, DEV, 24)
    except Exception as e:
        print(f"{stage:<4}  호출 실패: {type(e).__name__}: {e}")
        continue
    if Q is None:
        print(f"{stage:<4}  생성 실패: {note}")
        continue
    n = Q.shape[0]
    if n > 22:
        print(f"{stage:<4}{n:>5}   전수탐색 상한 초과 — 건너뜀")
        continue
    idx = np.arange(2 ** n, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.float64)
    E = const + np.einsum("si,ij,sj->s", X, Q, X)
    k = int(np.argmin(E))
    lit = int(X[k].sum())
    deg = int((E <= E.min() + 1e-9).sum())
    verdict = ("★자명해 — 아무것도 안 하는 게 최적" if lit == 0
               else f"비자명 ({lit}개 켜짐)")
    print(f"{stage:<4}{n:>5}{E.min():>10.3f}{deg:>5}{lit:>5}   {verdict}")
    print(f"      {note}")

print("-" * 60)
print("표를 통째로 복사해서 클로드에 붙여넣을 것.")