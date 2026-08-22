# -*- coding: utf-8 -*-
"""verify_ionq7.py — IonQ 실기 7발의 결제조합 수치를 원시 counts 에서 전부 재현한다.

토큰·크레딧 불필요. 게이지 언플립 후 결제 비트만 채점한다.
"""
import json, sys
import numpy as np
src = open("recheck_counts.py", encoding="utf-8").read().split("if __name__")[0]
ns = {}
exec(compile(src, "recheck_counts.py", "exec"), ns)
prep, score = ns["prep"], ns["score"]

CASES = [
    ("1차 평시 18q (왜곡)",    "ionq_qpu_counts_01a0134b.json",                  "shock_instance.json", 266),
    ("2차 장애 20q (왜곡)",    "ionq_qpu_counts_01a0144c.json",                  "shock_stress70.json", 193),
    ("3차 eps0 17q (폐기)",    "ionq_qpu_counts_01a01da0.json",                  "shock_eps0.json",       0),
    ("4차 평시 18q (수정)",    "ionq_qpu_counts_01a02802_8e8b_4차평시수정.json",  "shock_instance.json", 251),
    ("5차 eps0 17q (수정)",    "ionq_qpu_counts_01a02802_ae3e_5차eps0.json",     "shock_eps0.json",      24),
    ("6차 영각도 대조군",       "ionq_qpu_counts_01a028fb_6차영각도.json",         "shock_instance.json", 233),
    ("7차 디바이어싱",          "ionq_qpu_counts_01a028fd_7차디바이어싱.json",      "shock_instance.json", 296),
]

print("=" * 78)
print("IonQ 실기 7발 — 결제조합 수치를 원시 counts 에서 재현")
print("=" * 78)
print("%-24s %6s %8s %8s  %s" % ("차수", "샷", "관측", "확정수치", "판정"))
print("-" * 78)
allok = True
for tag, cp, ip, expect in CASES:
    P = prep(ip)
    shots, rows, best = score(cp, P)
    got = sum(c for s, f, c, _ in rows if abs(s - best) < 1e-9 and f)
    ok = (got == expect)
    allok &= ok
    print("%-24s %6d %8d %8d  %s" % (tag, shots, got, expect, "일치" if ok else "★불일치"))
print("-" * 78)
print("7발 전부 재현: %s" % allok)
if not allok:
    sys.exit(1)
