# -*- coding: utf-8 -*-
"""
1단계 진단 — 그냥 실행만 하면 된다.

  python 1_진단.py

이 파일은 두 가지를 확인한다.
  (가) B1/D/E 인스턴스가 "아무것도 못 하는 상태"였는가
  (나) 지금 코드가 지연 가중치(w_d)를 켜고 돌리는가

qsettle 폴더(qs_core.py 가 있는 곳)에 넣고 실행할 것.
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 62)
print(" 1단계 진단")
print("=" * 62)

# ------------------------------------------------------------------
# (가) B1/D/E 인스턴스 진단
# ------------------------------------------------------------------
print("\n[가] B1/D/E 인스턴스 — 아무것도 못 하는 상태였는가?\n")

try:
    import qs_core as C
except Exception as e:
    print(f"  X qs_core.py 를 못 읽음: {e}")
    print("  -> 이 파일을 qs_core.py 가 있는 폴더에 두고 다시 실행")
    raise SystemExit(1)

# 클라우드 스크립트에서 인스턴스 만드는 부분을 찾는다
inst_makers = []
for f in glob.glob("*.py"):
    if f.startswith("1_") or f.startswith("2_"):
        continue
    try:
        src = open(f, encoding="utf-8").read()
    except Exception:
        continue
    for m in re.finditer(r"def\s+(\w*(?:stage|inst|build|make)\w*)\s*\(", src, re.I):
        inst_makers.append((f, m.group(1)))

found = False
try:
    import cloud1_pasqal as P
    cands = [n for n in dir(P) if re.search(r"stage|inst|build|make", n, re.I)]
    print(f"  cloud1_pasqal.py 안에서 찾은 후보 함수: {cands}")
    for name in cands:
        fn = getattr(P, name)
        if not callable(fn):
            continue
        for stage in ["B1", "B2", "D", "E"]:
            for call in (lambda: fn(stage), lambda: fn(stage=stage)):
                try:
                    inst = call()
                except Exception:
                    continue
                if not isinstance(inst, C.Instance):
                    continue
                ref = C.exact_reference(inst, (1.0, 0.0, 0.0))
                nf = ref["n_feasible"]
                verdict = ("★과잉제약 (아무것도 못 함) = 진단 확정"
                           if nf <= 1 else "정상 (선택지 있음)")
                print(f"    {stage}: 실행가능 조합 {nf}개 / 최적 성사 "
                      f"{sum(ref['best_x'])}건 -> {verdict}")
                found = True
                break
            if found:
                break
        if found:
            break
except Exception as e:
    print(f"  cloud1_pasqal.py 자동 인식 실패 ({type(e).__name__})")

if not found:
    print("\n  ! 자동으로 인스턴스를 못 찾았다.")
    print("    파일 안에서 인스턴스 만드는 함수 후보:")
    for f, n in inst_makers[:20]:
        print(f"      {f}: {n}()")
    print("\n    -> 위 목록에서 B1/B2/D/E 를 만드는 함수를 찾아 아래처럼 직접 넣어라:")
    print("       import qs_core as C, cloud1_pasqal as P")
    print("       inst = P.<그함수>('B1')")
    print("       print(C.exact_reference(inst,(1.0,0.0,0.0))['n_feasible'])")
    print("    -> 못 찾겠으면 cloud1_pasqal.py 를 클로드에 올릴 것")

# ------------------------------------------------------------------
# (나) w_d 확인
# ------------------------------------------------------------------
print("\n[나] 지연 가중치(w_d) 를 켜고 돌리는가?")
print("    weights=(금액, 상계불균형, 지연) 에서 세 번째가 지연(w_d).")
print("    세 번째가 0.0 이면 대기물량 가중치가 아무 효과 없음.\n")

pat = re.compile(r"weights\s*=\s*\(([^)]*)\)")
hits = 0
for f in sorted(glob.glob("*.py")):
    if f.startswith("1_") or f.startswith("2_"):
        continue
    try:
        lines = open(f, encoding="utf-8").read().splitlines()
    except Exception:
        continue
    for i, line in enumerate(lines, 1):
        m = pat.search(line)
        if not m:
            continue
        parts = [p.strip() for p in m.group(1).split(",")]
        mark = "  <-- ★ w_d=0, 장애 인스턴스에 부적합" if (
            len(parts) >= 3 and parts[2] in ("0", "0.0")) else ""
        print(f"    {f}:{i}  weights=({m.group(1)}){mark}")
        hits += 1
if hits == 0:
    print("    weights= 를 명시한 곳이 없음 -> 전부 기본값 (1.0, 0.0, 0.0) 사용 중")
    print("    ★ 즉 w_d = 0. 장애 인스턴스를 돌리려면 반드시 바꿔야 한다.")

print("\n" + "=" * 62)
print(" 결과를 통째로 복사해서 클로드에 붙여넣을 것")
print("=" * 62)