"""
qs_check_files — 파일이 제대로 저장됐는지 확인
================================================================
"모듈에 무슨 함수가 없다"는 오류가 날 때 이걸 먼저 돌린다.

  python qs_check_files.py

흔한 원인 두 가지를 잡아준다.
  1. 파일 이름이 틀림 (예: "qs classical.py" <- 띄어쓰기,
                        "Qs run all.py"  <- 대문자+띄어쓰기)
     -> 파이썬은 밑줄(_)로 된 소문자 이름만 불러올 수 있다.
  2. 파일이 덜 받아졌거나 옛날 판임 (필요한 함수가 없음)

이 파일은 다른 파일을 고치지 않는다. 무엇이 잘못됐는지만 알려준다.
================================================================
"""
import os
import sys

# 파일마다 "반드시 있어야 하는 것"
NEED = {
    "qs_core.py": ["build_qubo", "exact_reference", "repair", "flip_qubo",
                   "sym_to_upper", "relax_qubo", "bits_of"],
    "qs_data.py": ["load_csv", "validate", "slice_instance", "sinkrank",
                   "growing_instances"],
    "qs_ionq.py": ["solve_qaoa", "qubo_diag", "VARIANTS", "rank_key",
                   "build_angle_bank", "score_counts"],
    "qs_pasqal.py": ["ideal_qaa", "hardware_diag", "ANNEAL_STEPS"],
    "qs_classical.py": ["sa_qubo", "sa_direct", "greedy",
                        "shock_degradation", "scaling_curve"],
    "qs_pareto.py": ["true_front", "hv2d", "ecm_milp", "nondominated"],
    "qs_figures.py": ["f1_ladder", "f9_boundary", "mitigation_table"],
    "qs_selftest.py": [],
    "qs_run_all.py": [],
}
CSV_HINT = "합성데이터_은행거래_202606.csv"


def similar(name, files):
    """이름이 비슷한 파일 찾기 (띄어쓰기·대소문자·괄호 무시)."""
    def norm(s):
        return (s.lower().replace(" ", "").replace("_", "")
                .replace("-", "").replace("(1)", "").replace("(2)", ""))
    t = norm(name)
    return [f for f in files if norm(f) == t and f != name]


def main():
    here = os.path.dirname(os.path.abspath(__file__)) or "."
    os.chdir(here)
    files = os.listdir(".")
    print("=" * 68)
    print(f"파일 점검 — {here}")
    print("=" * 68)

    problems = []

    for fname, needed in NEED.items():
        if not os.path.exists(fname):
            alt = similar(fname, files)
            if alt:
                print(f"  [★이름틀림] {fname} 없음. 대신 이런 게 있음: {alt}")
                print(f"              -> {alt[0]} 를 {fname} 로 바꿔주세요")
                problems.append(f"{alt[0]} -> {fname} 이름 변경")
            else:
                print(f"  [★없음]     {fname}")
                problems.append(f"{fname} 다시 받기")
            continue

        size = os.path.getsize(fname)
        if size < 500:
            print(f"  [★덜받음]   {fname} ({size} 바이트) — 다시 받으세요")
            problems.append(f"{fname} 다시 받기")
            continue

        src = open(fname, encoding="utf-8", errors="replace").read()
        missing = [x for x in needed
                   if (f"def {x}" not in src and f"{x} =" not in src
                       and f"{x}=" not in src)]
        if missing:
            print(f"  [★옛날판]   {fname} — 빠진 것: {', '.join(missing)}")
            problems.append(f"{fname} 최신판으로 다시 받기")
        else:
            print(f"  [OK]        {fname}  ({size:,} 바이트)")

    if not os.path.exists(CSV_HINT):
        csvs = [f for f in files if f.lower().endswith(".csv")]
        if csvs:
            print(f"  [알림]      {CSV_HINT} 없음. 폴더의 csv: {csvs}")
        else:
            print(f"  [★없음]     {CSV_HINT} (합성데이터)")
            problems.append("합성데이터 CSV 넣기")

    # 실제로 불러와 보기 (이게 최종 확인)
    print("\n" + "-" * 68)
    print("실제로 불러와 보기")
    print("-" * 68)
    sys.path.insert(0, here)
    for fname, needed in NEED.items():
        mod = fname[:-3]
        if not os.path.exists(fname) or not needed:
            continue
        try:
            m = __import__(mod)
            gone = [x for x in needed if not hasattr(m, x)]
            if gone:
                print(f"  [★실패]  {mod}: {', '.join(gone)} 없음")
                problems.append(f"{fname} 다시 받기")
            else:
                print(f"  [OK]     {mod}")
        except Exception as e:
            print(f"  [★실패]  {mod}: {type(e).__name__}: {str(e)[:60]}")
            problems.append(f"{fname} 확인 필요")

    print("\n" + "=" * 68)
    if problems:
        print("할 일:")
        for i, p in enumerate(dict.fromkeys(problems), 1):
            print(f"  {i}. {p}")
        print("\n※ 파일 이름은 반드시 소문자 + 밑줄(_) 입니다.")
        print("   맞는 예: qs_run_all.py / qs_classical.py")
        print("   틀린 예: Qs run all.py / qs classical.py / qs_classical(1).py")
        return 1
    print("전부 정상입니다. python qs_selftest.py 로 넘어가세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())