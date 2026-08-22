# -*- coding: utf-8 -*-
"""
ecb183_stress_validation.py — ECB183 방법론 1단계 적용 (절단 인스턴스 단위 검증)

배경: 기존 cut_instances.py의 '평시/자금부족' 두 국면(LIQUIDITY_NORMAL=0.5,
LIQUIDITY_TIGHT=0.2)은 근거가 없는 임의값[설계값]이었다. 반면 ecbop183.en.pdf
("Stress-Testing of liquidity risk in TARGET2", ECB, 2017.2)는 실제로 담보가치
30%/50%/70% 하락이라는 3단계 심각도로 유동성 충격을 주고, 그 결과 미결제 비율이
평균 6.3%/8.2%/10.6%가 되었다는 실측 벤치마크를 갖고 있다(3.1절, 4.1.1절).

이번 1단계는 이 논문의 심각도 3단계를 그대로 가져와, 기존에 절단해 둔 '평시'
인스턴스 5개(데이터/cut_instances.json)의 결제 목록은 그대로 두고 은행 잔고만
30/50/70% 축소한 뒤, 전수탐색으로 미결제 비율(1 - 처리가능최대금액/전체금액)을
계산해 논문 벤치마크와 나란히 놓고 대조한다.

단순화(명시): 논문은 '지준(고정)+신용한도(충격 대상)'로 지급여력을 나누지만,
이번 1단계에서는 그 분리를 하지 않고 기존 코드의 잔고 값 전체에 충격을 직접
적용한다(지준/신용한도 분리 비율은 실측 근거가 없어 2단계에서 별도 검토 예정).

실행:
  "C:\\Users\\hskim\\anaconda3\\python.exe" ecb183_stress_validation.py
"""
from __future__ import annotations

import os
import sys
import json

import numpy as np
import pandas as pd

# 기존 0815 작업의 cut_instances.py 로직(assign_balances/brute_force)을 그대로 재사용한다.
CODE_DIR_0815 = r"C:\Users\hskim\0815_가상데이터\코드"
sys.path.insert(0, CODE_DIR_0815)
import cut_instances as CI  # noqa: E402

DATA_PATH = r"C:\Users\hskim\0815_가상데이터\데이터\cut_instances.json"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DATA_DIR = os.path.join(os.path.dirname(OUT_DIR), "데이터")

# ---------------------------------------------------------------------------
# 파라미터
# ---------------------------------------------------------------------------
# 벤치마크(충격 없음) 배율 — 기존 cut_instances.py의 LIQUIDITY_NORMAL을 그대로 계승.
BENCHMARK_MULTIPLIER = CI.LIQUIDITY_NORMAL  # 0.5

# [측정: ECB183 3.1절 "Three levels of severity for the scenarios are considered:
#  30%, 50% and 70% drops in the value of collateral."]
COLLATERAL_SHOCK_LEVELS = [0.30, 0.50, 0.70]

# [측정: ECB183 4.1.1절 "results in 6.3% unsettled payments ... This increases to
#  8.2% ... and 10.6% ... for the 50% and 70% shock scenarios, respectively."]
PAPER_BENCHMARK_UNSETTLED = {0.30: 0.063, 0.50: 0.082, 0.70: 0.106}


def load_normal_instances(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [d for d in data if d["scenario"] == "normal"]


def instance_payments_df(inst: dict) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.DataFrame(inst["payments"]).rename(
        columns={"sender": "Sender", "receiver": "Receiver", "q_amount": "QAmt0"}
    )
    q_amounts = df["QAmt0"].to_numpy()
    return df, q_amounts


def unsettled_ratio_at(inst: dict, multiplier: float) -> dict:
    sub, q_amounts = instance_payments_df(inst)
    balances = CI.assign_balances(set(inst["banks"]), sub, q_amounts, multiplier)
    result = CI.brute_force(sub, q_amounts, balances)
    all_amount = result["all_amount"]
    unsettled = 1.0 - (result["best_score"] / all_amount) if all_amount else 0.0
    return {"unsettled_ratio": unsettled, "best_score": result["best_score"],
            "all_amount": all_amount, "balances": balances}


def main():
    instances = load_normal_instances(DATA_PATH)
    print(f"[불러옴] '평시' 인스턴스 {len(instances)}개 ({DATA_PATH})")
    print(f"[기준] 벤치마크 배율(충격 0%) = {BENCHMARK_MULTIPLIER} (기존 LIQUIDITY_NORMAL 계승)")

    rows = []
    for inst in instances:
        row = {"id": inst["id"], "n_payments": inst["n_payments"]}
        bench = unsettled_ratio_at(inst, BENCHMARK_MULTIPLIER)
        row["benchmark_미결제비율"] = bench["unsettled_ratio"]
        for shock in COLLATERAL_SHOCK_LEVELS:
            shocked_mult = BENCHMARK_MULTIPLIER * (1 - shock)
            r = unsettled_ratio_at(inst, shocked_mult)
            row[f"절삭{int(shock*100)}%_배율"] = round(shocked_mult, 4)
            row[f"절삭{int(shock*100)}%_미결제비율"] = r["unsettled_ratio"]
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("인스턴스별 결과")
    print("=" * 100)
    print(df.to_string(index=False))

    summary_rows = []
    summary_rows.append({
        "구분": "benchmark(충격 0%)",
        "우리_평균_미결제비율": df["benchmark_미결제비율"].mean(),
        "논문_벤치마크": None,
    })
    for shock in COLLATERAL_SHOCK_LEVELS:
        col = f"절삭{int(shock*100)}%_미결제비율"
        summary_rows.append({
            "구분": f"담보가치 {int(shock*100)}% 하락",
            "우리_평균_미결제비율": df[col].mean(),
            "논문_벤치마크": PAPER_BENCHMARK_UNSETTLED[shock],
        })
    summary = pd.DataFrame(summary_rows)
    summary["차이(우리-논문)"] = summary["우리_평균_미결제비율"] - summary["논문_벤치마크"]

    print("\n" + "=" * 100)
    print("논문 벤치마크와의 대조 (규모가 다르므로 절대치 일치가 목표가 아니라,")
    print("심각도가 세질수록 미결제 비율이 커지는 방향성 확인이 목표)")
    print("=" * 100)
    print(summary.to_string(index=False))

    detail_path = os.path.join(OUT_DATA_DIR, "ecb183_stress_instance_detail.csv")
    summary_path = os.path.join(OUT_DATA_DIR, "ecb183_stress_summary.csv")
    df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n[저장] {detail_path}")
    print(f"[저장] {summary_path}")


if __name__ == "__main__":
    main()
