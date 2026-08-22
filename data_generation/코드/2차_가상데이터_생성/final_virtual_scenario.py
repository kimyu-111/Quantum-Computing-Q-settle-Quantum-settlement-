# -*- coding: utf-8 -*-
"""
final_virtual_scenario.py — 하루치 최종 가상 데이터 (장애+충격 결합, 완전 가상 시나리오)

이전 Main_Data_Outage*.csv는 "ECB T2 2025.2.27 사례"라고 주석에 적혀 있었지만,
그 근거 문서("기획서")가 실제로 프로젝트 어디에도 없다는 게 확인됐다. 그래서 이번에는
실제 사건을 흉내내지 않고, 처음부터 [설계값]임을 밝힌 완전한 가상 시나리오로 다시 만든다.

설계 원칙:
  1. 장애 시각은 실측 근거가 있는 지점에 둔다 — Q-Settle 보고서 그림3에서 실제로 측정된
     하루 중 가장 붐비는 시간대(14시, config.PEAK_HOUR)를 중심으로 배치한다.
  2. 장애의 시작시각·지속시간은 충격 수준(30/50/70%)마다 독립적으로 무작위로 뽑는다
     (재현 가능하도록 시드 고정, 각 수준의 정확한 값은 실행 후 기록).
  3. 은행 구성·거래망·금액분포 등 장애 이외의 모든 것은 세 수준에서 동일한 시드(원본과
     같은 20260726)를 써서, 장애+충격의 순수한 효과만 비교할 수 있게 한다.
  4. 장애로 시각이 밀린 원장 위에 ECB183 방법론(담보가치 충격 → 지급여력 축소 →
     그리디 결제)을 그대로 적용한다.

실행:
  "C:\\Users\\hskim\\anaconda3\\python.exe" final_virtual_scenario.py
"""
from __future__ import annotations

import os
import sys
import datetime as dt

import numpy as np
import pandas as pd

CODE_DIR = r"C:\Users\hskim\0815_가상데이터\코드"
sys.path.insert(0, CODE_DIR)
import config as C          # noqa: E402
import generate_ledger as GL  # noqa: E402

OUT_DIR = r"C:\Users\hskim\0815_가상데이터\데이터"
BASE_SEED = 20260726          # Main_Data.csv와 동일한 시드 -> 장애+충격 외 조건을 통제
RANDOM_SCENARIO_SEED = 42     # 장애 시각을 뽑는 난수만 별도로 관리(재현성)
BASE_DATE = dt.date(2026, 7, 1)

SHOCK_LEVELS = [30, 50, 70]   # [측정: ECB183 3.1절]

# 장애 시각을 뽑을 범위 [설계값 — 실측 근거 없음, 이번에 새로 정한 가상 시나리오]
#   중심: config.PEAK_HOUR(14.0) = Q-Settle 그림3에서 실측된 하루 중 최대 붐비는 시각
START_RANGE = (13.5, 14.5)     # 13:30 ~ 14:30 사이에서 시작시각을 뽑는다
DURATION_RANGE = (0.5, 2.5)    # 30분 ~ 2시간 30분 사이에서 지속시간을 뽑는다


def compute_peak_net_debit(df: pd.DataFrame) -> dict:
    """[측정 방법: Q-Settle 1.3절 / Davey&Gray 2014, validate.py와 동일 정의]"""
    banks = pd.unique(pd.concat([df["Sender"], df["Receiver"]]))
    need = {}
    for b in banks:
        sent = df.loc[df["Sender"] == b, ["Time", "Amount_KRW"]].assign(delta=lambda x: -x["Amount_KRW"])
        recv = df.loc[df["Receiver"] == b, ["Time", "Amount_KRW"]].assign(delta=lambda x: x["Amount_KRW"])
        both = pd.concat([sent[["Time", "delta"]], recv[["Time", "delta"]]]).sort_values("Time")
        cum = both["delta"].cumsum()
        need[b] = max(0.0, -cum.min())
    return need


def simulate_settlement(df: pd.DataFrame, capacity: dict) -> pd.DataFrame:
    """시간순(파일에 저장된 순서 = 생성 시점 정렬 순서) 그리디 결제 시뮬레이션."""
    position = {b: 0.0 for b in capacity}
    settled_idx = []
    for i, row in df.iterrows():
        s, r, amt = row["Sender"], row["Receiver"], row["Amount_KRW"]
        cap_s = capacity.get(s, 0.0)
        if position[s] - amt >= -cap_s:
            position[s] -= amt
            position[r] = position.get(r, 0.0) + amt
            settled_idx.append(i)
    return df.loc[settled_idx].reset_index(drop=True)


def main():
    rng_scenario = np.random.default_rng(RANDOM_SCENARIO_SEED)

    print("=" * 78)
    print("하루치 최종 가상 데이터 생성 — 장애(피크시간대, 무작위) + 충격(30/50/70%)")
    print("=" * 78)

    combined_rows = []
    summary_rows = []

    for shock in SHOCK_LEVELS:
        # 1) 이 충격 수준 전용 장애 시각을 무작위로 뽑는다
        start_hour = float(rng_scenario.uniform(*START_RANGE))
        duration_hours = float(rng_scenario.uniform(*DURATION_RANGE))
        preset_key = f"virtual_peak_L{shock}"
        C.OUTAGE_PRESETS[preset_key] = {
            "start_hour": start_hour,
            "duration_hours": duration_hours,
            "release_burst": True,
        }

        print(f"\n[충격 {shock}%] 장애 시각(가상, 무작위): "
              f"{int(start_hour):02d}:{int((start_hour % 1) * 60):02d} 시작, "
              f"{duration_hours:.2f}시간 지속")

        # 2) 같은 기반 시드로 원장을 생성하되, 이 장애만 적용
        df = GL.generate_one(BASE_SEED, preset_key, BASE_DATE)
        df["Time"] = pd.to_datetime(df["Time"])
        df = df.sort_values("Time").reset_index(drop=True)

        outage_only_path = os.path.join(OUT_DIR, f"_tmp_outage_L{shock}.csv")  # 중간 산출물(검증용)

        # 3) 이 장애 원장 자체에서 은행별 벤치마크 지급여력을 측정
        need = compute_peak_net_debit(df)
        bench_settled = simulate_settlement(df, need)
        bench_ratio = 1 - len(bench_settled) / len(df)

        # 4) 충격 적용: capacity(shock) = need * (1 - shock%)
        capacity = {b: v * (1 - shock / 100) for b, v in need.items()}
        settled = simulate_settlement(df, capacity)

        unsettled_cnt_ratio = 1 - len(settled) / len(df)
        unsettled_amt_ratio = 1 - settled["Amount_KRW"].sum() / df["Amount_KRW"].sum()

        print(f"  벤치마크(충격 0%) 미결제 비율: {bench_ratio*100:.4f}% (0%에 가까워야 정상)")
        print(f"  충격 {shock}% 적용 후: {len(settled)}/{len(df)}건 결제 "
              f"(건수 미결제 {unsettled_cnt_ratio*100:.2f}%, 금액 미결제 {unsettled_amt_ratio*100:.2f}%)")

        settled = settled.copy()
        settled.insert(0, "Stress_Level", shock)
        combined_rows.append(settled)

        summary_rows.append({
            "충격수준": f"{shock}%",
            "장애_시작시각": f"{start_hour:.3f}",
            "장애_지속시간": f"{duration_hours:.3f}",
            "원본_건수": len(df),
            "결제_건수": len(settled),
            "미결제_건수_비율": unsettled_cnt_ratio,
            "미결제_금액_비율": unsettled_amt_ratio,
            "벤치마크_미결제_비율": bench_ratio,
        })

        # 검증용으로 장애만 적용된(충격 전) 원장도 남겨둔다
        df.to_csv(os.path.join(OUT_DIR, f"Main_Data_Outage_L{shock}.csv"), index=False, encoding="utf-8-sig")

    combined = pd.concat(combined_rows, ignore_index=True)
    combined_path = os.path.join(OUT_DIR, "Main_Data_Outage_Stress_Combined.csv")
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    # 개별 파일도 다시 저장(장애 시각이 바뀌었으므로 기존 파일을 교체)
    for shock, part in zip(SHOCK_LEVELS, combined_rows):
        part.drop(columns=["Stress_Level"]).to_csv(
            os.path.join(OUT_DIR, f"Main_Data_Outage_Stress{shock}.csv"), index=False, encoding="utf-8-sig"
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, "Main_Data_Outage_Stress_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("[저장]")
    print(f"  통합본: {combined_path}  (전체 {len(combined)}건)")
    print(f"  개별본: Main_Data_Outage_Stress{{30,50,70}}.csv (재생성)")
    print(f"  장애전용(충격 미적용) 검증본: Main_Data_Outage_L{{30,50,70}}.csv")
    print(f"  요약: {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
