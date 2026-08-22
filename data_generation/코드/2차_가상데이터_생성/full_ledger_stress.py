# -*- coding: utf-8 -*-
"""
full_ledger_stress.py — ECB183 방법론 2단계: 전체 원장에 유동성 스트레스 적용

1단계(ecb183_stress_validation.py)는 작은 절단 인스턴스(3~4건)에서 방법론을
검증했다. 이 스크립트는 같은 방식(담보가치 30/50/70% 하락 -> 지급여력 축소)을
전체 원장(32,256건)에 적용해, 원본과 헤더가 동일한 가상 원장을 만든다.

핵심 단순화(명시):
  - 원본 헤더(Tx_ID,Time,Sender,Receiver,Amount_KRW,Is_Core_Sender,Is_Core_Receiver)를
    그대로 유지해야 하므로, '미결제' 상태를 표시하는 컬럼을 추가하지 않는다.
    대신 자금 부족으로 처리 못 한 결제는 원장에서 아예 제외한다(현실의 RTGS에서
    미결제 거래가 그날 결제원장에 남지 않는 것과 같은 방식).
  - 큐잉/재시도 없이, 그 순간 처리 못 하면 바로 실패 처리한다(1단계와 동일한
    단순화 - 실제 TARGET2 시뮬레이터의 큐잉 로직은 이식하지 않음).

은행별 지급여력(벤치마크) 정의:
  '일중 유동성 요구량'(하루 중 보낸 누계가 받은 누계를 가장 크게 앞지른 금액,
  BoE Davey&Gray 2014 정의, validate.py의 peak_net_debit_ratio와 동일한 계산) --
  이 값을 정확히 보유하면 정의상 100% 결제 가능하다. 이를 벤치마크(충격 0%)로
  놓고, ECB183 심각도만큼 줄인다.
    capacity(shock) = 일중_유동성_요구량 x (1 - shock%)

실행:
  "C:\\Users\\hskim\\anaconda3\\python.exe" full_ledger_stress.py
"""
from __future__ import annotations

import os
import pandas as pd

LEDGER_PATH = r"C:\Users\hskim\0815_가상데이터\데이터\virtual_ledger_v2_seed20260726.csv"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "데이터")

# [측정: ECB183 3.1절 "30%, 50% and 70% drops in the value of collateral"]
COLLATERAL_SHOCK_LEVELS = [0.30, 0.50, 0.70]
# [측정: ECB183 4.1.1절 "6.3% ... 8.2% ... 10.6%"]
PAPER_BENCHMARK_UNSETTLED = {0.30: 0.063, 0.50: 0.082, 0.70: 0.106}


def load_ledger(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"])
    return df.sort_values("Time").reset_index(drop=True)


def compute_peak_net_debit(df: pd.DataFrame) -> dict:
    """[측정 방법: Q-Settle 1.3절 / Davey&Gray 2014, validate.py의
    peak_net_debit_ratio와 동일 정의] 은행별 '보낸 누계 - 받은 누계'의
    최댓값(=일중 유동성 요구량)을 계산한다."""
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
    """시간순 그리디 결제 시뮬레이션.
    조건: position[sender] - amt >= -capacity[sender] 이면 처리, 아니면 그
    결제는 실패(제외). 받는 쪽은 항상 반영(수취는 제약 없음)."""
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
    df = load_ledger(LEDGER_PATH)
    total_amount = df["Amount_KRW"].sum()
    total_count = len(df)
    print(f"[원본] {total_count}건, {total_amount/1e12:.2f}조원")

    need = compute_peak_net_debit(df)

    bench_settled = simulate_settlement(df, need)
    bench_ratio = 1 - len(bench_settled) / total_count
    print(f"[검증] 충격 0%(벤치마크) 미결제 비율 = {bench_ratio*100:.4f}% (0%에 가까워야 정상)")

    summary_rows = []
    for shock in COLLATERAL_SHOCK_LEVELS:
        capacity = {b: v * (1 - shock) for b, v in need.items()}
        settled = simulate_settlement(df, capacity)
        settled_amt = settled["Amount_KRW"].sum()
        unsettled_count_ratio = 1 - len(settled) / total_count
        unsettled_amt_ratio = 1 - settled_amt / total_amount

        out_path = os.path.join(OUT_DIR, f"virtual_ledger_v2_seed20260726_stress{int(shock*100)}.csv")
        settled.to_csv(out_path, index=False, encoding="utf-8-sig")

        print(f"[{int(shock*100)}% 절삭] 결제 {len(settled)}/{total_count}건 "
              f"(건수 미결제 {unsettled_count_ratio*100:.2f}%), "
              f"금액 미결제 {unsettled_amt_ratio*100:.2f}% "
              f"(논문 벤치마크 {PAPER_BENCHMARK_UNSETTLED[shock]*100:.1f}%) -> 저장: {out_path}")

        summary_rows.append({
            "충격수준": f"{int(shock*100)}%",
            "결제_건수": len(settled),
            "결제_금액_조원": settled_amt / 1e12,
            "미결제_건수_비율": unsettled_count_ratio,
            "미결제_금액_비율": unsettled_amt_ratio,
            "논문_벤치마크_금액비율": PAPER_BENCHMARK_UNSETTLED[shock],
        })

    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, "full_ledger_stress_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n[저장] {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
