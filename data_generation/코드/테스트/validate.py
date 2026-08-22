# -*- coding: utf-8 -*-
"""
validate.py — Q-Settle 보고서 3.1절 방법론을 재사용한 검증 스크립트

원본(virtual_ledger_2026-07-01_seed20260726.csv, 130노드 규모)과 신규 생성본
(52노드 규모)은 노드 스코프가 달라 절대 건수는 직접 비교 대상이 아니다.
따라서 스코프에 무관한 "비율/구조" 지표를 우선 비교하고, 절대치는 참고용으로만 싣는다.

핵심 목표 지표: 유동성 소요 비율(강화플랜 우선순위1 보정 대상)
  정의(BoE, Davey&Gray 2014 방식과 동일, Q-Settle 1.3절 인용):
    은행별로 "하루 중 보낸 누계가 받은 누계를 가장 크게 앞지른 금액"(peak net debit)을 구하고,
    이를 전 은행에 대해 합산한 뒤 하루 총 결제금액으로 나눈 비율.

실행:
  uv run --with numpy --with pandas validate.py <생성파일.csv>
"""
from __future__ import annotations
import sys
import os
import pandas as pd
import numpy as np

import config as C

REF_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "source_refs", "virtual_ledger_2026-07-01_seed20260726.csv",
)


def peak_net_debit_ratio(df: pd.DataFrame) -> float:
    """[측정 방법: Q-Settle 1.3절 / Davey&Gray 2014] 유동성 소요 비율."""
    d = df.copy()
    d["Time"] = pd.to_datetime(d["Time"])
    d = d.sort_values("Time")

    banks = pd.unique(pd.concat([d["Sender"], d["Receiver"]]))
    total_needed = 0.0
    for b in banks:
        sent = d.loc[d["Sender"] == b, ["Time", "Amount_KRW"]].assign(delta=lambda x: -x["Amount_KRW"])
        recv = d.loc[d["Receiver"] == b, ["Time", "Amount_KRW"]].assign(delta=lambda x: x["Amount_KRW"])
        both = pd.concat([sent[["Time", "delta"]], recv[["Time", "delta"]]]).sort_values("Time")
        if both.empty:
            continue
        cum = both["delta"].cumsum()
        # 순유출(보낸 누계 - 받은 누계)의 최대치 = -cum의 최댓값(양수만 카운트)
        peak_outflow = max(0.0, -cum.min())
        total_needed += peak_outflow
    total_amount = d["Amount_KRW"].sum()
    return total_needed / total_amount if total_amount > 0 else float("nan")


def basic_indicators(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["Time"] = pd.to_datetime(d["Time"])
    n = len(d)
    total_amt = d["Amount_KRW"].sum()

    directed_pairs = set(zip(d["Sender"], d["Receiver"]))
    unordered_pairs = {frozenset((a, b)) for a, b in directed_pairs}
    bidir_unordered = sum(
        1 for p in unordered_pairs
        if len(p) == 2 and tuple(p) in directed_pairs and tuple(reversed(tuple(p))) in directed_pairs
    )
    pairs = directed_pairs  # 실제_거래쌍_수(방향 포함)는 기존 정의 유지
    bidir_ratio = bidir_unordered / len(unordered_pairs) if unordered_pairs else float("nan")

    by_bank_count = pd.concat([d["Sender"], d["Receiver"]]).value_counts()
    top15 = by_bank_count.head(15).sum()
    top15_share_count = top15 / (2 * n) if n else float("nan")

    sent_amt = d.groupby("Sender")["Amount_KRW"].sum()
    recv_amt = d.groupby("Receiver")["Amount_KRW"].sum()
    bank_amt = sent_amt.add(recv_amt, fill_value=0).sort_values(ascending=False)
    top15_share_amount = bank_amt.head(15).sum() / (2 * total_amt) if total_amt else float("nan")

    minute_bin = d.set_index("Time").resample("2min").size()

    return {
        "결제_건수": n,
        "하루_총액_조원": total_amt / 1e12,
        "금액_중앙값_억원": d["Amount_KRW"].median() / 1e8,
        "상위1퍼센트_금액_억원": d["Amount_KRW"].quantile(0.99) / 1e8,
        "최대_금액_억원": d["Amount_KRW"].max() / 1e8,
        "실제_거래쌍_수": len(pairs),
        "양방향_거래쌍_비율": bidir_ratio,
        "상위15_은행_비중_건수": top15_share_count,
        "상위15_은행_비중_금액": top15_share_amount,
        "가장_바쁜_은행_건수": int(by_bank_count.max()) if len(by_bank_count) else None,
        "가장_한산한_은행_건수": int(by_bank_count.min()) if len(by_bank_count) else None,
        "2분당_평균_결제건수": minute_bin.mean(),
        "유동성_소요_비율": peak_net_debit_ratio(d),
    }


def main():
    if len(sys.argv) < 2:
        print("사용법: uv run --with numpy --with pandas validate.py <생성파일.csv>")
        sys.exit(1)

    target_path = sys.argv[1]
    target = pd.read_csv(target_path)
    ref = pd.read_csv(REF_PATH)

    t_ind = basic_indicators(target)
    r_ind = basic_indicators(ref)

    print(f"\n{'지표':22s} {'원본':>18s} {'신규(보강판)':>18s} {'비고':>10s}")
    print("-" * 80)
    for k in t_ind:
        rv, tv = r_ind[k], t_ind[k]
        note = ""
        if isinstance(rv, (int, float)) and isinstance(tv, (int, float)) and rv not in (0, None):
            diff = (tv - rv) / rv * 100
            note = f"{diff:+.1f}%"
        print(f"{k:22s} {str(rv):>18s} {str(tv):>18s} {note:>10s}")

    print("\n※ 노드 수·스키마는 원본과 동일합니다(템플릿 유지). 상관보정·꼬리분포 "
          "재적합으로 인한 차이만 정상적으로 남아 있어야 합니다.")


if __name__ == "__main__":
    main()
