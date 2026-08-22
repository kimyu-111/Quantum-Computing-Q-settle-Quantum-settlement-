# -*- coding: utf-8 -*-
"""
balance_and_compare.py — 0816 후속작업 ④+⑤

④ 스트레스본별 은행별 잔고표(보조 산출물) — 은행별 일중 유동성 요구량(벤치마크)과
   충격 후 지급여력, 그리고 원본 대비 실제 송금 성공률을 기록한다.
⑤ validate.py 방식 비교 리포트 — 원본(0815 v2) vs 스트레스본 3종의 기존 지표에
   미결제 건수·금액 비율을 추가해서 비교한다.
"""
import os
import sys

import pandas as pd

CODE_DIR_0815 = r"C:\Users\hskim\0815_가상데이터\코드"
sys.path.insert(0, CODE_DIR_0815)
import validate as VAL  # noqa: E402

BASE_PATH = r"C:\Users\hskim\0815_가상데이터\데이터\virtual_ledger_v2_seed20260726.csv"
STRESS_DIR = r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터"
SHOCK_LEVELS = [30, 50, 70]
CORE_SET = {f"Bank_{i:03d}" for i in range(15)}


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"])
    return df.sort_values("Time").reset_index(drop=True)


def peak_net_debit_by_bank(df: pd.DataFrame) -> dict:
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


def main():
    orig = load(BASE_PATH)
    need0 = peak_net_debit_by_bank(orig)
    orig_ind = VAL.basic_indicators(orig)
    orig_sent_by_bank = orig.groupby("Sender")["Amount_KRW"].sum()

    compare_rows = []
    for shock in SHOCK_LEVELS:
        spath = os.path.join(STRESS_DIR, f"virtual_ledger_v2_seed20260726_stress{shock}.csv")
        sdf = load(spath)
        settled_sent_by_bank = sdf.groupby("Sender")["Amount_KRW"].sum()

        # ④ 잔고표
        rows = []
        for b in need0:
            cap = need0[b] * (1 - shock / 100)
            orig_sent = orig_sent_by_bank.get(b, 0.0)
            settled_sent = settled_sent_by_bank.get(b, 0.0)
            rows.append({
                "bank": b,
                "tier": "core" if b in CORE_SET else "periphery",
                "일중유동성요구량_benchmark_원": need0[b],
                "지급여력_충격후_원": cap,
                "원본_송금액_원": orig_sent,
                "스트레스본_송금액_원": settled_sent,
                "송금_성공률": (settled_sent / orig_sent) if orig_sent > 0 else None,
            })
        bal_df = pd.DataFrame(rows).sort_values("일중유동성요구량_benchmark_원", ascending=False)
        bal_path = os.path.join(STRESS_DIR, f"balance_stress{shock}.csv")
        bal_df.to_csv(bal_path, index=False, encoding="utf-8-sig")
        print(f"[저장:잔고표] {bal_path}")

        # ⑤ 비교 리포트
        s_ind = VAL.basic_indicators(sdf)
        unsettled_cnt_ratio = 1 - len(sdf) / len(orig)
        unsettled_amt_ratio = 1 - sdf["Amount_KRW"].sum() / orig["Amount_KRW"].sum()
        row = {"충격수준": f"{shock}%"}
        for k in orig_ind:
            row[f"원본_{k}"] = orig_ind[k]
            row[f"스트레스_{k}"] = s_ind[k]
        row["미결제_건수_비율"] = unsettled_cnt_ratio
        row["미결제_금액_비율"] = unsettled_amt_ratio
        compare_rows.append(row)

    comp_df = pd.DataFrame(compare_rows)
    comp_path = os.path.join(STRESS_DIR, "validate_stress_comparison.csv")
    comp_df.to_csv(comp_path, index=False, encoding="utf-8-sig")
    print(f"[저장:비교리포트] {comp_path}")


if __name__ == "__main__":
    main()
