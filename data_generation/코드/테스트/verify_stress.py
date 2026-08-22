# -*- coding: utf-8 -*-
"""verify_stress.py — full_ledger_stress.py 산출물이 실제로 '스트레스가 걸린' 결과인지 검증.

확인 항목:
  1) 부분집합성: 스트레스본의 모든 행(Tx_ID~Amount_KRW 등)이 원본과 완전히 동일한 값으로
     존재하는가(새로 만든 게 아니라 원본에서 '뺀' 것인가).
  2) 중첩성: 70% 결제분 ⊆ 50% 결제분 ⊆ 30% 결제분 (충격이 셀수록 더 많이 빠져야 함).
  3) 빠진 거래의 금액 분포: 제외된 거래가 정말 고액 위주인가(원본 대비 평균·중앙값 비교).
"""
import pandas as pd

BASE = r"C:\Users\hskim\0815_가상데이터\데이터\virtual_ledger_v2_seed20260726.csv"
STRESS = {
    30: r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress30.csv",
    50: r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress50.csv",
    70: r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress70.csv",
}

orig = pd.read_csv(BASE, encoding="utf-8-sig")
print(f"[원본] {len(orig)}건")

dfs = {k: pd.read_csv(p, encoding="utf-8-sig") for k, p in STRESS.items()}

print("\n=== 1) 부분집합성: 값이 원본과 100% 일치하는 행만 있는가 ===")
merged_check = orig.set_index("Tx_ID")
for k, df in dfs.items():
    check = df.set_index("Tx_ID")
    common = check.join(merged_check, lsuffix="_s", rsuffix="_o", how="left")
    same_amount = (common["Amount_KRW_s"] == common["Amount_KRW_o"]).all()
    same_sender = (common["Sender_s"] == common["Sender_o"]).all()
    same_time = (common["Time_s"] == common["Time_o"]).all()
    all_ids_exist = check.index.isin(merged_check.index).all()
    print(f"  stress{k}: 모든 Tx_ID가 원본에 존재={all_ids_exist}, "
          f"금액 일치={same_amount}, 송신자 일치={same_sender}, 시각 일치={same_time}")

print("\n=== 2) 중첩성: 70% 결제분 ⊆ 50% 결제분 ⊆ 30% 결제분 ⊆ 원본 ===")
ids30 = set(dfs[30]["Tx_ID"])
ids50 = set(dfs[50]["Tx_ID"])
ids70 = set(dfs[70]["Tx_ID"])
ids_orig = set(orig["Tx_ID"])
print(f"  70⊆50: {ids70.issubset(ids50)}  (70%결제분 {len(ids70)}건 중 50%결제분에 없는 것: {len(ids70 - ids50)}건)")
print(f"  50⊆30: {ids50.issubset(ids30)}  (50%결제분 {len(ids50)}건 중 30%결제분에 없는 것: {len(ids50 - ids30)}건)")
print(f"  30⊆원본: {ids30.issubset(ids_orig)}")

print("\n=== 3) 빠진 거래(미결제)가 고액 위주인가 ===")
print(f"  원본 전체 평균 {orig['Amount_KRW'].mean()/1e8:.1f}억 / 중앙값 {orig['Amount_KRW'].median()/1e8:.1f}억")
for k in (30, 50, 70):
    dropped = orig[~orig["Tx_ID"].isin(set(dfs[k]["Tx_ID"]))]
    kept = orig[orig["Tx_ID"].isin(set(dfs[k]["Tx_ID"]))]
    print(f"  stress{k}: 제외 {len(dropped)}건 평균 {dropped['Amount_KRW'].mean()/1e8:.1f}억/중앙값 {dropped['Amount_KRW'].median()/1e8:.1f}억"
          f"  |  유지 {len(kept)}건 평균 {kept['Amount_KRW'].mean()/1e8:.1f}억/중앙값 {kept['Amount_KRW'].median()/1e8:.1f}억")

print("\n=== 4) 실제로 빠진 거래 예시 5건 (stress70 기준) ===")
dropped70 = orig[~orig["Tx_ID"].isin(ids70)].sort_values("Amount_KRW", ascending=False)
print(dropped70.head(5).to_string(index=False))
