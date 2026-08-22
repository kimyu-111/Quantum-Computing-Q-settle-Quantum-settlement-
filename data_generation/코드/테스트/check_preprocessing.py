# -*- coding: utf-8 -*-
"""check_preprocessing.py — 0816 스트레스 산출물이 '전처리'(데이터 품질 점검)까지
끝난 상태인지 확인. 지금까지는 결과(어떤 거래가 빠졌는지)만 검증했지, 파일 자체의
기본 품질(중복/정렬/결측/스키마)은 확인한 적이 없다.
"""
import pandas as pd

FILES = {
    "원본": r"C:\Users\hskim\0815_가상데이터\데이터\virtual_ledger_v2_seed20260726.csv",
    "stress30": r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress30.csv",
    "stress50": r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress50.csv",
    "stress70": r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터\virtual_ledger_v2_seed20260726_stress70.csv",
}

EXPECTED_COLS = ["Tx_ID", "Time", "Sender", "Receiver", "Amount_KRW", "Is_Core_Sender", "Is_Core_Receiver"]

for name, path in FILES.items():
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"\n=== {name} ({len(df)}건) ===")
    print(f"  컬럼 순서 원본과 일치: {list(df.columns) == EXPECTED_COLS}")
    print(f"  Tx_ID 중복: {df['Tx_ID'].duplicated().sum()}건")
    print(f"  결측치: {df.isnull().sum().sum()}개")
    t = pd.to_datetime(df["Time"])
    print(f"  시간순 정렬됨: {t.is_monotonic_increasing}")
    print(f"  Amount_KRW 음수/0 존재: {(df['Amount_KRW'] <= 0).sum()}건")
    bad_core = df[(df["Is_Core_Sender"] != df["Sender"].str.extract(r"Bank_(\d+)")[0].astype(int).lt(15).map({True:"Y",False:"N"}))]
    print(f"  Is_Core_Sender 불일치(상위15 은행 기준): {len(bad_core)}건")
