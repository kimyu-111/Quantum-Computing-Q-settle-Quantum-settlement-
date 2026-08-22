# -*- coding: utf-8 -*-
"""
cut_instances_on_stress.py — 0816 후속작업 ⑥ (A방향)

스트레스가 이미 반영된 원장(virtual_ledger_v2_..._stress{30,50,70}.csv)을
새로운 기준 원장으로 보고, 그 위에서 다시 '평시'/'자금부족' 두 국면을 나눠
QUBO 절단 인스턴스를 뽑는다.

주의(A방향 명시): 여기서 'normal(평시)'는 원본의 평시가 아니라 '이미 담보가치
OO% 충격이 반영된 원장 안에서의 평시'라는 뜻이다. 기존 cut_instances.py의 로직
(LIQUIDITY_NORMAL=0.5/LIQUIDITY_TIGHT=0.2, 5가지 통과 조건 등)은 손대지 않고
그대로 재사용한다 — 바뀌는 건 입력 원장뿐이다.
"""
import os
import sys
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

CODE_DIR_0815 = r"C:\Users\hskim\0815_가상데이터\코드"
sys.path.insert(0, CODE_DIR_0815)
import cut_instances as CI  # noqa: E402

STRESS_DIR = r"C:\Users\hskim\0815_가상데이터\0816_스트레스검증\데이터"
SHOCK_LEVELS = [30, 50, 70]


def cut_for_level(shock: int):
    path = os.path.join(STRESS_DIR, f"virtual_ledger_v2_seed20260726_stress{shock}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"])
    rng = np.random.default_rng(CI.RNG_SEED)

    instances = []
    attempts = 0
    max_attempts = CI.N_INSTANCES_TARGET * 150
    while len(instances) < CI.N_INSTANCES_TARGET and attempts < max_attempts:
        attempts += 1
        sub, banks, window_min = CI.find_reciprocal_window(df, rng)
        if sub is None:
            continue
        inst_normal = CI.build_instance(sub, banks, sub["Time"].min(), window_min,
                                         "normal", CI.LIQUIDITY_NORMAL, len(instances))
        inst_tight = CI.build_instance(sub, banks, sub["Time"].min(), window_min,
                                        "tight", CI.LIQUIDITY_TIGHT, len(instances))
        if inst_normal is None or inst_tight is None:
            continue
        if not (inst_normal.fully_feasible and not inst_tight.fully_feasible):
            continue
        if not inst_tight.netting_benefit:
            continue
        instances.append(inst_normal)
        instances.append(inst_tight)

    return instances, attempts


def main():
    for shock in SHOCK_LEVELS:
        instances, attempts = cut_for_level(shock)
        out = {
            "base_stress_level": f"{shock}%",
            "note": ("이 파일의 normal/tight 국면은 원본 원장이 아니라 이미 담보가치 "
                      f"{shock}% 충격이 반영된 원장(virtual_ledger_v2_seed20260726_"
                      f"stress{shock}.csv)을 기준으로 나눈 것이다. LIQUIDITY_NORMAL/"
                      "TIGHT 값과 통과조건은 기존 cut_instances.py와 동일하다."),
            "n_target": CI.N_INSTANCES_TARGET,
            "attempts": attempts,
            "instances": [asdict(i) for i in instances],
        }
        out_path = os.path.join(STRESS_DIR, f"cut_instances_stress{shock}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, default=str)

        rows = []
        for i in instances:
            rows.append({
                "id": i.id, "scenario": i.scenario, "banks": len(i.banks),
                "payments": i.n_payments, "qubits": i.n_qubits,
                "feasible_count": i.feasible_count, "best_score": i.best_score,
                "all_amount": i.all_amount, "fully_feasible": i.fully_feasible,
                "netting_benefit": i.netting_benefit, "min_penalty": i.min_penalty,
            })
        summary = pd.DataFrame(rows)
        summary_path = os.path.join(STRESS_DIR, f"cut_instances_stress{shock}_summary.csv")
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

        print(f"[stress{shock}%] 인스턴스 {len(instances)}개 (목표 {CI.N_INSTANCES_TARGET*2}개, "
              f"시도 {attempts}회) -> {out_path}")


if __name__ == "__main__":
    main()
