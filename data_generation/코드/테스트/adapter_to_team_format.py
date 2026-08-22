# -*- coding: utf-8 -*-
"""
adapter_to_team_format.py — cut_instances.json을 팀 실제 코드(qsettle_core.Instance)
포맷으로 변환하고, 팀 코드를 직접 호출해 교차검증한다.

Phase 0 임시 기본값 (팀 확인 전, 팀과 상의 후 바뀔 수 있음):
  - delay_weight = 1.0 (전부 중립값 — 장애/백로그 가중은 아직 미반영)
  - core(코어은행) = config.CORE_BANKS(상위 15개)와의 교집합
  - 큐빗 상한 = 재단하지 않고, 팀 코드의 실제 슬랙 인코딩으로 다시 계산한 실측치를 보고만 함
    (우리 자체 슬랙 계산식과 팀 계산식이 달라 사전 추정만으로는 못 정함)

검증 방법:
  _team_qsettle_core_ref.py(팀 qsettle_core.py를 그대로 복사해온 읽기전용 참고본)의
  build_qubo()/brute_truth()를 실제로 호출해서:
    1) 우리 큐빗 수 추정치 vs 팀 실제 슬랙 인코딩 큐빗 수가 얼마나 다른지
    2) 우리가 전수탐색으로 구한 최적해(best_score)와 팀 QUBO의 브루트포스 정답이 일치하는지
       (불일치하면 팀의 PENALTY=20이 우리 데이터 스케일에서 불충분하다는 신호)
  를 인스턴스별로 확인한다.

실행:
  uv run --with numpy --with pandas python adapter_to_team_format.py
"""
from __future__ import annotations

import os
import sys
import json

sys.dont_write_bytecode = True  # 팀 참고 코드 import 시 __pycache__ 생성 방지

import pandas as pd

import config as C
import _team_qsettle_core_ref as qcore

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CORE_SET = set(C.CORE_BANKS)
WEIGHTS = (1.0, 0.0, 0.0)  # settle 단일목적 — run_3brains.py 기본값과 동일


def convert(raw: dict) -> qcore.Instance:
    """cut_instances.json의 한 인스턴스를 팀 Instance로 변환한다."""
    banks = raw["banks"]
    payments = [
        (p["sender"], p["receiver"], p["q_amount"], 1.0)  # delay_weight 임시 1.0
        for p in raw["payments"]
    ]
    balances = {b: int(v) for b, v in raw["balances"].items()}
    core = set(banks) & CORE_SET
    meta = {
        "source_id": raw["id"],
        "scenario": raw["scenario"],
        "window_minutes": raw["window_minutes"],
        "our_qubits": raw["n_qubits"],
        "our_best_score": raw["best_score"],
        "delay_weight_note": "임시 기본값 1.0 — 팀 확인 후 조정 필요",
    }
    return qcore.Instance(banks, payments, balances, core, meta)


def main():
    src_path = os.path.join(OUT_DIR, "cut_instances.json")
    with open(src_path, encoding="utf-8") as f:
        raw_instances = json.load(f)

    report_rows = []
    converted_out = []

    for raw in raw_instances:
        inst = convert(raw)
        row = {"id": raw["id"], "scenario": raw["scenario"]}
        try:
            Q, const, npay, n_total = qcore.build_qubo(inst, weights=WEIGHTS)
            truth_x, truth_e, tobj, tfeas = qcore.brute_truth(inst, weights=WEIGHTS)

            row.update({
                "our_qubits": raw["n_qubits"],
                "team_qubits": n_total,
                "under_team_default_cap13": n_total <= 13,
                "our_best_score": raw["best_score"],
                "team_best_score": tobj["settle"],
                "score_match": tobj["settle"] == raw["best_score"],
                "team_truth_feasible": tfeas,
                "core_banks_in_instance": sorted(inst.core),
                "error": "",
            })
        except Exception as e:
            row.update({"error": str(e)})
        report_rows.append(row)

        converted_out.append({
            "id": raw["id"],
            "scenario": raw["scenario"],
            "banks": inst.banks,
            "payments": inst.payments,
            "balances": inst.balances,
            "core": sorted(inst.core),
            "meta": inst.meta,
        })

    # 변환된 팀 포맷 인스턴스 저장
    conv_path = os.path.join(OUT_DIR, "team_format_instances.json")
    with open(conv_path, "w", encoding="utf-8") as f:
        json.dump(converted_out, f, ensure_ascii=False, indent=2, default=str)

    # 검증 리포트 저장
    report_df = pd.DataFrame(report_rows)
    report_path = os.path.join(OUT_DIR, "team_format_verification.csv")
    report_df.to_csv(report_path, index=False, encoding="utf-8-sig")

    print(report_df.to_string(index=False))
    print(f"\n[완료] 변환 {len(converted_out)}건 -> team_format_instances.json")
    print(f"[완료] 검증 리포트 -> team_format_verification.csv")

    n_over_cap = int((~report_df["under_team_default_cap13"]).sum()) if "under_team_default_cap13" in report_df else None
    n_mismatch = int((~report_df["score_match"]).sum()) if "score_match" in report_df else None
    n_infeasible_truth = int((~report_df["team_truth_feasible"]).sum()) if "team_truth_feasible" in report_df else None
    print(f"\n[요약] 팀 기본 큐빗상한(13) 초과: {n_over_cap}건 / 정답 불일치: {n_mismatch}건 / "
          f"팀 QUBO 정답이 실제론 불법: {n_infeasible_truth}건")


if __name__ == "__main__":
    main()
