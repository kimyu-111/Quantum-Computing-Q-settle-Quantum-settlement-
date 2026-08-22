# -*- coding: utf-8 -*-
"""
cut_instances.py — 원장에서 양자 하드웨어용 소문제("연습문제") 절단

Q-Settle 가상데이터 생성 보고서 2.2절 "3단계 — 연습문제 오려내기" 및 2.3~2.4절의
방법론을 재구현한다. generate_ledger.py가 만드는 하루치 원장은 그 자체로는 양자
실험에 못 쓴다(결제 3만여 건, 큐빗 수천~수만 개 필요) — 짧은 시간창을 잘라 서로
주고받은 흔적이 있는 은행 2~4곳만 남기고, 금액을 정수로 양자화해 큐빗 한계 안으로
줄이는 이 단계가 있어야 실제로 쓸 수 있는 문제가 된다.

절차 (Q-Settle 2.2절 그대로):
  1. 짧은 시간창(기본 2분, 못 찾으면 10분->60분으로 확대)을 자른다
  2. 그 안에서 서로 주고받은 흔적이 있는 은행 조합(양방향 A<->B 또는 순환 A->B->C->A)을 찾는다
  3. 금액을 작은 정수로 양자화한다
  4. 은행별 자금(잔고)을 배율로 정한다 — '평시'와 '자금부족' 두 국면
  5. 큐빗 수(결제 1건당 1칸 + 은행별 잔고 표현용 슬랙칸)를 계산하고, 한계를 넘으면 줄인다
  6. 전수탐색으로 정답을 미리 계산해 검증한다

실행:
  uv run --with numpy --with pandas python cut_instances.py virtual_ledger_v2_seed20260726.csv
"""
from __future__ import annotations

import os
import sys
import json
import math
import itertools
import datetime as dt
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 파라미터 [측정: Q-Settle 2.2·2.4절] / [설계값: 명시]
# ---------------------------------------------------------------------------
WINDOW_MINUTES_LADDER = [2, 10, 60]     # [측정: Q-Settle "2분 안에 못 찾으면 10분·60분으로 확대"]
MIN_BANKS, MAX_BANKS = 2, 4             # [측정: Q-Settle 3.3절 연습문제 규모]
MIN_PAYMENTS, MAX_PAYMENTS = 3, 8       # [측정: Q-Settle 3.3·3.4절 연습문제 규모]
QUBIT_LIMIT_EXACT = 16                  # [측정: Q-Settle "정답 대조가 가능한 한계선 16칸"]
QUBIT_LIMIT_SOFT = 22                   # [측정: Q-Settle "장애복구 문제는 21칸, 일부는 22칸 한계"]
QUANTIZE_LEVELS = 7                     # [측정: 기획서 "금액을 7개 구간으로 양자화"]
LIQUIDITY_NORMAL = 0.5                  # [설계값: '평시' 국면 — 넉넉한 자금]
LIQUIDITY_TIGHT = 0.2                   # [설계값: '자금부족' 국면 — 빠듯한 자금]
N_INSTANCES_TARGET = 10                 # [측정: Q-Settle "연습문제 10개"]
RNG_SEED = 20260726


# ---------------------------------------------------------------------------
# 1. 시간창 자르기 + 은행 조합 찾기
# ---------------------------------------------------------------------------
def find_reciprocal_window(df: pd.DataFrame, rng: np.random.Generator, max_tries: int = 4000):
    """무작위 시작시각에서 창을 넓혀가며(2->10->60분) 서로 주고받은 흔적이 있는
    은행 조합을 찾는다. 찾으면 (window_df, banks, window_minutes)를 반환한다."""
    t0 = df["Time"].min()
    t1 = df["Time"].max()
    total_seconds = int((t1 - t0).total_seconds())

    for window_min in WINDOW_MINUTES_LADDER:
        for _ in range(max_tries):
            start_offset = rng.integers(0, max(total_seconds - window_min * 60, 1))
            start = t0 + dt.timedelta(seconds=int(start_offset))
            end = start + dt.timedelta(minutes=window_min)
            win = df[(df["Time"] >= start) & (df["Time"] < end)]
            if len(win) < MIN_PAYMENTS:
                continue

            banks = find_bank_subset_with_reciprocity(win, rng)
            if banks is None:
                continue

            sub = win[win["Sender"].isin(banks) & win["Receiver"].isin(banks)]
            if MIN_PAYMENTS <= len(sub) <= MAX_PAYMENTS:
                return sub.reset_index(drop=True), banks, window_min
    return None, None, None


def find_bank_subset_with_reciprocity(win: pd.DataFrame, rng: np.random.Generator):
    """양방향(A<->B) 또는 순환(A->B->C->A) 구조가 있는 은행 2~4곳을 찾는다."""
    edges = set(zip(win["Sender"], win["Receiver"]))
    banks_in_window = pd.unique(pd.concat([win["Sender"], win["Receiver"]]))
    if len(banks_in_window) < MIN_BANKS:
        return None

    # 1) 가장 쉬운 경우: 양방향 쌍(A->B, B->A)이 있는지부터 찾는다
    bidir_pairs = [(a, b) for (a, b) in edges if (b, a) in edges]
    rng.shuffle(bidir_pairs)
    for a, b in bidir_pairs:
        cand = {a, b}
        # 확장: 이 두 은행과 거래하는 제3의 은행을 추가로 붙여본다(최대 4곳)
        extra = [x for x in banks_in_window if x not in cand]
        rng.shuffle(extra)
        for e in extra:
            if len(cand) >= MAX_BANKS:
                break
            touches = any((e, c) in edges or (c, e) in edges for c in cand)
            if touches:
                cand.add(e)
        if MIN_BANKS <= len(cand) <= MAX_BANKS:
            return cand

    # 2) 양방향 쌍이 없으면 3사이클(A->B->C->A) 탐색
    banks_list = list(banks_in_window)
    for a in banks_list:
        for b in banks_list:
            if (a, b) not in edges or a == b:
                continue
            for c in banks_list:
                if c in (a, b):
                    continue
                if (b, c) in edges and (c, a) in edges:
                    return {a, b, c}
    return None


# ---------------------------------------------------------------------------
# 2. 금액 양자화 + 은행 잔고 배정
# ---------------------------------------------------------------------------
def quantize_amounts(amounts: np.ndarray) -> tuple[np.ndarray, float]:
    """[측정: 기획서 "금액을 7개 구간으로 양자화"] 최솟값을 1단위로 두고 등간격
    정수로 반올림한다. 반환값: (정수화된 금액, 1단위의 실제 원화 가치)."""
    lo, hi = amounts.min(), amounts.max()
    if hi <= lo:
        return np.ones_like(amounts, dtype=int), float(lo)
    unit = (hi - lo) / QUANTIZE_LEVELS
    unit = max(unit, 1.0)
    q = np.round((amounts - lo) / unit).astype(int) + 1  # 1..QUANTIZE_LEVELS+1
    return q, float(unit)


def assign_balances(banks: set, sub: pd.DataFrame, q_amounts: np.ndarray, multiplier: float) -> dict:
    """[설계값: Q-Settle 2.3절 "은행 사이의 비율은 데이터에서, 전체 수준만 조절"]
    은행별 총 송신 정수금액에 배율을 곱해 잔고로 삼는다."""
    sub = sub.copy()
    sub["QAmt"] = q_amounts
    sent = sub.groupby("Sender")["QAmt"].sum()
    bal = {}
    max_sent = sent.max() if len(sent) else 1
    for b in banks:
        base = sent.get(b, max_sent * 0.5)  # 창 안에서 송신 기록이 없으면 중간값으로 근사
        bal[b] = max(1, int(round(base * multiplier)))
    return bal


# ---------------------------------------------------------------------------
# 3. 큐빗 수 계산 — 결제 1건당 1칸 + 은행별 잔고 표현용 슬랙칸
# ---------------------------------------------------------------------------
def count_qubits(n_payments: int, balances: dict) -> tuple[int, dict]:
    """[측정: 기획서 "여분 칸(슬랙)은 은행마다 0부터 표현 가능한 최댓값까지"]"""
    slack_bits = {b: max(1, math.ceil(math.log2(v + 1))) for b, v in balances.items()}
    total = n_payments + sum(slack_bits.values())
    return total, slack_bits


# ---------------------------------------------------------------------------
# 4. 전수탐색 정답 계산 (합격조건①②③) + 최소 벌점 계산 (합격조건⑤)
# ---------------------------------------------------------------------------
def brute_force(sub: pd.DataFrame, q_amounts: np.ndarray, balances: dict):
    n = len(sub)
    senders = sub["Sender"].tolist()
    receivers = sub["Receiver"].tolist()

    best_score, best_x, feasible_count = -1, None, 0
    all_results = []
    for bits in itertools.product([0, 1], repeat=n):
        net_debit = {b: 0 for b in balances}
        for i, x in enumerate(bits):
            if x == 0:
                continue
            net_debit[senders[i]] += q_amounts[i]
            net_debit[receivers[i]] -= q_amounts[i]
        feasible = all(net_debit[b] <= balances[b] for b in balances)
        score = sum(q_amounts[i] for i, x in enumerate(bits) if x == 1) if feasible else -1
        all_results.append((bits, feasible, score))
        if feasible:
            feasible_count += 1
            if score > best_score:
                best_score, best_x = score, bits

    all_processed = sum(q_amounts)
    greedy_order = sorted(range(n), key=lambda i: -q_amounts[i])
    greedy_net = {b: 0 for b in balances}
    greedy_score = 0
    for i in greedy_order:
        s, r, a = senders[i], receivers[i], q_amounts[i]
        trial = dict(greedy_net)
        trial[s] = trial.get(s, 0) + a
        trial[r] = trial.get(r, 0) - a
        if all(trial[b] <= balances[b] for b in balances):
            greedy_net = trial
            greedy_score += a

    return {
        "n_payments": n,
        "feasible_count": feasible_count,
        "best_score": int(best_score),
        "best_solution": best_x,
        "all_amount": int(all_processed),
        "fully_feasible": bool(best_score == all_processed),
        "greedy_score": int(greedy_score),
        "netting_benefit": bool(best_score > greedy_score),  # 합격조건④ 근사
    }


def min_penalty(sub: pd.DataFrame, q_amounts: np.ndarray, balances: dict, best_score: int) -> float:
    """[측정: 기획서 2.3절 기술상세 "규칙을 어긴 모든 조합이 정답을 이기지 못할 조건"]
    점수 = 처리금액 - 벌점*(음수가 된 잔고초과분)^2 를 최대화한다고 볼 때, 위반해서
    얻는 추가금액(최대 전체금액)보다 벌점에 의한 손실이 항상 크도록 하는 최소 벌점을
    이분탐색으로 구한다(문제가 작아 전수탐색으로 직접 구해도 된다)."""
    n = len(sub)
    senders = sub["Sender"].tolist()
    receivers = sub["Receiver"].tolist()
    all_amount = int(sum(q_amounts))

    def violation_penalty_needed():
        worst_ratio = 0.0
        for bits in itertools.product([0, 1], repeat=n):
            net_debit = {b: 0 for b in balances}
            for i, x in enumerate(bits):
                if x == 0:
                    continue
                net_debit[senders[i]] += q_amounts[i]
                net_debit[receivers[i]] -= q_amounts[i]
            excess_sq = sum(max(0, net_debit[b] - balances[b]) ** 2 for b in balances)
            if excess_sq == 0:
                continue
            processed = sum(q_amounts[i] for i, x in enumerate(bits) if x == 1)
            gain_over_best = processed - best_score
            if gain_over_best <= 0:
                continue
            ratio = gain_over_best / excess_sq
            worst_ratio = max(worst_ratio, ratio)
        return worst_ratio

    return round(violation_penalty_needed() + 1e-6, 4)


# ---------------------------------------------------------------------------
# 5. 메인
# ---------------------------------------------------------------------------
@dataclass
class Instance:
    id: str
    window_start: str
    window_minutes: int
    banks: list
    n_payments: int
    scenario: str  # "normal" or "tight"
    liquidity_multiplier: float
    unit_krw: float
    n_qubits: int
    slack_bits: dict
    balances: dict
    payments: list  # [{sender, receiver, q_amount}]
    feasible_count: int
    best_score: int
    all_amount: int
    fully_feasible: bool
    netting_benefit: bool
    min_penalty: float
    pass_conditions: dict


def build_instance(sub: pd.DataFrame, banks: set, window_start, window_min: int,
                    scenario: str, multiplier: float, idx: int) -> Instance | None:
    q_amounts, unit = quantize_amounts(sub["Amount_KRW"].to_numpy())
    balances = assign_balances(banks, sub, q_amounts, multiplier)
    n_qubits, slack_bits = count_qubits(len(sub), balances)

    result = brute_force(sub, q_amounts, balances)
    pen = min_penalty(sub, q_amounts, balances, result["best_score"]) if result["feasible_count"] < 2 ** len(sub) else 0.0

    pass_conditions = {
        "size_ok": n_qubits <= QUBIT_LIMIT_SOFT,
        "solvable": result["feasible_count"] >= 2,
        "scenario_ok": True,   # 평시/자금부족 쌍으로 만들 때 상위 함수에서 별도 검사
        "netting_benefit": result["netting_benefit"],
        "scoreable": True,     # 최소 벌점이 유한하면 항상 참(위반 조합이 유한하므로)
    }
    if not (pass_conditions["size_ok"] and pass_conditions["solvable"]):
        return None

    return Instance(
        id=f"INST{idx:03d}_{scenario}",
        window_start=str(window_start),
        window_minutes=window_min,
        banks=sorted(banks),
        n_payments=len(sub),
        scenario=scenario,
        liquidity_multiplier=multiplier,
        unit_krw=unit,
        n_qubits=n_qubits,
        slack_bits=slack_bits,
        balances=balances,
        payments=[
            {"sender": s, "receiver": r, "q_amount": int(a)}
            for s, r, a in zip(sub["Sender"], sub["Receiver"], q_amounts)
        ],
        feasible_count=result["feasible_count"],
        best_score=result["best_score"],
        all_amount=result["all_amount"],
        fully_feasible=result["fully_feasible"],
        netting_benefit=result["netting_benefit"],
        min_penalty=pen,
        pass_conditions=pass_conditions,
    )


def main():
    if len(sys.argv) < 2:
        print("사용법: uv run --with numpy --with pandas python cut_instances.py <원장.csv>")
        sys.exit(1)

    path = sys.argv[1]
    df = pd.read_csv(path)
    df["Time"] = pd.to_datetime(df["Time"])
    rng = np.random.default_rng(RNG_SEED)

    instances = []
    attempts = 0
    max_attempts = N_INSTANCES_TARGET * 150
    while len(instances) < N_INSTANCES_TARGET and attempts < max_attempts:
        attempts += 1
        sub, banks, window_min = find_reciprocal_window(df, rng)
        if sub is None:
            continue

        # 같은 시간창·같은 결제목록으로 '평시'와 '자금부족' 두 국면을 함께 만든다
        # (Q-Settle 3.3절: "결제 목록이 완전히 같고 은행 자금만 다르다")
        inst_normal = build_instance(sub, banks, sub["Time"].min(), window_min,
                                      "normal", LIQUIDITY_NORMAL, len(instances))
        inst_tight = build_instance(sub, banks, sub["Time"].min(), window_min,
                                     "tight", LIQUIDITY_TIGHT, len(instances))
        if inst_normal is None or inst_tight is None:
            continue

        # 합격조건③ "평시는 전부 처리 가능, 자금부족은 불가능" 정식 검사
        if not (inst_normal.fully_feasible and not inst_tight.fully_feasible):
            continue
        # 합격조건④ "묶을 이유가 있는가" — 자금부족 국면에서 최적해가 탐욕적 처리보다
        # 나아야 한다(그렇지 않으면 조합 최적화를 할 이유가 없는 시시한 문제가 된다).
        if not inst_tight.netting_benefit:
            continue

        instances.append(inst_normal)
        instances.append(inst_tight)

    out_path = os.path.join(OUT_DIR, "cut_instances.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(i) for i in instances], f, ensure_ascii=False, indent=2, default=str)

    rows = []
    for i in instances:
        rows.append({
            "id": i.id, "scenario": i.scenario, "banks": len(i.banks), "payments": i.n_payments,
            "window_min": i.window_minutes, "qubits": i.n_qubits, "feasible_count": i.feasible_count,
            "best_score": i.best_score, "all_amount": i.all_amount, "fully_feasible": i.fully_feasible,
            "netting_benefit": i.netting_benefit, "min_penalty": i.min_penalty,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, "cut_instances_summary.csv"), index=False, encoding="utf-8-sig")

    print(summary.to_string(index=False))
    print(f"\n[완료] {len(instances)}개 연습문제 -> cut_instances.json, cut_instances_summary.csv")
    print(f"(시도 {attempts}회 중 통과 {len(instances)}개, 목표 {N_INSTANCES_TARGET * 2}개)")


if __name__ == "__main__":
    main()
