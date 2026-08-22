# -*- coding: utf-8 -*-
"""
generate_ledger.py — 보강된 가상 결제 원장 생성기 (원본 템플릿 유지판)

대화 합의사항: "완전히 같은 숫자는 아니어도 템플릿(노드 수·명명·컬럼 스키마·전체
규모)은 원본과 동일해야 한다." 이에 따라 원본(virtual_ledger_2026-07-01_seed
20260726.csv, 130개 은행·33,000건·913조원)과 같은 스코프를 유지하면서, 검증 단계에서
실제 개선 효과가 확인된 두 가지 보정만 반영한다.
  1. 금액-거래상대 결합분포 보정 (양방향 거래쌍에 약한 상관 부여)
     -> 유동성 소요 비율을 원본의 40.4%에서 31.7%로 개선(실제 목표 29.9%에 근접)
  2. 꼬리분포 재적합 (원본 CSV 상위 2% 구간을 MLE로 직접 적합)
     -> 최댓값 오차 -81% -> +3.2%로 개선

기본 실행은 원본과 1:1 대응하는 파일 1개만 만든다. 시드 다중화·장애 시나리오는
필요할 때만 --seed/--outage 인자로 켠다(기본은 원본과 동일하게 꺼져 있음).

실행:
  uv run --with numpy --with pandas generate_ledger.py
  uv run --with numpy --with pandas generate_ledger.py --seed 20260727 --outage ecb_like
"""
from __future__ import annotations

import os
import datetime as dt
import numpy as np
import pandas as pd

import config as C

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 1. 은행 가중치 — Zipf 순위 기반, core/periphery 소계가 config의 실측 집중도와
#    정확히 일치하도록 두 블록으로 나누어 정규화한다.
# ---------------------------------------------------------------------------
def build_bank_weights(zipf_s: float = 0.5):
    def zipf_block(n):
        ranks = np.arange(1, n + 1)
        w = 1.0 / (ranks ** zipf_s)
        return w / w.sum()

    core_w = zipf_block(len(C.CORE_BANKS)) * C.CORE_SHARE_COUNT
    peri_w = zipf_block(len(C.PERIPHERY_BANKS)) * (1.0 - C.CORE_SHARE_COUNT)

    core_amt_w = zipf_block(len(C.CORE_BANKS)) * C.CORE_SHARE_AMOUNT
    peri_amt_w = zipf_block(len(C.PERIPHERY_BANKS)) * (1.0 - C.CORE_SHARE_AMOUNT)

    banks = C.CORE_BANKS + C.PERIPHERY_BANKS
    count_w = np.concatenate([core_w, peri_w])
    amt_w = np.concatenate([core_amt_w, peri_amt_w])
    tier = (["core"] * len(C.CORE_BANKS)) + (["periphery"] * len(C.PERIPHERY_BANKS))

    df = pd.DataFrame({
        "bank": banks, "tier": tier,
        "count_weight": count_w, "amount_weight": amt_w,
    })
    return df


# ---------------------------------------------------------------------------
# 2. 거래망(뼈대) 생성 — Q-Settle 방법론과 동일한 2단계 방식
#    (송신은행 -> 그 은행의 거래상대 중에서만 수신은행) 을 그대로 채택한다.
#    이는 Q-Settle 보고서 2.3절이 "한 번에 양쪽을 뽑으면 큰 은행이 이중으로
#    뽑혀 시장이 왜곡된다"고 밝힌 실패를 피하기 위해 이미 검증된 순서다.
# ---------------------------------------------------------------------------
def build_trading_network(bank_df: pd.DataFrame, rng: np.random.Generator):
    banks = bank_df["bank"].tolist()
    n = len(banks)
    w = bank_df["count_weight"].to_numpy()

    partners = {b: set() for b in banks}
    n_possible_pairs = n * (n - 1)
    n_target_pairs = int(n_possible_pairs * C.PAIR_DENSITY)

    idx = np.arange(n)
    attempts = 0
    made = 0
    max_attempts = n_target_pairs * 40
    while made < n_target_pairs and attempts < max_attempts:
        attempts += 1
        i = rng.choice(idx, p=w)
        j = rng.choice(idx, p=w)
        if i == j:
            continue
        a, b = banks[i], banks[j]
        # 이 단계에서는 모든 간선을 순수 단방향으로만 만든다. 역방향(b->a)이 이미
        # 있으면 건너뛴다 — 그렇지 않으면 무작위로 우연히 양방향이 섞여, 아래
        # 명시적 승격 단계의 목표 비율(BIDIRECTIONAL_PAIR_RATIO)을 넘어서게 된다
        # (실제로 첫 구현에서 25.4% 목표가 45.3%로 나온 원인이었다).
        if b in partners[a] or a in partners[b]:
            continue
        partners[a].add(b)
        made += 1

    # 양방향 승격: 목표 비율(BIDIRECTIONAL_PAIR_RATIO)에 맞춰 단방향 쌍 일부를 양방향으로 전환.
    # 위에서 모든 간선이 순수 단방향으로 만들어졌으므로, 여기서 승격한 만큼이
    # 곧 최종 양방향 비율이 된다(자연발생 중복이 섞이지 않음).
    directed_pairs = [(a, b) for a in banks for b in partners[a]]
    rng.shuffle(directed_pairs)
    target_bidir = int(len(directed_pairs) * C.BIDIRECTIONAL_PAIR_RATIO)
    made_bidir = 0
    for a, b in directed_pairs:
        if made_bidir >= target_bidir:
            break
        if a not in partners[b]:
            partners[b].add(a)
            made_bidir += 1

    return partners


# ---------------------------------------------------------------------------
# 3. 금액 분포 — 로그정규 몸통 + 상위 2% 파레토 꼬리, 양방향 상관 보정 포함
# ---------------------------------------------------------------------------
def draw_amounts(n: int, rng: np.random.Generator) -> np.ndarray:
    sigma = 0.9
    mu = np.log(C.AMOUNT_MEDIAN_KRW)
    body = rng.lognormal(mean=mu, sigma=sigma, size=n)
    body = np.clip(body, C.AMOUNT_MIN_KRW, None)

    tail_mask = rng.random(n) > C.TAIL_CUTOFF_PCTL
    n_tail = int(tail_mask.sum())
    if n_tail > 0:
        u = rng.random(n_tail)
        # 꼬리 하한·지수 둘 다 원본 실측 데이터의 MLE 적합값을 그대로 쓴다(config 참조).
        pareto_vals = C.TAIL_FLOOR_KRW * (1 - u) ** (-1 / C.TAIL_PARETO_ALPHA)
        pareto_vals = np.minimum(pareto_vals, C.AMOUNT_MAX_KRW)
        body[tail_mask] = pareto_vals
    return body


def draw_bidirectional_amounts(n_pairs: int, rng: np.random.Generator):
    """양방향 거래쌍의 두 방향 금액에 공통 잠재인자를 섞어 약한 상관을 부여한다.
    [설계값] Q-Settle 표7에서 밝혀진 유일한 불합격 지표(29.9%->40.4%)의 원인 보정."""
    a1 = draw_amounts(n_pairs, rng)
    a2_indep = draw_amounts(n_pairs, rng)
    rho = C.BIDIRECTIONAL_AMOUNT_CORRELATION
    # 상관된 금액 = 독립분과 "상대방 금액을 따라가는 성분"의 가중 혼합 (log 스케일에서 혼합)
    a2 = np.exp(rho * np.log(a1) + (1 - rho) * np.log(a2_indep))
    a2 = np.clip(a2, C.AMOUNT_MIN_KRW, C.AMOUNT_MAX_KRW)
    return a1, a2


# ---------------------------------------------------------------------------
# 4. 시간대 배정 — config.INTRADAY_INTENSITY_CURVE를 선형보간해 강도함수로 사용
# ---------------------------------------------------------------------------
def sample_times(n: int, rng: np.random.Generator) -> np.ndarray:
    curve = C.INTRADAY_INTENSITY_CURVE
    hours = np.array([c[0] for c in curve])
    weights = np.array([c[1] for c in curve])
    # 촘촘한 격자에서 강도함수를 선형보간한 뒤 확률질량으로 사용
    grid = np.linspace(C.MARKET_OPEN_HOUR, C.MARKET_CLOSE_HOUR, 2000)
    intens = np.interp(grid, hours, weights)
    probs = intens / intens.sum()
    picked_hours = rng.choice(grid, size=n, p=probs)
    jitter = rng.uniform(0, (grid[1] - grid[0]), size=n)
    return picked_hours + jitter


def hours_to_timestamp(hours_arr: np.ndarray, base_date: dt.date) -> list:
    out = []
    for h in hours_arr:
        total_seconds = int(round(h * 3600))
        ts = dt.datetime.combine(base_date, dt.time(0, 0, 0)) + dt.timedelta(seconds=total_seconds)
        out.append(ts)
    return out


def apply_outage(hours_arr: np.ndarray, preset: dict | None, rng: np.random.Generator) -> np.ndarray:
    """[측정: 시작시각·지속시간] 장애 구간에 걸린 거래를 구간 종료 직후로 몰아
    ECB 사후보고서 그림1의 '정체 후 급상승' 패턴을 재현한다.
    재개 시각이 정규 마감(17:30)을 넘기면, 실제 ECB 사례("마감을 은행 간 00:00으로
    연장")처럼 연장마감(EXTENDED_CLOSE_HOUR)까지 버스트를 펼쳐 배정한다 — 한 시점에
    뭉개지지 않도록 정규 마감 이후에는 자르지 않는다."""
    if preset is None:
        return hours_arr
    start, dur = preset["start_hour"], preset["duration_hours"]
    end = start + dur
    in_window = (hours_arr >= start) & (hours_arr < end)
    n_stuck = int(in_window.sum())
    if n_stuck == 0:
        return hours_arr

    release_start = max(end, C.MARKET_CLOSE_HOUR if end < C.MARKET_CLOSE_HOUR else end)
    release_end = max(release_start + 0.5, C.EXTENDED_CLOSE_HOUR if end >= C.MARKET_CLOSE_HOUR else end + dur * 0.2)
    span = max(release_end - release_start, 0.2)
    burst_times = release_start + rng.exponential(scale=span / 3, size=n_stuck)
    burst_times = np.minimum(burst_times, C.EXTENDED_CLOSE_HOUR)
    out = hours_arr.copy()
    out[in_window] = burst_times
    return out


# ---------------------------------------------------------------------------
# 5. 메인 생성 루틴
# ---------------------------------------------------------------------------
def generate_one(seed: int, outage_key: str, base_date: dt.date) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bank_df = build_bank_weights()
    partners = build_trading_network(bank_df, rng)

    target_total_krw = C.ORIGINAL_TOTAL_KRW  # 원본 원장 자체를 앵커로 사용(템플릿 유지)

    # 건수는 별도 목표치를 강제하지 않는다. 목표 건수(원본 33,000건 근사치)와
    # 목표 총량(자금종류 합산)은 서로 독립적으로 추정된 값이라, 둘 다 강제하면 한쪽이
    # 깨진다 — 실제로 처음 구현에서 총량에 맞춰 전역 리스케일했더니 Q-Settle이 실측
    # 검증한 금액 중앙값(90억원)이 훼손되는 문제가 발생했다(+208%). 따라서 금액분포는
    # Q-Settle 실측치(중앙값 90억 등)를 그대로 보존하고, 총량 앵커에 도달할 때까지
    # 거래를 계속 생성하는 방식으로 건수를 "결과"로 도출한다.

    core_set = set(C.CORE_BANKS)
    # 은행별 금액가중치(amount_weight)를 평균 1.0으로 정규화 — 거래 금액에 곱해
    # core 은행이 관여한 거래일수록 금액이 커지도록(상위15개 금액비중 39.6% 목표) 유도.
    amt_w = bank_df.set_index("bank")["amount_weight"]
    amt_w_norm = (amt_w / amt_w.mean()).to_dict()

    # 양방향 쌍과 단방향 쌍을 분리해 미리 목록화
    bidir_pairs, uni_pairs = [], []
    seen = set()
    for a, targets in partners.items():
        for b in targets:
            if (a, b) in seen:
                continue
            if b in partners and a in partners[b]:
                if (b, a) not in seen:
                    bidir_pairs.append((a, b))
                    seen.add((a, b)); seen.add((b, a))
            else:
                uni_pairs.append((a, b))
                seen.add((a, b))

    n_bidir_pairs = len(bidir_pairs)
    n_uni = len(uni_pairs)
    bidir_frac = (2 * n_bidir_pairs) / max(2 * n_bidir_pairs + n_uni, 1)
    # (쌍 선택 시 count_weight를 다시 곱하는 방식도 시도했으나, 네트워크 구성
    # 단계의 편중과 이중으로 겹쳐 상위15 비중이 과도해져 되돌렸다 — 균등추출 유지.)

    def weighted(a, b, amt):
        # 두 은행의 amount_weight 기하평균을 damping(0.6제곱)해서 곱한다 — core 은행이
        # 관여한 거래일수록 금액이 커지도록(상위15개 금액비중 목표) 유도하되, damping으로
        # 과도한 왜곡(최초 시도 때 median +208%)은 막는다. 판정에 쓰는 running_total도
        # 반드시 이 가중치 적용 *후* 금액으로 누적해야 목표총량과 최종총량이 어긋나지 않는다.
        m = (amt_w_norm.get(a, 1.0) * amt_w_norm.get(b, 1.0)) ** (0.5 * 0.6)
        return float(np.clip(amt * m, C.AMOUNT_MIN_KRW, C.AMOUNT_MAX_KRW))

    # 목표 총량(target_total_krw)에 도달할 때까지 배치 단위로 거래를 계속 생성한다.
    # 금액분포(draw_amounts/draw_bidirectional_amounts)는 손대지 않으므로 Q-Settle이
    # 검증한 중앙값·꼬리 형태가 그대로 보존되고, 최종 건수는 총량/평균단가로 자연히
    # 정해진다 — 별도의 사후 리스케일은 하지 않는다.
    rows = []
    running_total = 0.0
    batch = 512
    max_iters = 2000
    it = 0
    while running_total < target_total_krw and it < max_iters:
        it += 1
        n_bidir_events = int(batch * bidir_frac) // 2
        n_uni_events = batch - n_bidir_events * 2

        if n_bidir_events > 0 and n_bidir_pairs > 0:
            # 순수 균등추출로 되돌림 — count_weight를 여기서 다시 곱하면 네트워크
            # 구성 단계의 편중과 이중으로 겹쳐 상위15 비중이 과도하게 튄다는 것을
            # 확인했다(31.5%->54.8%). 네트워크 구성 단계의 편중만으로 충분하다.
            pick_idx = rng.integers(0, n_bidir_pairs, size=n_bidir_events)
            a1, a2 = draw_bidirectional_amounts(n_bidir_events, rng)
            for k, pi in enumerate(pick_idx):
                a, b = bidir_pairs[pi]
                v1, v2 = weighted(a, b, a1[k]), weighted(b, a, a2[k])
                rows.append((a, b, v1)); running_total += v1
                rows.append((b, a, v2)); running_total += v2

        if n_uni_events > 0 and n_uni:
            pick_idx = rng.integers(0, n_uni, size=n_uni_events)
            amts = draw_amounts(n_uni_events, rng)
            for k, pi in enumerate(pick_idx):
                a, b = uni_pairs[pi]
                v = weighted(a, b, amts[k])
                rows.append((a, b, v)); running_total += v

    rng.shuffle(rows)
    senders = [r[0] for r in rows]
    receivers = [r[1] for r in rows]
    amounts = np.array([r[2] for r in rows], dtype=float)

    n = len(rows)
    hours = sample_times(n, rng)
    preset = C.OUTAGE_PRESETS.get(outage_key)
    hours = apply_outage(hours, preset, rng)
    order = np.argsort(hours)

    senders = np.array(senders)[order]
    receivers = np.array(receivers)[order]
    amounts = amounts[order]
    hours = hours[order]
    timestamps = hours_to_timestamp(hours, base_date)

    tx_ids = [f"TXB{base_date.strftime('%y%m%d')}{i:06d}" for i in range(n)]

    df = pd.DataFrame({
        "Tx_ID": tx_ids,
        "Time": [t.strftime("%Y-%m-%d %H:%M:%S") for t in timestamps],
        "Sender": senders,
        "Receiver": receivers,
        "Amount_KRW": np.round(amounts, 1),
        "Is_Core_Sender": ["Y" if s in core_set else "N" for s in senders],
        "Is_Core_Receiver": ["Y" if r in core_set else "N" for r in receivers],
    })
    return df


def build_balance_table(bank_df: pd.DataFrame, ledger: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """[제안] 은행별 보유금 = 배율 x 해당 은행의 당일 총 송금액.
    기획서 4-1절 '기본 0.25' 및 3-6절 스윕(0.125~0.5)과 동일한 정의."""
    sent = ledger.groupby("Sender")["Amount_KRW"].sum().rename("Total_Sent_KRW")
    out = bank_df.set_index("bank").join(sent).fillna({"Total_Sent_KRW": 0.0})
    out["Balance_KRW"] = out["Total_Sent_KRW"] * multiplier
    out["Liquidity_Multiplier"] = multiplier
    out["Backlog_Days_Proxy"] = C.backlog_days_from_multiplier(multiplier)
    return out.reset_index().rename(columns={"index": "bank"})


def main():
    import argparse
    parser = argparse.ArgumentParser(description="보강된 가상 결제 원장 생성 (기본: 파일 1개)")
    parser.add_argument("--seed", type=int, default=C.DEFAULT_SEED, help="난수 시드 (기본: 원본과 동일 시드)")
    parser.add_argument("--outage", type=str, default=C.DEFAULT_OUTAGE,
                         choices=list(C.OUTAGE_PRESETS.keys()), help="장애 시나리오 (기본: none=평시)")
    args = parser.parse_args()

    base_date = dt.date(2026, 7, 1)
    bank_df = build_bank_weights()
    df = generate_one(args.seed, args.outage, base_date)

    suffix = "" if args.outage == "none" else f"_{args.outage}"
    fname = f"virtual_ledger_v2_seed{args.seed}{suffix}.csv"
    df.to_csv(os.path.join(OUT_DIR, fname), index=False, encoding="utf-8-sig")
    print(f"[생성] {fname}: {len(df)}건, 합계 {df['Amount_KRW'].sum():.3e}원")

    bal = build_balance_table(bank_df, df, C.LIQUIDITY_MULTIPLIER_DEFAULT)
    bal_fname = f"balance_v2_seed{args.seed}{suffix}.csv"
    bal.to_csv(os.path.join(OUT_DIR, bal_fname), index=False, encoding="utf-8-sig")
    print(f"[생성] {bal_fname} (보조 유동성 테이블, 원본엔 없던 컬럼이라 별도 파일로 분리)")


if __name__ == "__main__":
    main()
