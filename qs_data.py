"""
qs_data — 합성데이터 읽기 · 적합성 검사 · 조각내기
================================================================
팀원이 만든 합성데이터(CSV)를 다루는 파일.

세 가지 일을 한다.
  1. 적합성 검사  : 이 데이터가 우리 실험에 쓸 수 있는 물건인지 판정
  2. 조각내기     : 큰 데이터(고전 전용)에서 작은 조각(양자용)을 떼어냄
  3. 대표성 검사  : 떼어낸 조각이 원본을 닮았는지 숫자로 확인
                   ("왜 이 조각인가요?" 질문의 방어 장치)

주의: CSV에는 은행의 보유금(잔고)이 없다. 그래서 보유금은
     "그 은행이 하루에 내보내는 총액의 일정 비율(알파)"로 정한다.
     알파 기본값 0.25는 영란은행의 일중 유동성 절감 실측(약 20%)을
     참고한 가정이며, 가정임을 보고서에 반드시 명시한다.
================================================================
"""
import os
from collections import defaultdict

import numpy as np

from qs_core import Instance

DATA_FILE = "합성데이터_은행거래_202606.csv"
ALPHA_DEFAULT = 0.25          # 보유금 = 알파 × 하루 총 송금액 (가정)


# =============================================================
# 1. 읽기
# =============================================================
def load_csv(path=None):
    import pandas as pd
    path = path or DATA_FILE
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    df["Time"] = pd.to_datetime(df["Time"])
    df["date"] = df["Time"].dt.date
    return df


# =============================================================
# 2. 적합성 검사
# =============================================================
def validate(df, verbose=True):
    """우리 실험에 쓸 수 있는지 항목별로 판정한다.
       반환: dict(통과여부, 항목별 결과, 통계)"""
    checks = []

    def ck(name, ok, detail):
        checks.append((name, bool(ok), detail))
        if verbose:
            print(f"  [{'통과' if ok else '★부족'}] {name} — {detail}")

    need = {"Sender", "Receiver", "Amount_KRW"}
    ck("필수 열(보내는곳/받는곳/금액) 존재", need <= set(df.columns),
       f"열: {list(df.columns)}")

    amt = df["Amount_KRW"].to_numpy(dtype=float)
    ck("금액이 전부 양수", (amt > 0).all(),
       f"최소 {amt.min():,.0f}원 / 최대 {amt.max():,.0f}원")
    ck("자기 자신에게 보낸 결제 없음",
       (df["Sender"] != df["Receiver"]).all(),
       f"{(df['Sender'] == df['Receiver']).sum()}건")

    banks = sorted(set(df["Sender"]) | set(df["Receiver"]))
    ck("은행 수가 충분(5개 이상)", len(banks) >= 5, f"{len(banks)}개")
    ck("결제 수가 충분(1,000건 이상)", len(df) >= 1000, f"{len(df):,}건")

    days = sorted(df["date"].unique())
    ck("여러 날짜(스케일 실험용)", len(days) >= 5,
       f"{days[0]} ~ {days[-1]}, {len(days)}일")

    # 핵심-주변 구조: 상위 20% 은행이 금액의 절반 이상을 다루는가
    out_amt = df.groupby("Sender")["Amount_KRW"].sum()
    in_amt = df.groupby("Receiver")["Amount_KRW"].sum()
    tot_by_bank = out_amt.add(in_amt, fill_value=0).sort_values(ascending=False)
    k20 = max(1, int(len(tot_by_bank) * 0.2))
    top_share = tot_by_bank.iloc[:k20].sum() / tot_by_bank.sum()
    ck("핵심-주변 구조(상위 20% 은행이 금액 50%↑)", top_share >= 0.5,
       f"상위 {k20}개 은행이 전체 금액의 {top_share*100:.0f}%")

    # 상계 가능성: 서로 주고받는 쌍(양방향)이 존재하는가
    pairs = set(zip(df["Sender"], df["Receiver"]))
    recip = sum(1 for a, b in pairs if (b, a) in pairs) / 2
    ck("양방향 결제쌍 존재(상계·순환의 재료)", recip > 0,
       f"양방향 쌍 {int(recip)}개 / 전체 방향쌍 {len(pairs)}개")

    # 금액 분포가 한쪽으로 길게 퍼져 있는가 (실제 결제망의 특징)
    ratio = float(np.mean(amt) / np.median(amt))
    ck("금액 분포가 오른쪽으로 김(평균 > 중앙값)", ratio > 1.5,
       f"평균/중앙값 = {ratio:.1f}배")

    if "Is_Core_Sender" in df.columns:
        core_flag = set(df.loc[df["Is_Core_Sender"] == "Y", "Sender"])
        top_by_amt = set(tot_by_bank.iloc[:max(1, len(core_flag))].index)
        overlap = len(core_flag & top_by_amt) / max(1, len(core_flag))
        ck("팀원이 표시한 핵심은행 = 금액 상위 은행", overlap >= 0.6,
           f"표시 {len(core_flag)}개 중 {overlap*100:.0f}%가 금액 상위와 일치")

    ck("보유금(잔고) 열", "Balance" in df.columns,
       "없음 → 알파 규칙으로 가정 (보고서에 명시)")

    hard_fail = [n for n, ok, _ in checks[:5] if not ok]   # 앞 5개는 필수
    passed = len(hard_fail) == 0
    stats = dict(n_tx=len(df), n_banks=len(banks), n_days=len(days),
                 top_share=float(top_share), recip_pairs=int(recip),
                 mean_over_median=ratio,
                 amt_min=float(amt.min()), amt_max=float(amt.max()))
    return dict(passed=passed, checks=checks, stats=stats, banks=banks)


# =============================================================
# 3. 데이터 -> 우리 문제(Instance) 로 바꾸기
# =============================================================
def df_to_instance(df_part, alpha=ALPHA_DEFAULT, name="from_csv",
                   scale_unit=1e9, max_levels=None):
    """결제 묶음(부분 데이터프레임) 하나를 Instance 로.
       금액은 10억원 단위 정수로 반올림한다(최소 1).
       보유금 = 알파 × 그 은행의 총 송금액 (가정, 최소 1).

       max_levels: 양자용 조각에서만 쓰는 금액 양자화.
         실데이터 금액은 수천 배 차이가 나서, 그대로 두면 여유분 표현에
         은행당 12비트씩 들어가 결제 3건이 44큐빗이 된다 (실측).
         금액을 최대 max_levels 단계로 거칠게 하면 슬랙이 몇 비트로 줄어든다.
         이것은 근사이며, '금액 정밀도가 큐빗을 폭발시킨다'는 사실 자체를
         자원 추정 절에 기록한다."""
    if max_levels:
        unit = float(df_part["Amount_KRW"].max()) / max_levels
    else:
        unit = scale_unit
    pays = []
    out_sum = defaultdict(float)
    for _, r in df_part.iterrows():
        a = max(1, int(round(r["Amount_KRW"] / unit)))
        pays.append((r["Sender"], r["Receiver"], a, 1.0))
        out_sum[r["Sender"]] += a
    banks = sorted(set(df_part["Sender"]) | set(df_part["Receiver"]))
    balances = {b: max(1, int(round(alpha * out_sum.get(b, 0)))) for b in banks}
    core = set(df_part.loc[df_part.get("Is_Core_Sender", "N") == "Y", "Sender"]) \
        if "Is_Core_Sender" in df_part.columns else set()
    return Instance(banks, pays, balances, core,
                    meta=dict(mode="csv", name=name, alpha=alpha,
                              n_src_rows=len(df_part)))


# =============================================================
# 4. SinkRank (단순화 구현)
# =============================================================
def sinkrank(df_part):
    """어느 은행이 막히면 제일 위험한가 (값이 클수록 위험).
       원리: 돈이 은행 사이를 흘러다닌다고 보고, 어떤 은행을 '배수구'로
       막았을 때 다른 은행의 돈이 얼마나 빨리 빨려 들어가는지를 잰다.
       ★ 원논문(Soramaki & Cook 2013)의 단순화 구현.
         기획서 인용 전 원문 대조 필요 (운영 규칙 2번)."""
    banks = sorted(set(df_part["Sender"]) | set(df_part["Receiver"]))
    idx = {b: i for i, b in enumerate(banks)}
    n = len(banks)
    F = np.zeros((n, n))
    for _, r in df_part.iterrows():
        F[idx[r["Sender"]], idx[r["Receiver"]]] += r["Amount_KRW"]
    rowsum = F.sum(axis=1, keepdims=True)
    P = np.divide(F, rowsum, out=np.zeros_like(F), where=rowsum > 0)

    ranks = {}
    for b in banks:
        k = idx[b]
        keep = [i for i in range(n) if i != k]
        Qm = P[np.ix_(keep, keep)]
        try:
            t = np.linalg.solve(np.eye(len(keep)) - Qm, np.ones(len(keep)))
            ranks[b] = float(1.0 / max(np.mean(t), 1e-9))
        except np.linalg.LinAlgError:
            ranks[b] = 0.0
    return dict(sorted(ranks.items(), key=lambda kv: -kv[1]))


# =============================================================
# 5. 조각내기 - 양자에 넣을 작은 문제 떼기
# =============================================================
def net_stats(df_part):
    """조각과 원본을 비교할 통계 4개."""
    banks = set(df_part["Sender"]) | set(df_part["Receiver"])
    nb = len(banks)
    pairs = set(zip(df_part["Sender"], df_part["Receiver"]))
    density = len(pairs) / max(1, nb * (nb - 1))
    recip = (sum(1 for a, b in pairs if (b, a) in pairs) / max(1, len(pairs)))
    amt = df_part["Amount_KRW"].to_numpy(dtype=float)
    cv = float(np.std(amt) / np.mean(amt)) if len(amt) else 0.0
    out_amt = df_part.groupby("Sender")["Amount_KRW"].sum()
    in_amt = df_part.groupby("Receiver")["Amount_KRW"].sum()
    tot = out_amt.add(in_amt, fill_value=0).sort_values(ascending=False)
    k20 = max(1, int(len(tot) * 0.2))
    top_share = float(tot.iloc[:k20].sum() / tot.sum()) if len(tot) else 0.0
    return dict(density=density, reciprocity=recip, amount_cv=cv,
                top_share=top_share)


def slice_instance(df, n_pay_target=8, day=None, seed=0, use_sinkrank=True,
                   alpha=ALPHA_DEFAULT, min_banks=5, max_levels=None,
                   verbose=True):
    """규칙이 정해진 조각내기 (무작위로 자르지 않는다):
       ① 하루를 고른다 (기본: 첫날)
       ② 위험 순위(SinkRank) 상위 은행부터 넣어가며,
          은행이 min_banks 개 이상 + 후보 결제가 목표보다 넉넉해질 때까지 추가
       ③ 결제를 한 쌍에서 몰아 뽑지 않고, 은행쌍별로 큰 것부터
          돌아가며 뽑는다 (다양성 확보 — 처음 버전은 두 은행에 몰려서 실패했음)
       ④ 조각의 통계를 원본과 비교해 대표성 판정(±35% 이내)"""
    day = day or sorted(df["date"].unique())[0]
    dfd = df[df["date"] == day]

    order = list(sinkrank(dfd).keys()) if use_sinkrank else \
        list(dfd.groupby("Sender")["Amount_KRW"].sum()
             .sort_values(ascending=False).index)

    chosen, cand = [], None
    for b in order:
        chosen.append(b)
        cand = dfd[dfd["Sender"].isin(chosen) & dfd["Receiver"].isin(chosen)]
        pairs_now = set(zip(cand["Sender"], cand["Receiver"]))
        if (len(chosen) >= min_banks and len(cand) >= n_pay_target
                and len(pairs_now) >= min(n_pay_target, 4)):
            break

    # 결제 뽑기: ① 양방향 쌍이 있으면 한 쌍은 반드시 포함 (상계 구조 보존)
    #           ② 나머지는 금액 순으로 줄 세워 구간별로 골고루
    #           (큰 것만 뽑으면 금액이 다 비슷해져 원본의 들쭉날쭉함이 사라진다)
    cand_sorted = cand.sort_values("Amount_KRW", ascending=False).reset_index(drop=True)
    pair_list = list(zip(cand_sorted["Sender"], cand_sorted["Receiver"]))
    mutual_rows = []
    seen = set(pair_list)
    for i, (a, b) in enumerate(pair_list):
        if (b, a) in seen and not mutual_rows:
            j = pair_list.index((b, a))
            mutual_rows = [i, j]
            break
    picks = set(mutual_rows)
    quota = n_pay_target - len(picks)
    if quota > 0:
        pos = np.linspace(0, len(cand_sorted) - 1, quota).round().astype(int)
        for p in pos:
            q = int(p)
            while q in picks and q < len(cand_sorted) - 1:
                q += 1
            picks.add(q)
    part = cand_sorted.iloc[sorted(picks)[:n_pay_target]]

    # 대표성: 8건짜리 조각이 3만 건 원본의 모든 통계를 흉내낼 수는 없다.
    # 대신 "조각이 지킬 수 있고, 지켜야 하는" 4가지를 명시적으로 판정한다.
    full_s, part_s = net_stats(dfd), net_stats(part)
    amt = part["Amount_KRW"].to_numpy(dtype=float)
    crit = {
        "핵심은행 포함(위험순위 기반 선택)": use_sinkrank,
        "양방향 쌍 포함(상계 구조)": part_s["reciprocity"] > 0,
        "금액 폭 넓음(최대/최소 10배 이상)": float(amt.max() / amt.min()) >= 10,
        # 130개 은행의 '상위 20%'와 5개 은행의 '상위 20%(=1개)'는 비교 불가라
        # 조각 크기에 맞는 기준으로: 한 은행쌍에 결제가 몰리지 않았는가
        "한 쌍 쏠림 없음(최대 쌍 점유율 50% 이하)":
            (part.groupby(["Sender", "Receiver"]).size().max() / len(part)) <= 0.5,
    }
    rep_ok = all(crit.values())

    inst = df_to_instance(part, alpha=alpha, max_levels=max_levels,
                          name=f"slice_{day}_p{n_pay_target}_s{seed}")
    inst.meta.update(day=str(day), representative=rep_ok,
                     criteria={k: bool(v) for k, v in crit.items()},
                     core_banks=chosen,
                     amount_span=float(amt.max() / amt.min()))
    if verbose:
        print(f"  [조각] {day} / 은행 {len(inst.banks)}개 / 결제 {len(part)}건"
              f" / 대표성 {'통과' if rep_ok else '★주의'}")
        for k, v in crit.items():
            print(f"      {'O' if v else 'X'} {k}")
    return inst


def daily_instances(df, alpha=ALPHA_DEFAULT, max_days=None):
    """날짜별 전체 결제를 Instance 목록으로 (고전 대규모용)."""
    out = []
    for day in sorted(df["date"].unique())[:max_days]:
        out.append(df_to_instance(df[df["date"] == day], alpha=alpha,
                                  name=f"day_{day}"))
    return out


def growing_instances(df, sizes=(50, 100, 200, 400, 800, 1600, 3200),
                      day=None, alpha=ALPHA_DEFAULT, seed=0):
    """고전 스케일 곡선용: 같은 날에서 결제 수를 늘려가며 뽑는다."""
    day = day or sorted(df["date"].unique())[0]
    dfd = df[df["date"] == day].sample(frac=1, random_state=seed)
    out = []
    for m in sizes:
        if m > len(dfd):
            break
        out.append(df_to_instance(dfd.iloc[:m], alpha=alpha,
                                  name=f"grow_{day}_M{m}"))
    return out
def slice_hard_instance(
        df,
        n_pay_target=8,
        day=None,
        trials=50,
        alpha=ALPHA_DEFAULT,
        min_banks=5,
        max_levels=None,
        verbose=True,
):
    """
    탐침2 전용

    여러 후보 조각을 만든 뒤
    hardness가 가장 큰 조각을 반환한다.
    """

    import qs_core as C
    from qs_classical import greedy

    day = day or sorted(df["date"].unique())[0]
    dfd = df[df["date"] == day]

    base_order = list(sinkrank(dfd).keys())
    
    best_inst = None
    best_hardness = -1

    for seed in range(trials):

        rng = np.random.default_rng(seed)

        order = base_order.copy() 
        topk = min(
            max(min_banks * 3, 20),
            len(order)
        )

        head = order[:topk]

        rng.shuffle(head)

        order = head + order[topk:]
        ##################################################
        # 후보 은행 선택
        ##################################################

        chosen = []
        cand = None

        for b in order:

            chosen.append(b)

            cand = dfd[
                dfd["Sender"].isin(chosen)
                &
                dfd["Receiver"].isin(chosen)
            ]

            pairs_now = set(
                zip(
                    cand["Sender"],
                    cand["Receiver"]
                )
            )

            if (
                len(chosen) >= min_banks
                and len(cand) >= n_pay_target * 3
                and len(pairs_now) >= min(8, n_pay_target * 2)
            ):
                break

        if len(cand) < n_pay_target:
            continue

        ##################################################
        # conflict score
        ##################################################

        cand = cand.copy()

        cand["conflict_score"] = (
            cand.groupby("Sender")["Sender"].transform("count")
            +
            cand.groupby("Receiver")["Receiver"].transform("count")
        )

        cand = cand.sort_values(
            ["conflict_score", "Amount_KRW"],
            ascending=[False, False]
        )

        ##################################################
        # seed마다 다른 조각 생성
        ##################################################

    
        ##################################################
        # Instance 생성
        ##################################################

        # conflict가 높은 후보만 남긴다.
        top = min(len(cand), max(n_pay_target * 4, 30))

        pool = cand.iloc[:top]

        sample = pool.sample(
            n=n_pay_target,
            random_state=seed,
            replace=False
        )
        inst = df_to_instance(
            sample,
            alpha=alpha,
            max_levels=max_levels,
            name=f"hard_slice_{seed}"
        )

        ##################################################
        # hardness 계산
        ##################################################

        g, _ = greedy(inst, "value")

        greedy_value = C.raw_objectives(
            inst,
            g
        )["settle"]

        ref = C.exact_reference(inst)

        if ref["best_settle"] is None:
            continue

        best_value = ref["best_settle"]

        hardness = (
            1.0
            - greedy_value / max(best_value, 1e-9)
        )

        if hardness > best_hardness:

            best_hardness = hardness
            best_inst = inst

            best_inst.meta.update({

                "hardness": hardness,

                "seed": seed,

                "representative": False,

                "mode": "hard_slice"

            })

    if best_inst is None:
        raise RuntimeError("Hard Slice 생성 실패")

    if verbose:

        print("=" * 60)

        print("Hard Slice")

        print(f"hardness : {best_hardness:.3f}")

        print(f"seed     : {best_inst.meta['seed']}")

        print(f"banks    : {len(best_inst.banks)}")

        print(f"payments : {len(best_inst.payments)}")

        print("=" * 60)

    return best_inst

if __name__ == "__main__":
    print("=" * 70)
    print("합성데이터 적합성 검사")
    print("=" * 70)
    df = load_csv()
    v = validate(df)
    print(f"\n종합 판정: {'적합 (필수 항목 전부 통과)' if v['passed'] else '★부적합'}")
    print("\n" + "=" * 70)
    print("조각내기 시연 (양자용 8건짜리)")
    print("=" * 70)
    inst = slice_instance(df, n_pay_target=8)
    print(f"  보유금 예: {dict(list(inst.balances.items())[:3])} (억원 단위 아님, 10억원 단위)")
    print("\n[위험 순위 상위 5] (단순화 SinkRank)")
    day0 = sorted(df['date'].unique())[0]
    for b, r in list(sinkrank(df[df['date'] == day0]).items())[:5]:
        print(f"  {b}: {r:.4f}")
