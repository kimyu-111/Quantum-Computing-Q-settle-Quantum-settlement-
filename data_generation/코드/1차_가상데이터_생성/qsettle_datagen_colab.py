"""
Q-Settle : 실데이터 → 가상 데이터 → QUBO 시나리오 생성기 (Google Colab용)
================================================================================
이 파일이 하는 일 (한 줄씩):
  1) data/가상데이터.csv 를 읽어 '통계 프로파일'을 뽑는다          (실데이터 파악)
  2) 그 프로파일과 같은 모양의 가상 RTGS 원장을 새로 만든다        (가상 데이터 생성)
  3) 원장에서 '매칭 사이클 창'을 잘라 QUBO 크기의 시나리오로 줄인다
  4) 전수탐색으로 검증하고 벌점까지 보정한 뒤, 기존 qsettle_* 코드가
     그대로 import 하는 qsettle_data_scenarios.py 로 내보낸다

왜 이런 3단 구조인가:
  기존 코드(qsettle_Toy.py 등)가 먹는 시나리오는 아래 모양이다.
      {"name":..., "banks":[...], "liquidity":{은행:정수}, "payments":[(보낸,받은,정수금액)]}
  그런데 실데이터는 은행 130개 · 결제 33,343건 · 금액 50억~17.8조다.
  build_qubo() 는 결제 1건당 큐빗 1개 + 은행당 슬랙 ceil(log2(최대잔고+1)) 큐빗을 쓰고,
  전수 검증(all_energies)의 상한은 16큐빗이다. 그래서 실데이터를 '줄여서' 넣어야 한다.
  줄이는 규칙을 눈대중이 아니라 데이터에서 뽑아내는 것이 이 파일의 목적이다.

근거 문서: data/how-has-the-liquidity-saving-mechanism-...-chaps.pdf
  (Bank of England Quarterly Bulletin 2014 Q2, Davey & Gray)
  - 일중 유동성 요구량 = 하루 중 '보낸 누계 - 받은 누계'가 최대가 되는 값
    (= 최대 순차변 포지션). 이 정의를 CELL 8에서 그대로 구현했다.
  - LSM = 서로 상쇄되는 결제를 모아 '동시에' 결제 -> 유동성 요구량 약 20% 절감.
    우리 settle() 이 선택된 결제를 동시에 반영하는 것과 정확히 같은 모델이다.
  - 매칭 사이클은 약 20초, 사이클 사이 2분 동안 비긴급 결제가 큐에 쌓인다.
    -> 시나리오를 자르는 기본 창 길이를 2분으로 잡은 근거.
  - 참고 수치: CHAPS 일평균 결제 2,800억£ / 유동성 요구량 212억£ (약 7.6%).

실행 순서: 위에서 아래로 셀을 차례대로.
================================================================================
"""

# %% [markdown]
# # Q-Settle 가상 데이터 생성기
# 실데이터 통계 → 가상 원장 → QUBO 시나리오.
# **편집이 필요한 곳은 셀 2개뿐**입니다 (경로 / 손잡이). 나머지는 그냥 실행하세요.

# %%
# ══════════════════════════════════════════════════════════════════════════════
# ✏️ [사용자 편집 구역 1 / 2]  구글 드라이브 마운트 & 경로
#    ↓↓↓ 이 셀만 본인 드라이브 구조에 맞게 고치세요 ↓↓↓
# ══════════════════════════════════════════════════════════════════════════════
USE_DRIVE = True          # ✏️ Colab에서 드라이브를 쓰면 True, 파일 직접 업로드면 False

if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')          # ✏️ 이미 마운트돼 있으면 그냥 통과된다
    except Exception as _e:                    #    (로컬 PC에서 돌릴 때는 자동으로 건너뜀)
        print(f"[안내] 드라이브 마운트 생략: {_e}")

# ✏️ 프로젝트 루트 (이 아래에 code/ 와 data/ 가 있다고 가정)
PROJECT_DIR = "/content/drive/MyDrive/qsettle/test"

# ✏️ 개별 경로를 직접 지정하고 싶으면 아래 4줄을 고치세요
DATA_CSV = f"{PROJECT_DIR}/data/가상데이터.csv"      # ✏️ 실데이터 원본 CSV
CODE_DIR = f"{PROJECT_DIR}/code"                    # ✏️ qsettle_*.py 들이 있는 폴더
OUT_DIR = f"{PROJECT_DIR}/out"                      # ✏️ 결과물 저장 폴더 (자동 생성)
WORK_DIR = "/content/qsettle_work"                  # ✏️ 실행용 작업 폴더 (드라이브 밖 = 빠름)

# ── 로컬 PC 테스트용 자동 대체 (Colab이 아니면 이 블록이 경로를 바꿔준다) ──────────
import os as _os
if not _os.path.exists(DATA_CSV):
    _here = _os.path.dirname(_os.path.abspath(__file__)) if "__file__" in dir() else _os.getcwd()
    _root = _os.path.dirname(_here) if _os.path.basename(_here) == "code" else _here
    PROJECT_DIR = _root
    DATA_CSV = _os.path.join(_root, "data", "가상데이터.csv")
    CODE_DIR = _os.path.join(_root, "code")
    OUT_DIR = _os.path.join(_root, "out")
    WORK_DIR = _os.path.join(OUT_DIR, "work")
    print(f"[안내] Colab 경로가 없어 로컬 경로로 전환: {PROJECT_DIR}")

_os.makedirs(OUT_DIR, exist_ok=True)
_os.makedirs(WORK_DIR, exist_ok=True)
print("DATA_CSV =", DATA_CSV, "| 존재:", _os.path.exists(DATA_CSV))
print("CODE_DIR =", CODE_DIR, "| 존재:", _os.path.exists(CODE_DIR))
print("OUT_DIR  =", OUT_DIR)

# 경로가 틀렸으면 여기서 바로 알려 준다 (뒤 셀에서 엉뚱한 에러가 나는 걸 막는다)
_missing = [n for n, p in (("DATA_CSV", DATA_CSV), ("CODE_DIR", CODE_DIR))
            if not _os.path.exists(p)]
if _missing:
    raise FileNotFoundError(
        f"경로를 찾을 수 없습니다: {', '.join(_missing)}\n"
        f"  → 이 셀 위쪽의 PROJECT_DIR 을 실제 드라이브 경로로 고치세요.\n"
        f"  → 경로 확인 팁: 왼쪽 파일 탐색기에서 폴더 우클릭 > '경로 복사'")

# %%
# ══════════════════════════════════════════════════════════════════════════════
# ✏️ [사용자 편집 구역 2 / 2]  생성 손잡이 (숫자만 바꾸면 됨)
# ══════════════════════════════════════════════════════════════════════════════
SEED = 20260726          # ✏️ 난수 시드. 바꾸면 다른 가상 데이터. 고정하면 재현 가능.

# --- 가상 원장(하루치 결제 로그)의 크기 ---
V_DATE = "2026-07-01"    # ✏️ 가상 원장의 날짜
V_BANKS = 130            # ✏️ 은행 수            (실데이터 130)
V_CORE = 15              # ✏️ 핵심(Core) 은행 수 (실데이터 15 = Bank_000~014)
V_TX = 33000             # ✏️ 결제 건수          (실데이터 33,343)
V_OUTAGE = ("13:30", 40)  # ✏️ 장애 (시작시각, 분). None 이면 장애 없음.
#                             장애 동안 결제가 멈췄다가 복구 직후 밀린 물량이 쏟아진다.

# --- QUBO 시나리오 조립 규칙 ---
QUBIT_CAP = 16           # ✏️ 전수검증 상한. qsettle_common.all_energies(cap=16) 과 맞춤
QUBIT_CAP_TOY = 22       # ✏️ 토이 전용(전수검증 생략) 큰 시나리오의 상한
MAX_AMT = 5              # ✏️ 양자화 후 금액 최댓값 (토이가 쓰는 1~5 스케일)
WINDOW_MIN = 2           # ✏️ 매칭 사이클 큐 창 길이(분). LSM 논문의 2분 규칙.
WINDOW_ESCALATE = (1, 5, 30)  # ✏️ 후보를 못 찾으면 창을 이 배수로 늘려가며 재시도
L_MAX = 6                # ✏️ 은행 1곳의 유동성 상한(양자화 단위). 크면 슬랙 큐빗이 늘어난다.

# --- 어느 원장에서 시나리오를 뽑을지 ---
SOURCE = "virtual"       # ✏️ "virtual" = 방금 만든 가상 원장 / "real" = 원본 CSV
OWN_MULT = 1.0           # ✏️ 은행 자기자금 = 일중 유동성 요구량 × 이 값
#                             1.0 = 하루를 딱 버틸 만큼 / 0.8 = 20% 부족한 시장

print(f"시드 {SEED} | 가상원장 은행 {V_BANKS}(core {V_CORE}) 결제 {V_TX:,}건 "
      f"| 큐빗상한 {QUBIT_CAP} | 창 {WINDOW_MIN}분 | 출처 {SOURCE}")

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 3. 공통 import
# ══════════════════════════════════════════════════════════════════════════════
import itertools
import json
import math
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 30)

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 4. 기존 qsettle_* 코드 연결  (이걸 먼저 해야 벌점 보정에 build_qubo 를 쓴다)
# ══════════════════════════════════════════════════════════════════════════════
# Colab(리눅스)에서 생기는 함정 2가지를 여기서 미리 막는다.
#   1) qsettle_common.py 는 open("qsettle_toy.py") 를 '소문자'로 연다.
#      실제 파일명은 qsettle_Toy.py 다. 윈도우는 통과하지만 리눅스는 파일을 못 찾는다.
#      -> 소문자 사본을 만들어 둔다.
#   2) qsettle_Toy.py 가 matplotlib.pyplot 을 import 한다 -> Agg 백엔드로 창 없이 돌린다.

def setup_workdir():
    os.makedirs(WORK_DIR, exist_ok=True)
    for fn in os.listdir(CODE_DIR):
        if fn.endswith(".py") and fn != os.path.basename(__file__ if "__file__" in dir() else ""):
            shutil.copy(os.path.join(CODE_DIR, fn), os.path.join(WORK_DIR, fn))
    src = os.path.join(WORK_DIR, "qsettle_Toy.py")
    dst = os.path.join(WORK_DIR, "qsettle_toy.py")
    if os.path.exists(src):
        try:
            shutil.copy(src, dst)                   # ← 대소문자 함정 해결 (리눅스용)
        except shutil.SameFileError:
            pass                                    # 윈도우는 대소문자를 구분하지 않는다
    os.chdir(WORK_DIR)                              # qsettle_common 이 상대경로로 toy를 연다
    if WORK_DIR not in sys.path:
        sys.path.insert(0, WORK_DIR)
    import matplotlib
    matplotlib.use("Agg")


setup_workdir()
import qsettle_common as C                          # noqa: E402  (settle/build_qubo/... 보유)
import qsettle_pasqal_method_new as PAS             # noqa: E402

print("연결 완료:", [f for f in sorted(os.listdir(WORK_DIR)) if f.endswith(".py")])
print("작업 폴더:", os.getcwd())

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 5. 실데이터 적재 + 프로파일 추출  (= "데이터를 파악한다")
# ══════════════════════════════════════════════════════════════════════════════
# 프로파일에 담는 것 (가상 데이터를 만들 때 그대로 재현할 항목):
#   (a) 은행 수 / 핵심 은행 / 핵심 은행의 거래 점유율
#   (b) 은행별 송·수신 빈도의 '순위별 비중' 곡선        <- 허브-주변부 구조
#   (c) 거래쌍(누구와 거래하는가) 수와 양방향 비율      <- 상쇄/넷팅의 씨앗 ★
#   (d) 금액 분포 (실분위수 격자 + 로그정규·파레토 근사)
#   (e) 하루 중 시간대별 결제 강도 (30분 단위)
#
# (c)가 특히 중요하다. LSM(=우리 문제)의 이득은 '서로 상쇄되는 결제'에서만 나온다.
# 실데이터는 은행 130개 중 실제 거래쌍이 1,879개뿐이다(가능한 16,770개의 11%).
# 즉 아무나 아무에게 보내지 않는다. 이 희소성을 재현하지 못하면
# 가상 원장에서 뽑은 시나리오는 현실보다 훨씬 쉬운(=상쇄가 흔한) 문제가 된다.

def load_ledger(path):
    """RTGS 결제 원장 CSV 적재. 컬럼: Tx_ID,Time,Sender,Receiver,Amount_KRW,Is_Core_*"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"])
    df["Amount_KRW"] = df["Amount_KRW"].astype(float)
    return df.sort_values("Time").reset_index(drop=True)


def fit_profile(df):
    """원장 하나에서 '같은 모양의 원장을 다시 만들 수 있을 만큼'의 통계를 뽑는다."""
    banks = sorted(set(df["Sender"]) | set(df["Receiver"]))
    core = sorted(set(df.loc[df["Is_Core_Sender"] == "Y", "Sender"]) |
                  set(df.loc[df["Is_Core_Receiver"] == "Y", "Receiver"]))

    # (b) 순위별 비중 곡선 (은행 수가 달라져도 늘려/줄여 쓸 수 있게 순위 기준으로 저장)
    send_cnt = df["Sender"].value_counts().reindex(banks, fill_value=0).to_numpy(float)
    recv_cnt = df["Receiver"].value_counts().reindex(banks, fill_value=0).to_numpy(float)
    send_shape = np.sort(send_cnt)[::-1] / send_cnt.sum()
    recv_shape = np.sort(recv_cnt)[::-1] / recv_cnt.sum()

    # (c) 거래쌍
    pairs = set(zip(df["Sender"], df["Receiver"]))
    recip = sum(1 for (a, b) in pairs if (b, a) in pairs) / max(1, len(pairs))
    pair_cnt = df.groupby(["Sender", "Receiver"]).size().to_numpy(float)

    # (d) 금액: 꼬리를 촘촘히 본 분위수 격자 (역변환 샘플링용) + 파라미터 근사(보고용)
    amt = df["Amount_KRW"].to_numpy(float)
    qgrid = np.unique(np.concatenate([np.linspace(0.0, 0.99, 496),
                                      1.0 - np.geomspace(1e-2, 1e-5, 60), [1.0]]))
    qvals = np.quantile(amt, qgrid)
    body = amt[amt < 1e11]
    tail = amt[amt >= 1e11]
    tail_alpha = (len(tail) / np.sum(np.log(tail / 1e11))) if len(tail) else np.nan

    # (e) 30분 단위 강도
    t = df["Time"]
    day0 = t.dt.normalize().iloc[0]
    mins = ((t - day0).dt.total_seconds() // 60).astype(int)
    bins = np.arange(mins.min() // 30 * 30, mins.max() + 30, 30)
    hist, _ = np.histogram(mins, bins=bins)

    return dict(
        n_banks=len(banks), banks=banks, core=core, n_core=len(core),
        core_send_share=float(df["Sender"].isin(core).mean()),
        core_value_share=float(df.loc[df["Sender"].isin(core), "Amount_KRW"].sum()
                               / df["Amount_KRW"].sum()),
        send_shape=send_shape, recv_shape=recv_shape,
        n_pairs=len(pairs), recip_frac=float(recip),
        pair_conc=float(np.sort(pair_cnt)[::-1][:int(len(pair_cnt) * .1)].sum() / pair_cnt.sum()),
        amt_q=(qgrid, qvals), amt_floor=float(amt.min()), amt_cap=float(amt.max()),
        amt_log_mu=float(np.log(body).mean()), amt_log_sd=float(np.log(body).std()),
        tail_frac=float(len(tail) / len(amt)), tail_xm=1e11, tail_alpha=float(tail_alpha),
        intensity=hist / hist.sum(), bin_start_min=int(bins[0]), bin_width_min=30,
        n_tx=len(df), tot_value=float(amt.sum()),
    )


def describe_profile(p):
    _, qv = p["amt_q"]
    print("=" * 78)
    print("실데이터 프로파일 (가상 데이터가 따라가야 할 목표치)")
    print("=" * 78)
    print(f"  은행 {p['n_banks']}개 (핵심 {p['n_core']}개: {p['core'][0]}~{p['core'][-1]})")
    print(f"  결제 {p['n_tx']:,}건, 총액 {p['tot_value']/1e12:,.0f}조원")
    print(f"  거래쌍 {p['n_pairs']:,}개 "
          f"(가능한 {p['n_banks']*(p['n_banks']-1):,}개의 "
          f"{p['n_pairs']/(p['n_banks']*(p['n_banks']-1))*100:.0f}% = 희소)")
    print(f"  양방향 거래쌍 비율 {p['recip_frac']*100:.0f}%  <- 넷팅(상쇄) 가능성의 씨앗 ★")
    print(f"  핵심은행 송금 점유율 {p['core_send_share']*100:.1f}% "
          f"(금액 {p['core_value_share']*100:.1f}%)")
    print(f"  금액: 최소 {p['amt_floor']/1e8:,.0f}억 / 중앙 {np.interp(0.5, *p['amt_q'])/1e8:,.0f}억"
          f" / 상위1% {np.interp(0.99, *p['amt_q'])/1e8:,.0f}억 / 최대 {p['amt_cap']/1e8:,.0f}억")
    print(f"        본체 로그정규(mu={p['amt_log_mu']:.2f}, sd={p['amt_log_sd']:.2f}) + "
          f"꼬리 {p['tail_frac']*100:.1f}% 파레토(alpha={p['tail_alpha']:.2f})")
    peak = int(np.argmax(p["intensity"])) * 30 + p["bin_start_min"]
    print(f"  시간대: {p['bin_start_min']//60:02d}시 개장, 피크 {peak//60:02d}:{peak%60:02d}, "
          f"30분 구간 {len(p['intensity'])}개")
    print("  [읽는 법] 아래 가상 원장은 이 표를 목표로 만들고, CELL 7에서 숫자로 대조한다.")


REAL = load_ledger(DATA_CSV)
PROFILE = fit_profile(REAL)
describe_profile(PROFILE)

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 6. 가상 RTGS 원장 생성기  (= "코드에 맞는 가상 데이터를 만든다" 1단계)
# ══════════════════════════════════════════════════════════════════════════════
# 만드는 방식(초등 버전):
#   1단계 거래망 먼저 만든다. 은행마다 '자주 쓰는 거래 상대'만 몇 곳 정해 준다.
#         실데이터의 거래쌍 개수(1,879)와 양방향 비율(25%)을 목표로 맞춘다.
#   2단계 그 거래망 위에서만 결제를 뿌린다. 굵은 선일수록 결제가 자주 일어난다.
#   3단계 시각은 시간대별 강도에서 뽑고, 장애가 있으면 그 시간 물량을 복구 직후로 민다.
#   4단계 금액은 실데이터 분위수에서 역변환 샘플링 (로그 공간 보간 = 꼬리까지 그대로).

def _amount_sampler(prof, rng, mode="empirical"):
    qgrid, qvals = prof["amt_q"]
    logv = np.log(qvals)

    def sample(n):
        if mode == "empirical":
            u = rng.random(n)
            a = np.exp(np.interp(u, qgrid, logv) + rng.normal(0, 0.02, n))
            return np.clip(a, prof["amt_floor"], prof["amt_cap"])
        # 파라미터 근사판 (보고서에 수식으로 쓰고 싶을 때)
        u = rng.random(n)
        body = np.exp(rng.normal(prof["amt_log_mu"], prof["amt_log_sd"], n))
        tail = prof["tail_xm"] * (1 - rng.random(n)) ** (-1 / prof["tail_alpha"])
        return np.clip(np.where(u < prof["tail_frac"], tail, body),
                       prof["amt_floor"], prof["amt_cap"])
    return sample


def _rank_weights(shape, n_banks, n_core, rng):
    """'순위별 비중' 곡선을 은행 수에 맞게 늘리고, 상위 순위를 핵심 은행에 배정한다."""
    w = np.interp(np.linspace(0, 1, n_banks), np.linspace(0, 1, len(shape)), shape)
    w = np.maximum(w, 1e-9)
    out = np.empty(n_banks)
    out[:n_core] = w[:n_core]                       # 핵심 은행 = 활동량 상위
    rest = w[n_core:].copy()
    rng.shuffle(rest)                               # 나머지는 번호와 활동량의 상관을 끊는다
    out[n_core:] = rest
    return out / out.sum()


def build_network(n_banks, n_pairs, recip_frac, w_send, w_recv, rng):
    """거래망(방향 있는 거래쌍 집합)을 만든다. 실데이터의 희소성과 양방향 비율을 목표로."""
    edges = set()
    guard = 0
    while len(edges) < n_pairs and guard < n_pairs * 200:
        guard += 1
        s = rng.choice(n_banks, p=w_send)
        r = rng.choice(n_banks, p=w_recv)
        if s != r:
            edges.add((int(s), int(r)))
    # 모든 은행이 보내고 받을 곳을 최소 하나씩은 갖게 한다 (고립 은행 방지)
    have_out = {a for a, _ in edges}
    have_in = {b for _, b in edges}
    for i in range(n_banks):
        if i not in have_out:
            j = int(rng.choice(n_banks, p=w_recv))
            edges.add((i, j if j != i else (i + 1) % n_banks))
        if i not in have_in:
            j = int(rng.choice(n_banks, p=w_send))
            edges.add((j if j != i else (i + 1) % n_banks, i))
    edges = list(edges)
    # 양방향 비율 맞추기: 역방향이 없는 쌍 일부에 역방향을 깔아 준다
    eset = set(edges)
    have = sum(1 for (a, b) in eset if (b, a) in eset)
    want = int(recip_frac * len(eset))
    order = rng.permutation(len(edges))
    for k in order:
        if have >= want:
            break
        a, b = edges[k]
        if (b, a) not in eset:
            eset.add((b, a))
            have += 2
    return sorted(eset)


def synth_ledger(prof, n_banks=130, n_core=15, n_tx=33000, date="2026-07-01",
                 seed=0, outage=None, amount_mode="empirical", verbose=True):
    """가상 RTGS 원장 한 장(하루치). 반환 컬럼은 실데이터 CSV와 동일."""
    rng = np.random.default_rng(seed)
    names = [f"Bank_{i:03d}" for i in range(n_banks)]
    core = set(names[:n_core])

    w_send = _rank_weights(prof["send_shape"], n_banks, n_core, rng)
    w_recv = _rank_weights(prof["recv_shape"], n_banks, n_core, rng)

    # --- 1단계: 거래망 ---
    n_pairs = int(round(prof["n_pairs"] * n_banks / prof["n_banks"]))
    edges = build_network(n_banks, n_pairs, prof["recip_frac"], w_send, w_recv, rng)
    if verbose:
        rc = sum(1 for e in edges if (e[1], e[0]) in set(edges)) / len(edges)
        print(f"  [거래망] 쌍 {len(edges):,}개, 양방향 비율 {rc*100:.0f}% "
              f"(목표 {prof['recip_frac']*100:.0f}%)")

    # --- 2단계: 거래망 위에 결제 뿌리기 ---
    # ★ 두 단계로 나눠 뽑는다: 먼저 '보내는 은행'을 w_send 로, 그다음 그 은행의
    #   거래 상대 중에서만 고른다. 거래쌍 가중치로 한 번에 뽑으면 허브가 w_send^2
    #   만큼 뽑혀 핵심은행 비중이 과장된다 (첫 시도에서 36% -> 61%로 튀었다).
    out_of = defaultdict(list)
    for a, b in edges:
        out_of[a].append(b)
    w = w_send * np.array([1.0 if out_of[i] else 0.0 for i in range(n_banks)])
    w = w / w.sum()
    counts = rng.multinomial(n_tx, w)
    s_list, r_list = [], []
    for i in range(n_banks):
        c = int(counts[i])
        if c == 0:
            continue
        rs = np.array(out_of[i])
        p = w_recv[rs]
        p = p / p.sum()
        s_list.append(np.full(c, i))
        r_list.append(rng.choice(rs, size=c, p=p))
    senders = np.concatenate(s_list)
    receivers = np.concatenate(r_list)
    perm = rng.permutation(n_tx)          # 은행 순서로 뭉친 걸 섞는다 (시각과 무관하게)
    senders, receivers = senders[perm], receivers[perm]

    # --- 3단계: 시각 ---
    inten = prof["intensity"]
    bstart = prof["bin_start_min"]
    minute = bstart + rng.choice(len(inten), size=n_tx, p=inten) * 30 + rng.random(n_tx) * 30
    if outage:
        hh, mm = map(int, outage[0].split(":"))
        o0, o1 = hh * 60 + mm, hh * 60 + mm + outage[1]
        hit = (minute >= o0) & (minute < o1)
        n_hit = int(hit.sum())
        if n_hit:
            # 복구 직후로 몰아 넣는다 (평균 10분 뒤 = 밀린 물량이 한꺼번에 쏟아지는 모양)
            minute[hit] = o1 + rng.exponential(10.0, n_hit)
        if verbose:
            print(f"  [장애] {outage[0]}부터 {outage[1]}분 정지 -> {n_hit:,}건이 복구 직후로 밀림")
    minute = np.clip(minute, bstart, bstart + len(inten) * 30 - 0.001)
    minute.sort()

    # --- 4단계: 금액 ---
    amounts = _amount_sampler(prof, rng, amount_mode)(n_tx)

    day = pd.Timestamp(date)
    df = pd.DataFrame({
        "Tx_ID": [f"TX{day.strftime('%y%m%d')}{i:06d}" for i in range(n_tx)],
        "Time": (day + pd.to_timedelta(minute, unit="min")).floor("s"),
        "Sender": [names[i] for i in senders],
        "Receiver": [names[i] for i in receivers],
        "Amount_KRW": np.round(amounts, 1),
    })
    df["Is_Core_Sender"] = np.where(df["Sender"].isin(core), "Y", "N")
    df["Is_Core_Receiver"] = np.where(df["Receiver"].isin(core), "Y", "N")
    return df.sort_values("Time").reset_index(drop=True)


VIRTUAL = synth_ledger(PROFILE, n_banks=V_BANKS, n_core=V_CORE, n_tx=V_TX,
                       date=V_DATE, seed=SEED, outage=V_OUTAGE)
print(f"가상 원장 생성 완료: {len(VIRTUAL):,}건, "
      f"{VIRTUAL['Time'].min()} ~ {VIRTUAL['Time'].max()}")
print(VIRTUAL.head(5).to_string(index=False))

_vpath = os.path.join(OUT_DIR, f"virtual_ledger_{V_DATE}_seed{SEED}.csv")
VIRTUAL.to_csv(_vpath, index=False, encoding="utf-8-sig")
print("저장:", _vpath)

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 7. 일중 유동성 요구량 + 실데이터 vs 가상데이터 대조표
# ══════════════════════════════════════════════════════════════════════════════
#   "A settlement bank's intraday liquidity requirement on any given day is the
#    value by which its sent payments most exceed its received payments during
#    that day."  (BoE QB 2014 Q2, p.182)  = 하루 중 최대 순차변 포지션
#
# 이 값을 은행별 '자기 자금(own funds)'의 기준으로 삼는다.
#   own_funds = 최대 순차변 × OWN_MULT
#   available(t) = own_funds + (t 이전까지 받은 - 보낸)     <- 시나리오 유동성의 출발점

def liquidity_requirements(df):
    """은행별 (일중 유동성 요구량, 총송금, 총수취)."""
    ev = pd.concat([
        df[["Time", "Sender", "Amount_KRW"]].rename(columns={"Sender": "bank"})
          .assign(delta=lambda d: -d["Amount_KRW"]),
        df[["Time", "Receiver", "Amount_KRW"]].rename(columns={"Receiver": "bank"})
          .assign(delta=lambda d: d["Amount_KRW"]),
    ]).sort_values("Time")
    ev["cum"] = ev.groupby("bank")["delta"].cumsum()
    need = (-ev.groupby("bank")["cum"].min()).clip(lower=0)
    res = pd.DataFrame({"need": need,
                        "sent": df.groupby("Sender")["Amount_KRW"].sum(),
                        "recv": df.groupby("Receiver")["Amount_KRW"].sum()}).fillna(0.0)
    res["need_ratio"] = res["need"] / res["sent"].replace(0, np.nan)
    return res


def ledger_stats(df):
    amt = df["Amount_KRW"].to_numpy(float)
    pairs = set(zip(df["Sender"], df["Receiver"]))
    recip = sum(1 for (a, b) in pairs if (b, a) in pairs) / max(1, len(pairs))
    sc = df["Sender"].value_counts()
    t = df["Time"]
    d0 = t.dt.normalize().iloc[0]
    need = liquidity_requirements(df)["need"].sum()
    return {
        "결제건수": len(df),
        "총액(조원)": amt.sum() / 1e12,
        "금액 중앙(억)": np.median(amt) / 1e8,
        "금액 상위1%(억)": np.quantile(amt, 0.99) / 1e8,
        "금액 최대(억)": amt.max() / 1e8,
        "거래쌍 수": len(pairs),
        "양방향쌍 비율": recip,
        "핵심은행 송금비중": df["Is_Core_Sender"].eq("Y").mean(),
        "최다송금 은행건수": int(sc.iloc[0]),
        "최소송금 은행건수": int(sc.iloc[-1]),
        "12시까지 금액비중": df.loc[t < d0 + pd.Timedelta(hours=12), "Amount_KRW"].sum() / amt.sum(),
        "15시까지 금액비중": df.loc[t < d0 + pd.Timedelta(hours=15), "Amount_KRW"].sum() / amt.sum(),
        "2분창 평균건수": df.set_index("Time")["Amount_KRW"].resample("2min").count().mean(),
        "유동성요구/결제액": need / amt.sum(),
    }


_cmp = pd.DataFrame({"실데이터": ledger_stats(REAL), "가상데이터": ledger_stats(VIRTUAL)})
_cmp["오차%"] = (_cmp["가상데이터"] / _cmp["실데이터"] - 1) * 100
print("=" * 78)
print("품질 검사: 실데이터 vs 가상데이터")
print("=" * 78)
print(_cmp.to_string(float_format=lambda v: f"{v:,.3f}"))
print("  [읽는 법] 금액 분위수·거래쌍·양방향 비율·시간대 비중이 맞으면 같은 시장이다.")
print("           장애를 넣으면 '15시까지 금액비중'은 일부러 달라진다 (정상).")

LEDGER = VIRTUAL if SOURCE == "virtual" else REAL
LIQ = liquidity_requirements(LEDGER)
OWN_FUNDS = LIQ["need"] * OWN_MULT
print("-" * 78)
print(f"일중 유동성 요구량 (출처 원장: {SOURCE}, own_mult={OWN_MULT})")
print(f"  전체 결제액 {LEDGER['Amount_KRW'].sum()/1e12:,.0f}조원 / "
      f"전체 요구량 {LIQ['need'].sum()/1e12:,.0f}조원 "
      f"({LIQ['need'].sum()/LEDGER['Amount_KRW'].sum()*100:.1f}%)")
print(f"  (참고) CHAPS 실측 212억£ / 2,800억£ = 7.6%  [BoE QB 2014 Q2]")
print(f"  은행별 요구량/송금액 중앙값 {LIQ['need_ratio'].median()*100:.1f}%")
print("  [읽는 법] 이 요구량을 20% 줄인 것이 LSM의 성과였다. 우리 QUBO는 그 상쇄 조합을")
print("           최적으로 고르는 문제다. 값이 CHAPS보다 크면 원장이 그만큼 덜 상쇄적인 것.")

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 8. 창 자르기 + 후보 은행집합 찾기 (순환/상쇄가 있는 곳만)
# ══════════════════════════════════════════════════════════════════════════════
# 아무 데나 자르면 안 된다. 은행 130곳 중 아무 3곳을 골라 2분을 자르면
# 그 안에 결제가 0~1건이거나, 있어도 한 방향뿐이라 넷팅 이득이 0이다.
# 그래서 "짧은 창 안에서 서로 주고받은 흔적(2-순환/3-순환)"이 있는 집합만 고른다.
# 이것이 LSM 알고리즘이 큐에서 찾는 'offsetting group' 그 자체다.

def slice_window(df, t0, minutes):
    return df[(df["Time"] >= t0) & (df["Time"] < t0 + pd.Timedelta(minutes=minutes))]


def find_candidate_sets(df_win, n_banks_want=3, min_pay=3, top_active=45, limit=60):
    """창 안에서 순환 구조를 가진 은행 집합 후보를 찾는다 (2~4개)."""
    if df_win.empty:
        return []
    act = pd.concat([df_win["Sender"], df_win["Receiver"]]).value_counts()
    hot = set(act.index[:top_active])
    sub = df_win[df_win["Sender"].isin(hot) & df_win["Receiver"].isin(hot)]
    if sub.empty:
        return []
    edges = set(zip(sub["Sender"], sub["Receiver"]))
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)

    # ★ 아래 순회는 전부 sorted() 로 감싼다. 집합/딕셔너리를 그냥 돌면 파이썬의
    #   문자열 해시 무작위화 때문에 프로세스마다 후보 순서가 달라지고,
    #   점수가 동률일 때 채택되는 시나리오가 바뀐다 (같은 시드인데 결과가 달라진다).
    cands = []
    if n_banks_want == 2:
        cands = [(a, b) for a, b in sorted(edges) if a < b and (b, a) in edges]
    else:
        tri = []
        for a in sorted(adj):
            for b in sorted(adj[a]):
                for c in sorted(adj.get(b, ())):
                    if c != a and a in adj.get(c, ()):
                        tri.append(tuple(sorted((a, b, c))))
        tri = list(dict.fromkeys(tri))
        if n_banks_want == 3:
            cands = tri
        else:   # 4개: 3-순환에 가장 많이 얽힌 이웃 하나를 붙인다 (장애복구용 큰 문제)
            for s in tri[:80]:
                near = pd.concat([sub.loc[sub["Receiver"].isin(s), "Sender"],
                                  sub.loc[sub["Sender"].isin(s), "Receiver"]]).value_counts()
                for nb in near.index:
                    if nb not in s:
                        cands.append(tuple(sorted(s + (nb,))))
                        break

    out = []
    for s in dict.fromkeys(cands):
        m = df_win["Sender"].isin(s) & df_win["Receiver"].isin(s)
        k = int(m.sum())
        if k >= min_pay:
            out.append(dict(banks=list(s), n_pay=k))
    out.sort(key=lambda d: (-d["n_pay"], d["banks"]))     # 동률도 결정적으로
    return out[:limit]


def busiest_window_start(df, minutes, after=None):
    """건수가 가장 많은 창의 시작 시각 (장애 복구 직후 찾기용)."""
    s = df.set_index("Time")["Amount_KRW"].resample(f"{minutes}min").count()
    if after is not None:
        s = s[s.index >= after]
    return s.idxmax()


_AVAIL_CACHE = {}


def available_at(df, t0, own_funds):
    """시각 t0 의 은행별 가용 잔고 = 자기자금 + (그때까지 받은 - 보낸). 캐시함."""
    key = str(t0)
    if key not in _AVAIL_CACHE:
        pre = df[df["Time"] < t0]
        net = (pre.groupby("Receiver")["Amount_KRW"].sum()
               .subtract(pre.groupby("Sender")["Amount_KRW"].sum(), fill_value=0.0))
        _AVAIL_CACHE[key] = own_funds.add(net, fill_value=0.0).clip(lower=0.0)
    return _AVAIL_CACHE[key]


# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 9. 시나리오 조립: 금액 양자화 + 유동성 배정 + 큐빗 예산
# ══════════════════════════════════════════════════════════════════════════════
# 세 가지를 동시에 만족시켜야 한다.
#   (1) 큐빗 예산   : 결제수 + 은행별 ceil(log2(최대잔고+1)) <= 상한
#   (2) 데이터 충실 : 금액 비율과 은행 간 유동성 격차가 원장에서 나와야 한다
#   (3) 문제의 재미 : 전부 처리는 막히고 묶으면 뚫려야 벌점·QUBO 실험이 의미를 갖는다
#
# 유동성 배정 원칙 = "상대 구조는 데이터, 절대 수준은 실험 설계".
#   상대: available(창 시작 시각)의 은행 간 비율을 그대로 쓴다 (가장 큰 은행 = 1.0)
#   절대: scale s 를 0..L_MAX 로 훑어 원하는 국면을 만든다
#         (s = "이번 매칭 사이클에 이 창구로 배정한 자금 수준")
# 이렇게 하면 "왜 A은행 유동성이 3인가?"에 데이터로 답할 수 있다.

def qubit_count(scn):
    """build_qubo() 와 완전히 같은 규칙으로 큐빗 수를 미리 계산."""
    pays, banks = scn["payments"], scn["banks"]
    mb = {b: scn["liquidity"][b] + sum(v for s, d, v in pays if d == b) for b in banks}
    sb = {b: max(1, math.ceil(math.log2(mb[b] + 1))) for b in banks}
    return len(pays) + sum(sb.values()), len(pays), sb


def _settle(scn, bits):
    """qsettle_Toy.settle 과 동일 (노트북만으로도 검증 가능하게 복제)."""
    bal = dict(scn["liquidity"])
    for x, (s, d, v) in zip(bits, scn["payments"]):
        if x:
            bal[s] -= v
            bal[d] += v
    return (all(v >= 0 for v in bal.values()),
            sum(x * p[2] for x, p in zip(bits, scn["payments"])), sum(bits))


def _brute(scn):
    n = len(scn["payments"])
    return [(bits,) + _settle(scn, bits)[1:]
            for bits in itertools.product([0, 1], repeat=n) if _settle(scn, bits)[0]]


def choose_unit(amts, max_amt):
    """양자화 단위: 창 안 상위 85% 금액이 max_amt 가 되게 잡는다.
       (최대값 기준으로 잡으면 꼬리 한 건 때문에 나머지가 전부 1이 된다)"""
    return max(float(np.quantile(amts, 0.85)) / max_amt, 1e6)


def make_payments(df_win, banks, max_amt, max_pay):
    """창 안 해당 은행들 사이의 결제를 큐 순서(FIFO)로 뽑아 정수 금액으로 양자화."""
    rows = df_win[df_win["Sender"].isin(banks) & df_win["Receiver"].isin(banks)] \
        .sort_values("Time").head(max_pay)
    if rows.empty:
        return None, None, None
    unit = choose_unit(rows["Amount_KRW"].to_numpy(float), max_amt)
    pays, src = [], []
    for _, r in rows.iterrows():
        v = int(np.clip(round(r["Amount_KRW"] / unit), 1, max_amt))
        pays.append((r["Sender"], r["Receiver"], v))
        src.append(dict(tx=r["Tx_ID"], krw=float(r["Amount_KRW"]), t=str(r["Time"]), q=v))
    return pays, src, unit


def make_scn(name, banks, pays, src, unit, rel, scale, t0, wmin):
    liq = {b: int(np.clip(round(rel[b] * scale), 0, L_MAX)) for b in banks}
    return dict(name=name, banks=list(banks), liquidity=liq, payments=list(pays),
                meta=dict(unit_krw=unit, unit_억=unit / 1e8, t0=str(t0), window_min=wmin,
                          scale=float(scale), rel={b: round(rel[b], 4) for b in banks},
                          src=list(src)))


def scan_regimes(df_win, banks, avail, t0, wmin, cap, max_pay, max_amt=MAX_AMT,
                 name="시나리오"):
    """같은 결제 목록 위에서 유동성만 바꿔 '평시'와 '유동성부족'을 함께 만든다.
       토이의 SCENARIO_NORMAL / SCENARIO_TIGHT 관계를 데이터로 재현하는 부분."""
    pays, src, unit = make_payments(df_win, banks, max_amt, max_pay)
    if pays is None or len(pays) < 3:
        return None

    a = {b: float(avail.get(b, 0.0)) / unit for b in banks}
    mx = max(a.values())
    rel = {b: (a[b] / mx if mx > 0 else 0.0) for b in banks}   # 상대 구조 = 데이터

    while len(pays) >= 3:
        found = {}
        for scale in np.linspace(L_MAX, 0.0, L_MAX * 8 + 1):    # 넉넉 -> 빠듯 순
            scn = make_scn(name, banks, pays, src, unit, rel, scale, t0, wmin)
            if qubit_count(scn)[0] > cap:
                continue
            n = len(pays)
            all_ok = _settle(scn, [1] * n)[0]
            ok = _brute(scn)
            solo_blocked = any(not _settle(scn, [1 if i == k else 0
                                                 for i in range(n)])[0] for k in range(n))
            netting = solo_blocked and len(ok) > 1              # 혼자선 막히는데 묶으면 산다
            if all_ok and netting:
                found["평시"] = scn                              # 계속 갱신 -> 가장 빠듯한 평시
            elif (not all_ok) and len(ok) > 1 and netting and "부족" not in found:
                found["부족"] = scn                              # 처음 = 가장 넉넉한 부족
        if found:
            for k, v in found.items():
                v["meta"]["regime"] = k
            found["_pays"] = pays
            return found
        # 어떤 유동성 수준에서도 큐빗이 안 맞으면 금액 작은 결제부터 하나 뺀다
        k = int(np.argmin([p[2] for p in pays]))
        pays.pop(k)
        src.pop(k)
    return None


# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 10. 검증 게이트 + 벌점 보정
# ══════════════════════════════════════════════════════════════════════════════
# 게이트 (전수탐색 정답지와 대조):
#   G1 큐빗 <= 상한            all_energies 로 전수검증이 가능해야 한다
#   G2 가용해 2개 이상          제약이 너무 세면 문제가 무너진다
#   G3 국면 일치               평시=전부처리 가능 / 부족=불가
#   G4 넷팅 이득 존재           단독으로는 막히는 결제가 묶으면 뚫린다  ★LSM 원리
#   G5 벌점 하한 존재           그 벌점 이상에서 QUBO 최적해 = 원문제 최적해
#
# G5가 중요한 이유: 토이의 기본 벌점 2.0 은 '금액 1~5, 유동성 1~3' 규모에 맞춘 값이다.
# 데이터에서 뽑은 시나리오는 규모가 달라서 같은 벌점을 쓰면 QUBO 최적해가 규칙을
# 위반해 버린다 (실제로 첫 시도에서 그렇게 나왔다). 그래서 시나리오마다 벌점을 계산해 둔다.
#
# ── 벌점 하한을 '스캔'이 아니라 '수식'으로 구한다 ──────────────────────────────
# build_qubo 의 슬랙은 은행 b마다 0 ~ 2^k-1 의 모든 정수를 표현할 수 있고,
# k = ceil(log2(최대잔고+1)) 이라 2^k-1 >= 어떤 x에서든 나올 수 있는 잔고다. 따라서
#   잔고 >= 0 이면 슬랙이 잔고를 정확히 맞춰 벌점항을 0으로 만들 수 있고,
#   잔고 <  0 이면 슬랙 최선이 0 이라 벌점항 = penalty × 잔고².
# 즉 슬랙을 최적화한 QUBO 에너지는 결제 조합 x만의 함수로 딱 떨어진다:
#   E(x) = (총 결제액 - 처리액) + penalty × Σ_b max(0, -잔고_b)²
# 그래서 2^n 만 돌면 되고 (2^큐빗 이 아니라), 벌점 하한도 부등식 한 줄로 나온다:
#   모든 위반 조합 x 에 대해  penalty > (처리액(x) - 최적처리액) / Σ_b 잔고_b²
# 이 항등식은 CELL 10 끝에서 all_energies 와 대조해 실제로 검증한다.

PENALTY_GRID = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0)


def _balances(scn, bits):
    bal = dict(scn["liquidity"])
    for x, (s, d, v) in zip(bits, scn["payments"]):
        if x:
            bal[s] -= v
            bal[d] += v
    return bal


def qubo_energy_exact(scn, penalty, bits, total=None):
    """슬랙을 최적으로 고른 상태의 QUBO 에너지 (위 주석의 E(x))."""
    if total is None:
        total = sum(p[2] for p in scn["payments"])
    bal = _balances(scn, bits)
    viol = sum(min(0.0, v) ** 2 for v in bal.values())
    return total - sum(x * p[2] for x, p in zip(bits, scn["payments"])) + penalty * viol


def penalty_bound(scn):
    """(엄밀한 하한, 권장값). 권장값은 하한을 넘는 가장 작은 표준 눈금."""
    n = len(scn["payments"])
    ok = _brute(scn)
    if not ok:
        return None, None
    best_val = max(r[1] for r in ok)
    lo = 0.0
    for bits in itertools.product([0, 1], repeat=n):
        bal = _balances(scn, bits)
        viol = sum(min(0, v) ** 2 for v in bal.values())
        if viol == 0:
            continue                                   # 가용해는 벌점과 무관
        val = sum(x * p[2] for x, p in zip(bits, scn["payments"]))
        lo = max(lo, (val - best_val) / viol)           # 이 값을 넘겨야 위반해가 진다
    rec = next((p for p in PENALTY_GRID if p > lo), math.ceil(lo) + 1.0)
    return lo, float(rec)


def energy_gap(scn, penalty):
    """최적과 차선의 에너지 격차 / 전체 폭. 벌점이 크면 이 비율이 줄어 양자가 불리해진다."""
    n = len(scn["payments"])
    total = sum(p[2] for p in scn["payments"])
    es = sorted(qubo_energy_exact(scn, penalty, bits, total)
                for bits in itertools.product([0, 1], repeat=n))
    span = es[-1] - es[0]
    gap = next((e - es[0] for e in es if e > es[0] + 1e-9), 0.0)
    return gap, span, (gap / span if span > 0 else 0.0)


def evaluate(scn, cap):
    tot, n, sb = qubit_count(scn)
    ok = _brute(scn)
    all_ok = _settle(scn, [1] * n)[0]
    solo = [_settle(scn, [1 if i == k else 0 for i in range(n)])[0] for k in range(n)]
    best_v = max(ok, key=lambda r: (r[1], r[2])) if ok else None
    best_c = max(ok, key=lambda r: (r[2], r[1])) if ok else None
    lo, pen = penalty_bound(scn)
    gap_ratio = energy_gap(scn, pen)[2] if pen else 0.0
    return dict(
        name=scn["name"], banks=len(scn["banks"]), pays=n, qubits=tot, slack=sb,
        feasible_cnt=len(ok), feasible_ratio=len(ok) / 2 ** n,
        all_settle=all_ok, netting=(not all(solo)) and len(ok) > 1,
        best_value=best_v[1] if best_v else 0, best_count=best_c[2] if best_c else 0,
        pareto_split=(best_v[0] != best_c[0]) if ok else False,
        penalty=pen, penalty_lo=lo, gap_ratio=gap_ratio,
        G1=tot <= cap, G2=len(ok) > 1,
        G3=(all_ok if scn["meta"].get("regime") == "평시" else not all_ok),
        G4=(not all(solo)) and len(ok) > 1, G5=pen is not None,
    )


def passes(rep):
    return all(rep[g] for g in ("G1", "G2", "G3", "G4", "G5"))


def score(rep):
    """합격품이 여러 개일 때 '실험에 좋은 순서'로 줄 세우는 점수.
       - 목표 충돌(금액최대 != 건수최대)이 있으면 파레토 실험이 살아난다
       - 가용해 비율이 극단(전부 가용/거의 불가)이 아니어야 벌점 실험이 의미 있다
       - 큐빗은 상한에 가까울수록 자원 추정에 쓸모 있다"""
    s = 0.0
    s += 3.0 if rep["pareto_split"] else 0.0
    s += 2.0 * (1.0 - abs(rep["feasible_ratio"] - 0.35) / 0.65)
    s += 0.15 * rep["qubits"]
    s += 0.5 * rep["pays"]
    s += 0.5 * rep["best_count"]          # 정답이 여러 건을 묶어 처리할수록 좋은 예제
    s -= 0.3 * (rep["penalty"] or 34.0) / 34.0
    return s


def verify_energy_formula(scn, penalty, cap=16):
    """위 해석식이 진짜 build_qubo/all_energies 와 같은 답을 주는지 대조한다.
       (반환) 최소에너지 일치 여부, 최적 결제조합 일치 여부"""
    Q, const, tot, n, _ = C.build_qubo(scn, penalty)
    if tot > cap:
        return None
    E = C.all_energies(Q, const, cap=cap)
    s = int(np.argmin(E))
    bits_qubo = C.bits_of(s, tot)[:n]
    total = sum(p[2] for p in scn["payments"])
    cand = [(qubo_energy_exact(scn, penalty, b, total), b)
            for b in itertools.product([0, 1], repeat=n)]
    e_min, bits_form = min(cand)
    # 동률 최적해가 있으면 비트열은 달라도 된다. 에너지가 같은지로 판정한다.
    e_of_qubo_bits = qubo_energy_exact(scn, penalty, bits_qubo, total)
    return dict(e_qubo=float(E.min()), e_formula=float(e_min),
                same_energy=abs(float(E.min()) - e_min) < 1e-6,
                same_bits=abs(e_of_qubo_bits - e_min) < 1e-6,
                tie=tuple(bits_qubo) != tuple(bits_form),
                bits_qubo=tuple(bits_qubo), bits_formula=tuple(bits_form))


def show_scenario(scn, cap=QUBIT_CAP):
    rep = evaluate(scn, cap)
    m = scn["meta"]
    print(f"\n[{scn['name']}]  창 {m['t0']} ({m['window_min']}분)  "
          f"1단위 = {m['unit_억']:,.0f}억원  유동성수준 s={m['scale']:.2f}")
    print(f"  은행 {scn['banks']}")
    print(f"  유동성 {scn['liquidity']}   (데이터상 상대비 {m['rel']})")
    for k, (s, d, v) in enumerate(scn["payments"]):
        src = m["src"][k]
        print(f"    p{k+1} {s}->{d} {v}단위   ← {src['krw']/1e8:,.0f}억원 "
              f"[{src['tx']} {src['t'][11:]}]")
    print(f"  큐빗 {rep['qubits']}개 (결제 {rep['pays']} + 슬랙 {rep['slack']}) | "
          f"가용해 {rep['feasible_cnt']}/{2**rep['pays']} ({rep['feasible_ratio']*100:.0f}%)")
    print(f"  벌점: 하한 {rep['penalty_lo']:.2f} 초과 필요 -> 권장 {rep['penalty']} "
          f"(그때 1등-2등 에너지 격차 {rep['gap_ratio']*100:.1f}% of 전체 폭)")
    chk = verify_energy_formula(scn, rep["penalty"])
    if chk is not None:
        print(f"  해석식 대조: build_qubo 최소에너지 {chk['e_qubo']:.2f} vs "
              f"해석식 {chk['e_formula']:.2f} -> "
              f"{'일치' if chk['same_energy'] and chk['same_bits'] else '★불일치'}"
              f"{' (동률 최적해 있음)' if chk['tie'] else ''}")
    print(f"  전부처리 {'가능' if rep['all_settle'] else '불가'} | "
          f"넷팅이득 {'있음' if rep['netting'] else '없음'} | "
          f"금액최대 {rep['best_value']}단위 / 건수최대 {rep['best_count']}건 | "
          f"목표충돌 {'있음' if rep['pareto_split'] else '없음'}")
    print(f"  게이트 G1큐빗{int(rep['G1'])} G2해{int(rep['G2'])} G3국면{int(rep['G3'])} "
          f"G4넷팅{int(rep['G4'])} G5벌점{int(rep['G5'])} => "
          f"{'통과' if passes(rep) else '★탈락'}")
    return rep


# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 11. 시나리오 탐색 실행 (초미니 / 평시 / 유동성부족 / 장애복구)
# ══════════════════════════════════════════════════════════════════════════════
# 창을 옮겨 가며 후보를 모으고, 게이트를 통과한 것 중 점수가 가장 높은 것을 채택한다.
# 첫 합격품을 그냥 쓰지 않는 이유: 합격이어도 '재미없는' 문제가 섞이기 때문.

def search(ledger, own_funds, want_regimes, n_banks_want, min_pay, max_pay, cap,
           name, t0=None, tries=25, keep=6, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    tmin, tmax = ledger["Time"].min(), ledger["Time"].max()
    span = (tmax - tmin).total_seconds() / 60
    starts = ([pd.Timestamp(t0)] if t0 is not None else []) + [
        tmin + pd.Timedelta(minutes=float(rng.random() * max(1, span - WINDOW_MIN)))
        for _ in range(tries)]

    pool = []
    for st in starts:
        for mult in WINDOW_ESCALATE:
            wmin = WINDOW_MIN * mult
            win = slice_window(ledger, st, wmin)
            avail = available_at(ledger, st, own_funds)
            for cand in find_candidate_sets(win, n_banks_want, min_pay):
                if len(cand["banks"]) != n_banks_want:
                    continue
                res = scan_regimes(win, cand["banks"], avail, st, wmin, cap,
                                   max_pay, MAX_AMT, name)
                if not res or any(r not in res for r in want_regimes):
                    continue
                reps = {r: evaluate(res[r], cap) for r in want_regimes}
                if not all(passes(v) for v in reps.values()):
                    continue
                pool.append((sum(score(v) for v in reps.values()) / len(reps),
                             {r: res[r] for r in want_regimes}, reps))
            if pool:
                break                      # 이 시작점에서 찾았으면 창을 더 늘리지 않는다
        if len(pool) >= keep:
            break
    if not pool:
        return None
    # 점수 동률이면 창 시각·은행 이름으로 갈라 항상 같은 것을 고른다
    pool.sort(key=lambda x: (-x[0], x[1][want_regimes[0]]["meta"]["t0"],
                             tuple(x[1][want_regimes[0]]["banks"])))
    if verbose:
        print(f"  후보 {len(pool)}개 중 점수 {pool[0][0]:.2f} 채택 "
              f"(창 {pool[0][1][want_regimes[0]]['meta']['t0']})")
    return pool[0][1]


print("=" * 78)
print("시나리오 탐색 (전수탐색으로 검증하며)")
print("=" * 78)
SCN = {}

# (1) 초미니: 은행 2곳 · 결제 3건. 하드웨어 스파이크용 최소 문제.
print("\n· 초미니 탐색...")
_r = search(LEDGER, OWN_FUNDS, ("부족",), 2, 3, 3, QUBIT_CAP, "초미니(데이터)",
            seed=SEED + 1)
SCN["초미니"] = _r["부족"] if _r else None

# (2)(3) 평시 & 유동성부족: 같은 창·같은 결제 목록 위에서 유동성만 다른 쌍.
print("\n· 평시 / 유동성부족 탐색 (같은 결제 목록 위의 쌍)...")
_r = search(LEDGER, OWN_FUNDS, ("평시", "부족"), 3, 4, 6, QUBIT_CAP, "데이터",
            seed=SEED + 2)
if _r:
    SCN["평시"] = _r["평시"]
    SCN["평시"]["name"] = "평시(데이터)"
    SCN["유동성부족"] = _r["부족"]
    SCN["유동성부족"]["name"] = "유동성부족(데이터)"
else:
    SCN["평시"] = SCN["유동성부족"] = None

# (4) 장애복구: 장애 뒤 가장 붐비는 창에서 은행 4곳 · 결제 최대 8건 (토이 전용 큰 문제)
print("\n· 장애복구 탐색...")
_after = None
if V_OUTAGE and SOURCE == "virtual":
    _hh, _mm = map(int, V_OUTAGE[0].split(":"))
    _after = pd.Timestamp(V_DATE) + pd.Timedelta(hours=_hh, minutes=_mm + V_OUTAGE[1])
_busy = busiest_window_start(LEDGER, WINDOW_MIN, after=_after)
print(f"  복구 직후 최대 혼잡 창: {_busy}")
_r = search(LEDGER, OWN_FUNDS, ("부족",), 4, 5, 8, QUBIT_CAP_TOY, "장애복구(데이터)",
            t0=_busy, seed=SEED + 4)
SCN["장애복구"] = _r["부족"] if _r else None

REPORTS = {}
for k, v in SCN.items():
    if v is None:
        print(f"\n[{k}] ★ 조건을 만족하는 창을 못 찾음 → CELL 2에서 WINDOW_MIN 을 늘리거나 "
              f"L_MAX / MAX_AMT 를 키워 보세요.")
    else:
        REPORTS[k] = show_scenario(v, QUBIT_CAP_TOY if k == "장애복구" else QUBIT_CAP)

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 12. 무작위 인스턴스 묶음 (통계용) - make_instance() 의 데이터판
# ══════════════════════════════════════════════════════════════════════════════
# 실험 결론을 시나리오 하나로 내면 안 된다. 같은 규칙으로 여러 개를 뽑아 분포로 본다.

def sample_instances(ledger, own_funds, k=6, n_banks=3, cap=QUBIT_CAP, seed=0):
    out, seen, rng = [], set(), np.random.default_rng(seed)
    for _ in range(k * 8):
        if len(out) >= k:
            break
        r = search(ledger, own_funds, ("부족",), n_banks, 4, 6, cap,
                   f"D{n_banks}-{len(out)+1}", tries=4, keep=1,
                   seed=int(rng.integers(1e9)), verbose=False)
        if not r:
            continue
        s = r["부족"]
        key = (tuple(s["banks"]), s["meta"]["t0"])
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


DATA_INSTANCES = sample_instances(LEDGER, OWN_FUNDS, k=6, n_banks=3,
                                  cap=QUBIT_CAP, seed=SEED + 9)
print(f"\n무작위 인스턴스 {len(DATA_INSTANCES)}개")
if DATA_INSTANCES:
    _rows = [evaluate(s, QUBIT_CAP) for s in DATA_INSTANCES]
    print(pd.DataFrame(_rows)[["name", "banks", "pays", "qubits", "feasible_cnt",
                               "best_value", "penalty", "netting", "pareto_split"]]
          .to_string(index=False))
    print("  [읽는 법] 같은 규칙으로 뽑아도 큐빗·가용해·권장벌점이 흩어진다.")
    print("           자원 추정은 이 분포로 말해야 한다. 한 점으로 말하면 과장이 된다.")

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 13. qsettle_data_scenarios.py 로 내보내기
# ══════════════════════════════════════════════════════════════════════════════
_VARNAME = {"초미니": "SCENARIO_D_MICRO", "평시": "SCENARIO_D_NORMAL",
            "유동성부족": "SCENARIO_D_TIGHT", "장애복구": "SCENARIO_D_SHOCK"}


def _lit(scn, varname, rep):
    m = scn["meta"]
    tot, n, sb = qubit_count(scn)
    L = ["# " + "-" * 74,
         f"# {scn['name']} | 창 {m['t0']} ({m['window_min']}분) "
         f"| 1단위 = {m['unit_억']:,.0f}억원",
         f"# 큐빗 {tot} (결제 {n} + 슬랙 {sb}) | 권장 벌점 {rep['penalty']} "
         f"| 가용해 {rep['feasible_cnt']}/{2**n}",
         f"# 유동성: available(창 시작)의 상대비 {m['rel']} × 수준 s={m['scale']:.2f}",
         f"{varname} = {{",
         f'    "name": "{scn["name"]}",',
         f'    "banks": {scn["banks"]},',
         f'    "liquidity": {scn["liquidity"]},',
         '    "payments": [']
    for k, (s, d, v) in enumerate(scn["payments"]):
        src = m["src"][k]
        L.append(f'        ("{s}", "{d}", {v}),'.ljust(46) +
                 f'# p{k+1}  {src["krw"]/1e8:,.0f}억원  {src["tx"]}')
    L += ["    ],", "}", ""]
    return "\n".join(L)


def export_scenarios(path):
    parts = [f'''"""
Q-Settle 데이터 유래 시나리오 (자동 생성 - 직접 고치지 말 것)
================================================================
생성기 : qsettle_datagen_colab.py  (SEED={SEED})
원장   : {SOURCE} | 은행 {LEDGER["Sender"].nunique()}개 | 결제 {len(LEDGER):,}건 |
         총액 {LEDGER["Amount_KRW"].sum()/1e12:,.0f}조원
검증   : 전수탐색으로 (G1)큐빗예산 (G2)가용해 (G3)국면 (G4)넷팅이득 (G5)벌점보정 통과
단위   : 시나리오마다 1단위가 몇 억원인지는 바로 위 주석에 적혀 있다
사용법 :
    import qsettle_pasqal_method_new as PAS
    from qsettle_data_scenarios import SCENARIO_D_TIGHT, RECOMMENDED_PENALTY
    PAS.experiment_flip(SCENARIO_D_TIGHT)
    PAS.experiment_coarsen(SCENARIO_D_TIGHT,
                           penalty=RECOMMENDED_PENALTY["SCENARIO_D_TIGHT"])
★ 벌점은 반드시 RECOMMENDED_PENALTY 를 쓸 것. 토이 기본값 2.0 은 이 규모에 안 맞는다.
================================================================
"""
''']
    pen = {}
    for k, var in _VARNAME.items():
        if SCN.get(k) is not None:
            parts.append(_lit(SCN[k], var, REPORTS[k]))
            pen[var] = REPORTS[k]["penalty"]
    parts.append("# 무작위 인스턴스 묶음 (통계용)")
    for i, s in enumerate(DATA_INSTANCES):
        rep = evaluate(s, QUBIT_CAP)
        parts.append(_lit(s, f"_D{i+1}", rep))
        pen[f"_D{i+1}"] = rep["penalty"]
    parts.append("DATA_INSTANCES = [" +
                 ", ".join(f"_D{i+1}" for i in range(len(DATA_INSTANCES))) + "]\n")
    parts.append("ALL_DATA_SCENARIOS = [" + ", ".join(
        v for k, v in _VARNAME.items() if SCN.get(k) is not None) +
        "] + DATA_INSTANCES\n")
    parts.append("# 시나리오별 권장 벌점 (QUBO 최적해 = 원문제 최적해가 되는 최소 벌점)\n"
                 "RECOMMENDED_PENALTY = " + json.dumps(pen, ensure_ascii=False, indent=4) + "\n")
    txt = "\n".join(parts)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


_spath = os.path.join(OUT_DIR, "qsettle_data_scenarios.py")
_txt = export_scenarios(_spath)
shutil.copy(_spath, os.path.join(WORK_DIR, "qsettle_data_scenarios.py"))
print("저장:", _spath)
print("-" * 78)
print(_txt[:2200])

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 14. 기존 코드로 실제 실험 돌리기 (호환성 최종 확인)
# ══════════════════════════════════════════════════════════════════════════════
# 여기서 예외 없이 표가 나오면, 생성한 시나리오는 기존 파이프라인과 100% 호환된다.

_runnable = [(k, s) for k, s in SCN.items()
             if s is not None and qubit_count(s)[0] <= QUBIT_CAP]

print("=" * 78)
print("원문제 정답지 대조 (qsettle_common.truth_of)")
print("=" * 78)
for k, s in SCN.items():
    if s is None:
        continue
    t = C.truth_of(s)
    print(f"  [{k:6s}] 큐빗 {qubit_count(s)[0]:2d} | 정답 금액 {t['value']}단위 "
          f"({t['count']}건) x={t['bits']} | 벌점 {REPORTS[k]['penalty']}")

print("\n" + "=" * 78)
print("실험1. 이름표 뒤집기 (Pasqal 벽 공략)")
print("=" * 78)
for k, s in _runnable:
    PAS.experiment_flip(s, penalty=REPORTS[k]["penalty"])

print("\n" + "=" * 78)
print("실험2. 결합 뭉개기 (Pasqal 벽 공략)")
print("=" * 78)
for k, s in _runnable:
    PAS.experiment_coarsen(s, penalty=REPORTS[k]["penalty"])

# %%
# ══════════════════════════════════════════════════════════════════════════════
# CELL 15. 마무리 - 산출물과 다음 단계
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 78)
print("산출물")
print("=" * 78)
for f in sorted(os.listdir(OUT_DIR)):
    p = os.path.join(OUT_DIR, f)
    if os.path.isfile(p):
        print(f"  {f:<48} {os.path.getsize(p)/1024:>9,.1f} KB")
print("""
  virtual_ledger_*.csv        실데이터와 같은 통계의 가상 RTGS 원장 (하루치, 원본과 동일 스키마)
  qsettle_data_scenarios.py   기존 qsettle_* 코드가 그대로 import 하는 시나리오 + 권장 벌점

다음 단계:
  1) qsettle_data_scenarios.py 를 code/ 폴더에 복사한다.
  2) qsettle_compare_new.py 의 scns 목록을 ALL_DATA_SCENARIOS 로 바꿔 돌린다.
  3) SEED 를 바꿔 원장을 여러 장 만들면 '한 점'이 아니라 '분포'로 말할 수 있다.
  4) V_OUTAGE / OWN_MULT 를 조절하면 스트레스 시장을 만들 수 있다
     (OWN_MULT=0.8 이면 은행 자기자금이 20% 부족한 시장).
""")
