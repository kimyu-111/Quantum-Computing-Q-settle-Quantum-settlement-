# QUANDELA_V3_SCRIPT
# quandela_v3.py — quandela_v3_full.ipynb 를 .py 로 추출한 것 (VS Code 실행용)
#
# 원본: 팀원 작성 노트북 v3 (COBYLA -> Powell 2단계)
# 추출 시 바꾼 것: 없음. 셀 순서 그대로, 마크다운은 주석으로.
#
# 실행 전 준비
#   1) 같은 폴더에 real_instances.py 가 있어야 한다 (REAL_INSTANCES 정의)
#   2) .env 파일에 QUANDELA_TOKEN=... 또는 환경변수로 설정
#   3) pip install perceval-quandela python-dotenv scipy numpy
#
# 실행
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\quandela_v3.py > .\quandela_log.txt 2>&1
#
# ★ PLATFORM = "sim:belenos" 이면 크레딧 0. 실기는 "qpu:belenos" 로 바꾼다.



# ==========================================================================
# # Quandela 실험 노트북 v3 — 전체 자동 실행
# 
# **Quantum Reframing Challenge 2026 · Quandela 파트**
# 
# **«모두 실행(Run All)»** 하면 아래가 순서대로 돌아간다.
# 셀 7~10만 원격(크레딧)을 쓰며, `PLATFORM = "sim:belenos"` 상태에서는 **크레딧 0**이다.
# 
# ## v3에서 바뀐 것 — COBYLA → Powell 2단계 최적화
# 
# | 설정 | 평균 | 최고 | 최저 | 표준편차 |
# |---|---|---|---|---|
# | COBYLA 단독 (v2) | 45.9% | 77.2% | 13.9% | 22.5% |
# | Powell 단독 | 58.8% | 82.2% | **7.3%** | 29.2% |
# | **COBYLA→Powell (v3)** | **63.0%** | **82.1%** | **30.7%** | **20.5%** |
# 
# COBYLA가 넓게 탐색해 좋은 골짜기를 찾고, Powell이 그 안에서 미세조정한다.
# **최저값이 13.9% → 30.7%로 올라 시드 운 의존이 크게 줄었다.**
# 
# ## 기각된 시도 (기록용)
# 
# | 시도 | 결과 |
# |---|---|
# | CVaR 목적함수 | 15%대 고착 — 값이 이산적이라 목적함수가 평평해짐 |
# | 워름스타트 | 43.3% → 3.3% — 어림법 해가 오답이라 그 근처에 고정됨 |
# | 입력 모드 최적화 | 생존율 불변 (0.000218 → 0.000217) |
# | t_out 가중 목적함수 | 회수율 77.5% → 24.1% 악화 |
# | 회로 깊이 축소 | 8층 미만은 표현력 부족 (1~2층 회수율 0%) |
# | 노이즈 인지 학습 | 평균 6.5%p 악화 |
# 
# ## 핵심 발견 (v2~v3)
# 
# - **maxiter 부족이 여덟 번째 측정 착시** — 파라미터 28개에 120은 초기 심플렉스도 못 넘김
# - **최빈값 = 최적해** — OFF에서 1위 확률 80.0%, 2위와 격차 75.9%p. 랜덤 각도는 실패
# - **Photon Recycling** — 샷당 207배지만 분포를 80개→23개로 압축(순위는 보존)
# - **k\* = 3광자** — 4광자 1/36, 5광자 1/166
# ==========================================================================


# ==========================================================================
# ## 0. 설정
# ==========================================================================

# ---- [셀 2] ----
import os, json, time
from itertools import product, combinations
from math import comb
import numpy as np
from scipy.optimize import minimize
import perceval as pcvl
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.environ["QUANDELA_TOKEN"]

PLATFORM  = "sim:belenos"     # ★ 실기 시 "qpu:belenos"
N_PHOTONS = 3                 # k* = 3
N_SEEDS   = 12                # 각도 선별 시드 수
N_SAMPLES = 20_000
MAXITER_FACTOR = 21

CREDIT_PER_SHOT = 0.000001
CREDITS  = 185
CLOCK_HZ = 4.94e6
T_TRANS  = 0.0577
SURVIVAL = {1: 0.0601, 2: 0.00353, 3: 0.00018}

# v2 기준선 (COBYLA 단독)
BASELINE_V2 = {"noiseless": 0.777, "sim_success": 0.7724,
               "top1_ratio": 0.800, "top1_gap": 0.759, "pp": 0.000218}

job_log = {}
print("perceval", pcvl.__version__, "| PLATFORM =", PLATFORM)


# ==========================================================================
# ## 1. 채점 함수
# ==========================================================================

# ---- [셀 4] ----
def payment_score(choice, scenario):
    banks, pays, liq = scenario["banks"], scenario["payments"], scenario["liquidity"]
    flow = {b: 0 for b in banks}
    for take, (src, dst, amt) in zip(choice, pays):
        if take:
            flow[src] += amt; flow[dst] -= amt
    settled = sum(amt for take, (_, _, amt) in zip(choice, pays) if take)
    violation = sum(max(0, flow[b] - liq[b]) for b in banks)
    return settled, violation


def solve_bruteforce(scenario):
    n = len(scenario["payments"])
    best_val, best_sets = -1, []
    for choice in product([0, 1], repeat=n):
        s, v = payment_score(choice, scenario)
        if v > 0: continue
        if s > best_val: best_val, best_sets = s, [choice]
        elif s == best_val: best_sets.append(choice)
    return best_val, best_sets, None


def best_at_k(scenario, k):
    """정확히 k건 처리 시 최적 조합 — 광자 k개 실험의 정답지."""
    pays = scenario["payments"]; n = len(pays)
    best_v, best = -1, []
    for idx in combinations(range(n), k):
        ch = tuple(1 if i in idx else 0 for i in range(n))
        s, v = payment_score(ch, scenario)
        if v > 0: continue
        if s > best_v: best_v, best = s, [ch]
        elif s == best_v: best.append(ch)
    return best_v, best

print("채점 함수 준비 완료")


# ==========================================================================
# ## 2. 광자 코어 — COBYLA → Powell 2단계
# 
# `maxiter`는 파라미터 수 × 21로 자동 계산 (8모드 → 28개 → 588).
# ==========================================================================

# ---- [셀 6] ----
def _build_interf(n_modes, angles=None):
    interf = pcvl.GenericInterferometer(
        n_modes, lambda i: pcvl.BS() // pcvl.PS(pcvl.P(f"phi_{i}")))
    if angles is not None:
        for p, v in zip(interf.get_parameters(), angles):
            p.set_value(v)
    return interf


def auto_maxiter(n_modes, factor=MAXITER_FACTOR):
    n_params = len(_build_interf(n_modes).get_parameters())
    return n_params * factor, n_params


def _probs_dist(interf, input_state, n_modes, noise=None):
    proc = pcvl.Processor("SLOS", noise=noise) if noise else pcvl.Processor("SLOS")
    proc.set_circuit(interf); proc.with_input(input_state)
    proc.min_detected_photons_filter(1)
    return proc.probs()["results"]


def train_angles(scenario, n_photons, seed=0, maxiter=None,
                 penalty=20, bunch_penalty=30, polish=True):
    """COBYLA로 탐색 → Powell로 미세조정 (v3 핵심)."""
    n_modes = len(scenario["payments"])
    interf = _build_interf(n_modes)
    params = interf.get_parameters()
    if maxiter is None:
        maxiter = len(params) * MAXITER_FACTOR
    input_state = pcvl.BasicState([1]*n_photons + [0]*(n_modes - n_photons))
    rng = np.random.default_rng(seed)

    def objective(x):
        for p, v in zip(params, x): p.set_value(v)
        dist = _probs_dist(interf, input_state, n_modes)
        total = sum(dist.values())
        if total == 0: return 0.0
        score = 0.0
        for state, prob in dist.items():
            occ = [state[i] for i in range(n_modes)]
            if sum(occ) != n_photons: continue
            if any(v > 1 for v in occ):
                score += prob * (-bunch_penalty); continue
            ch = tuple(1 if v >= 1 else 0 for v in occ)
            s, v = payment_score(ch, scenario)
            score += prob * (s - penalty * v)
        return -(score / total)

    x0 = rng.uniform(0, 2*np.pi, size=len(params))
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    if polish:
        res = minimize(objective, res.x, method="Powell",
                       options={"maxiter": maxiter // 2})
    return res.x


def measure_noiseless(scenario, n_photons, angles):
    """무손실 로컬 회수율 — 각도 선별용(무료)."""
    _, sets_k = best_at_k(scenario, n_photons)
    target = set(sets_k)
    n_modes = len(scenario["payments"])
    interf = _build_interf(n_modes, angles)
    dist = _probs_dist(interf,
        pcvl.BasicState([1]*n_photons + [0]*(n_modes-n_photons)), n_modes)
    total = sum(dist.values()); hit = 0.0
    for state, p in dist.items():
        occ = [state[i] for i in range(n_modes)]
        if sum(occ) != n_photons or any(v > 1 for v in occ): continue
        if tuple(1 if v >= 1 else 0 for v in occ) in target:
            hit += p
    return hit / total

mi, npar = auto_maxiter(8)
print(f"광자 코어 준비 완료 | 8모드 → 파라미터 {npar}개 → maxiter {mi} (+Powell {mi//2})")


# ==========================================================================
# ## 3. 원격 실행 (타임아웃 재시도 내장)
# 
# Cloud가 불안정하므로 **제출·폴링·회수 각각에 재시도**를 넣었다.
# `filter = n` 고정(일곱 번째 측정 착시 방지), job id는 즉시 파일 저장.
# ==========================================================================

# ---- [셀 8] ----
def run_remote(scenario, n_photons, angles, n_samples=N_SAMPLES,
               recycling=False, label="job", max_shots=200_000_000, retries=4):
    """제출 → 완료 대기 → 결과 회수. 각 단계 재시도."""
    n_modes = len(scenario["payments"])
    for att in range(retries):
        try:
            r = pcvl.RemoteProcessor(PLATFORM, TOKEN)
            r.set_circuit(_build_interf(n_modes, angles))
            r.with_input(pcvl.BasicState([1]*n_photons + [0]*(n_modes-n_photons)))
            r.min_detected_photons_filter(n_photons)         # ★ filter = n
            r.set_parameter("use_photon_recycling", recycling)
            s = pcvl.algorithm.Sampler(r, max_shots_per_call=max_shots)
            job = s.sample_count.execute_async(n_samples)
            job_log[label] = job.id
            with open("job_log.json", "w", encoding="utf-8") as f:
                json.dump(job_log, f, indent=2, ensure_ascii=False)
            print(f"    [{label}] {job.id}")
            time.sleep(15)
            while not job.is_complete:
                time.sleep(10)
            return job.get_results()
        except Exception as e:
            print(f"    실패 {att+1}/{retries}: {type(e).__name__} — 45초 후 재시도")
            time.sleep(45)
    print(f"    [{label}] 재시도 소진")
    return None


def analyze(res, scenario, n_photons):
    """회수율 + 최빈값 1위 분석 (threshold: 켜진 모드 수 = 검출 광자 수)."""
    if res is None: return None
    n_modes = len(scenario["payments"])
    _, sets_k = best_at_k(scenario, n_photons)
    tgt = set(sets_k)
    counts = res["results"]
    items, total_all = [], sum(counts.values())
    for st, c in counts.items():
        occ = [st[i] for i in range(n_modes)]
        if sum(1 for v in occ if v >= 1) != n_photons: continue
        items.append((tuple(1 if v >= 1 else 0 for v in occ), c))
    if not items:
        return {"total": total_all, "success": 0.0, "top1_hit": False,
                "top1_ratio": 0.0, "top1_gap": 0.0, "pp": res.get("physical_perf")}
    items.sort(key=lambda z: -z[1])
    tot = sum(c for _, c in items)
    hit = sum(c for ch, c in items if ch in tgt)
    top1, c1 = items[0]
    c2 = items[1][1] if len(items) > 1 else 0
    return {"total": total_all, "success": hit/total_all,
            "top1": top1, "top1_hit": top1 in tgt,
            "top1_ratio": c1/tot, "top1_gap": (c1-c2)/tot,
            "n_states": len(items), "pp": res.get("physical_perf")}

print("원격 함수 준비 완료")


# ==========================================================================
# ## 4. 인스턴스 + 정답지
# ==========================================================================

# ---- [셀 10] ----
from real_instances import REAL_INSTANCES

SCN = REAL_INSTANCES[1]          # 결제 8건 · 은행 4개 · 난이도 50%

best_val, best_sets, _ = solve_bruteforce(SCN)
vK, setsK = best_at_k(SCN, N_PHOTONS)
TARGET = set(setsK)
N_COMB = comb(len(SCN["payments"]), N_PHOTONS)
RANDOM_BASE = len(setsK) / N_COMB

print(f"인스턴스: {SCN['name']} | 결제 {len(SCN['payments'])}건 · 은행 {len(SCN['banks'])}개")
print(f"난이도 {SCN['difficulty']:.1%} (어림법 {SCN['greedy']} vs 최적 {SCN['optimal']})")
print(f"전체 최적 {best_val} | {N_PHOTONS}건 처리 최적 {vK} | 정답 조합 {len(setsK)}개")
print(f"무작위 기대치 {len(setsK)}/{N_COMB} = {RANDOM_BASE:.2%}")


# ==========================================================================
# ## 5. 각도 선별 — 2단계 최적화 × 다중 시드 (로컬, 무료)
# ==========================================================================

# ---- [셀 12] ----
ANGLE_FILE = f"angles_v3_{SCN['name']}_n{N_PHOTONS}.npy"

t0 = time.time()
print(f"{'seed':>5} {'무손실 회수율':>13}")
scores, best_a, best_r, best_sd = [], None, -1, None
for sd in range(N_SEEDS):
    a = train_angles(SCN, N_PHOTONS, seed=sd, polish=True)
    r = measure_noiseless(SCN, N_PHOTONS, a)
    scores.append(r)
    print(f"{sd:>5} {r:>12.1%}")
    if r > best_r: best_r, best_a, best_sd = r, a, sd

ANGLES = best_a
np.save(ANGLE_FILE, ANGLES)
arr = np.array(scores)
print(f"\n평균 {arr.mean():.1%} | 최고 {arr.max():.1%} | 최저 {arr.min():.1%} "
      f"| 표준편차 {arr.std():.1%}   ({time.time()-t0:.0f}초)")
print(f"v2(COBYLA 단독) 대비: 평균 45.9% → {arr.mean():.1%}, 최저 13.9% → {arr.min():.1%}")
print(f"선택: seed {best_sd} ({best_r:.1%}) → {ANGLE_FILE}")


# ==========================================================================
# ## 6. 예산 확인
# ==========================================================================

# ---- [셀 14] ----
print(f"{'광자':>4} {'목표 sample':>12} {'필요 shot':>14} {'크레딧':>9}")
for n, ns in [(3, 20_000), (2, 100_000)]:
    shots = ns / SURVIVAL[n]
    print(f"{n:>4} {ns:>12,} {shots:>14,.0f} {shots*CREDIT_PER_SHOT:>9.1f}")
print(f"\n보유 {CREDITS} 크레딧 | PLATFORM={PLATFORM} "
      f"({'크레딧 0' if PLATFORM.startswith('sim') else '실제 소모'})")


# ==========================================================================
# ## 7. 【측정 1】 Recycling OFF — 간섭 정보 온전
# 
# v2 기준선: 회수율 77.24% / 1위 확률 80.0% / 2위 격차 75.9%p
# ==========================================================================

# ---- [셀 16] ----
res_off = run_remote(SCN, N_PHOTONS, ANGLES, recycling=False, label="v3_off")
a_off = analyze(res_off, SCN, N_PHOTONS)
if a_off:
    print(f"\n  physical_perf {a_off['pp']:.6f} | 검출 상태 {a_off['n_states']}개")
    print(f"  회수율   {a_off['success']:.2%}  (v2 {BASELINE_V2['sim_success']:.2%}, "
          f"무작위 {RANDOM_BASE:.2%})")
    print(f"  1위 확률 {a_off['top1_ratio']:.1%}  (v2 {BASELINE_V2['top1_ratio']:.1%}) "
          f"{'★정답' if a_off['top1_hit'] else '✗오답'}")
    print(f"  2위 격차 {a_off['top1_gap']:.1%}p  (v2 {BASELINE_V2['top1_gap']:.1%}p)")


# ==========================================================================
# ## 8. 【측정 2】 Recycling ON — 표본 207배, 분포 압축
# 
# v2 기준선: 회수율 21.5% / 1위 확률 15.8% / 검출 상태 23개
# ==========================================================================

# ---- [셀 18] ----
res_on = run_remote(SCN, N_PHOTONS, ANGLES, recycling=True, label="v3_on")
a_on = analyze(res_on, SCN, N_PHOTONS)
if a_on:
    print(f"\n  physical_perf {a_on['pp']:.6f} | 검출 상태 {a_on['n_states']}개 "
          f"(OFF {a_off['n_states'] if a_off else '?'}개)")
    print(f"  회수율   {a_on['success']:.2%}")
    print(f"  1위 확률 {a_on['top1_ratio']:.1%} "
          f"{'★정답' if a_on['top1_hit'] else '✗오답'}")
    print(f"  2위 격차 {a_on['top1_gap']:.1%}p")
    if a_off:
        print(f"\n  샷당 정답률  OFF {a_off['pp']*a_off['success']:.6f} | "
              f"ON {a_on['pp']*a_on['success']:.6f} "
              f"({a_on['pp']*a_on['success']/(a_off['pp']*a_off['success']):.0f}배)")


# ==========================================================================
# ## 9. 【측정 3】 대조군 — 랜덤 각도
# 
# 학습 안 한 각도로는 최빈값이 최적해가 **아니어야** 한다.
# 이것이 «광자 최적화가 실제로 작동한다»의 증거.
# ==========================================================================

# ---- [셀 20] ----
rng = np.random.default_rng(0)
n_par = len(_build_interf(len(SCN["payments"])).get_parameters())
ANGLES_RAND = rng.uniform(0, 2*np.pi, size=n_par)

res_rand = run_remote(SCN, N_PHOTONS, ANGLES_RAND, recycling=False, label="v3_random")
a_rand = analyze(res_rand, SCN, N_PHOTONS)
if a_rand:
    print(f"\n  회수율 {a_rand['success']:.2%} | 1위 확률 {a_rand['top1_ratio']:.1%} "
          f"{'★정답(예상 밖)' if a_rand['top1_hit'] else '✗오답(예상대로)'}")
    print(f"  → 학습 각도와 대조: {a_off['top1_ratio']:.1%} vs {a_rand['top1_ratio']:.1%}"
          if a_off else "")


# ==========================================================================
# ## 10. 결과 요약 · 저장
# ==========================================================================

# ---- [셀 22] ----
summary = {
    "version": "v3 (COBYLA→Powell)",
    "platform": PLATFORM,
    "instance": {"name": SCN["name"], "n_pay": len(SCN["payments"]),
                 "difficulty": SCN["difficulty"], "opt_at_k": vK},
    "angle_selection": {"n_seeds": N_SEEDS, "mean": float(arr.mean()),
                        "max": float(arr.max()), "min": float(arr.min()),
                        "std": float(arr.std()), "chosen_seed": best_sd},
    "random_base": RANDOM_BASE,
    "baseline_v2": BASELINE_V2,
    "results": {"off": a_off, "on": a_on, "random": a_rand},
    "job_log": job_log,
}
def _clean(o):
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return float(o)
    return o
with open("v3_summary.json", "w", encoding="utf-8") as f:
    json.dump(_clean(summary), f, indent=2, ensure_ascii=False)

print(f"{'조건':>10} {'회수율':>9} {'1위확률':>9} {'격차':>9} {'상태수':>7} {'1위정답':>8}")
for name, a in [("OFF", a_off), ("ON", a_on), ("랜덤", a_rand)]:
    if not a: continue
    print(f"{name:>10} {a['success']:>8.2%} {a['top1_ratio']:>8.1%} "
          f"{a['top1_gap']:>8.1%}p {a['n_states']:>7} {'★' if a['top1_hit'] else '✗':>8}")

print(f"\n각도 선별: 평균 {arr.mean():.1%} (v2 45.9%) | 최저 {arr.min():.1%} (v2 13.9%)")
print("저장: v3_summary.json / job_log.json /", ANGLE_FILE)


# ==========================================================================
# ---
# 
# ## 판정 기준
# 
# | 항목 | v2 | v3 목표 |
# |---|---|---|
# | 각도 선별 평균 | 45.9% | **60% 이상** |
# | 각도 선별 최저 | 13.9% | **30% 이상** |
# | sim 회수율 (OFF) | 77.24% | 유지 또는 상승 |
# | 1위 확률 (OFF) | 80.0% | 유지 또는 상승 |
# | 랜덤 각도 1위 | 오답 | **오답 유지** (대조군) |
# 
# ## 실기 전환
# 
# 1. `PLATFORM = "qpu:belenos"` 로 변경
# 2. Hub에서 Calibration 상태·큐 대기 확인
# 3. `N_SAMPLES` 를 예산에 맞게 조정 (3광자 2만 = 111 크레딧)
# 4. 각도는 `.npy` 캐시를 쓰지 말고 **실기 직전 재선별** 또는 저장본 검증 후 사용
# 
# ## 주의 — 각도 파일 캐시
# 
# v1 각도 파일(`angles_실결제망-8건_n3.npy` 등)이 남아 있으면 **옛 설정으로 학습된 나쁜 각도**다.
# v3는 파일명에 `v3_` 를 붙여 충돌을 피하지만, 옛 파일은 삭제를 권한다.
# ==========================================================================