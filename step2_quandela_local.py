"""
step2_quandela_local.py  —  Quandela (광자) / 토큰 없이 100% 로컬

무엇을 하는가
  기획서 3-9 '프레임워크의 일반성 — 광자 플랫폼' 을 로컬에서 실행 가능한 형태로 만든다.
    1) 광자 회로를 만들고 로컬 시뮬레이터로 샘플링 (분포 그림용 원자료)
    2) M(pi) — 광자 플랫폼이 담을 수 있는 것의 경계를 수치로 계산
       (belenos 사양: 12광자 / 최대 24모드)
    3) 고전 완전탐색과 비교 (기획서: 결제 12건=4,096가지 마이크로초,
       24건=약 1,678만 가지 수 초)

  ★ 이 스크립트의 진짜 목적: 마지막 줄의 프로세서 한 줄만 바꾸면
    그대로 클라우드 시뮬 -> QPU 로 올라가는 '완성형'을 만들어 두는 것.

실행:  python step2_quandela_local.py
설치:  pip install perceval-quandela

[클라우드로 넘어갈 때]  아래 MODE 를 바꾸고 토큰만 넣으면 된다.
"""

import json
import time
import numpy as np
import perceval as pcvl
import qs_toy as T

# ============================================================================
# 설정 — 여기 세 줄이 로컬/클라우드/실기를 가른다
# ============================================================================
MODE = "local"          # "local" | "cloud_sim" | "qpu"
PLATFORM = "qpu:belenos"   # cloud_sim 일 때는 콘솔에서 sim: 로 시작하는 이름 복사
TOKEN = ""              # pcvl.save_token() 로 저장해 두면 비워도 된다

N_MODES = 6             # 로컬은 6모드면 충분히 빠르다
N_PHOTONS = 3
N_SAMPLES = 500
OUT = "step2_quandela_result.json"

# belenos 실제 사양 (안내문 기준)
BELENOS_MAX_PHOTONS = 12
BELENOS_MAX_MODES = 24


def build_circuit(n_modes, seed=0):
    """
    간섭계 회로 하나를 만든다.
    빔스플리터(BS)와 위상기(PS)를 층으로 쌓은 표준 구조.
    ※ 실제 제출본에서는 여기를 결제 문제의 비용함수에 대응시켜야 한다.
      광자 경로는 QUBO 를 거치지 않으므로(기획서 3-9), 대응 방식이 게이트/아날로그와 다르다.
    """
    rng = np.random.default_rng(seed)
    c = pcvl.Circuit(n_modes)
    for layer in range(n_modes):
        for m in range(layer % 2, n_modes - 1, 2):
            c.add(m, pcvl.BS())
            c.add(m, pcvl.PS(phi=float(rng.uniform(0, 2 * np.pi))))
    return c


def get_processor():
    """MODE 에 따라 로컬/원격 프로세서를 만든다. 바뀌는 건 이 함수뿐이다."""
    if MODE == "local":
        return pcvl.Processor("SLOS", N_MODES), False
    # ── 클라우드 (토큰 필요) ──────────────────────────────────────────────
    if TOKEN:
        pcvl.save_token(TOKEN)
    proc = pcvl.RemoteProcessor(PLATFORM)
    print(f"    플랫폼 사양: {proc.specs}")
    return proc, True


def main():
    print("=" * 74)
    print(f"Quandela 광자 실행 — MODE = {MODE}")
    print("=" * 74)
    report = {"mode": MODE, "n_modes": N_MODES, "n_photons": N_PHOTONS}

    # ── 1. 회로 만들고 샘플링 ─────────────────────────────────────────────
    circuit = build_circuit(N_MODES, seed=0)
    proc, remote = get_processor()
    proc.set_circuit(circuit)

    # 입력 상태: 앞쪽 N_PHOTONS 개 모드에 광자를 하나씩
    input_state = pcvl.BasicState([1] * N_PHOTONS + [0] * (N_MODES - N_PHOTONS))
    proc.with_input(input_state)
    proc.min_detected_photons_filter(1)

    if remote:
        # 원격은 max_shots_per_call 을 반드시 지정해야 한다
        sampler = pcvl.algorithm.Sampler(proc, max_shots_per_call=N_SAMPLES * 10)
    else:
        sampler = pcvl.algorithm.Sampler(proc)

    t0 = time.time()
    job = sampler.sample_count(N_SAMPLES)
    result = job if isinstance(job, dict) else job.execute_sync() \
        if hasattr(job, "execute_sync") else job
    elapsed = time.time() - t0

    counts = result["results"] if isinstance(result, dict) and "results" in result else result
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    print(f"\n[샘플링] {N_SAMPLES}회 / 소요 {elapsed:.2f}초")
    print("    상위 5개 출력 상태:")
    for st, c in items:
        print(f"      {st} : {c}")
    report["elapsed_sec"] = round(elapsed, 3)
    report["top_states"] = [[str(s), int(c)] for s, c in items]

    # ── 2. M(pi) — 광자 플랫폼의 경계 ─────────────────────────────────────
    print("\n[M(pi)] 광자 플랫폼이 담을 수 있는 것의 경계")
    print(f"    belenos 사양: 광자 {BELENOS_MAX_PHOTONS}개 / 최대 {BELENOS_MAX_MODES}모드")
    rows = []
    for n_pay in [8, 12, 16, 20, 24, 28]:
        modes_needed = n_pay          # 결제 1건 = 모드 1개로 두는 단순 대응
        fits = modes_needed <= BELENOS_MAX_MODES
        search_space = 2 ** n_pay
        rows.append({"n_payments": n_pay, "modes_needed": modes_needed,
                     "fits_belenos": fits, "classical_search_space": search_space})
        mark = "가능" if fits else "초과"
        print(f"    결제 {n_pay:2d}건 -> {modes_needed:2d}모드 [{mark}] "
              f"/ 고전 완전탐색 공간 {search_space:,}가지")
    report["mpi_table"] = rows

    # ── 3. 고전 기준선 실측 (배점 3번) ────────────────────────────────────
    print("\n[고전 완전탐색 실측] 기획서 3-9 의 주장을 이 컴퓨터에서 확인")
    timing = []
    for n_pay in [8, 12, 16, 20]:
        Q, _ = T.make_instance(n_pay, concentration=2.0, seed=1)
        t0 = time.time()
        x, e = T.brute_force(Q)
        dt = time.time() - t0
        timing.append({"n": n_pay, "seconds": round(dt, 4), "energy": e})
        print(f"    결제 {n_pay:2d}건 ({2**n_pay:,}가지): {dt:.4f}초  최적 에너지 {e:.2f}")
    report["classical_timing"] = timing
    print("    -> 이 구간에서 고전이 즉시 끝난다는 것이 기획서 3-9 의 결론이며,")
    print("       4-3 의 '우위 필요조건'과 같은 방향의 결과다.")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n저장 완료: {OUT}")

    print("\n" + "=" * 74)
    print("클라우드로 올릴 때: 파일 위쪽 MODE 를 'cloud_sim' 으로 바꾸고,")
    print("PLATFORM 에 콘솔에서 복사한 sim: 이름을 넣는다. 그게 전부다.")
    print("실기는 MODE='qpu', PLATFORM='qpu:belenos'.")
    print("QPU 10분 예산이므로, sim 에서 소요 시간을 먼저 재고 횟수를 정할 것.")
    print("=" * 74)


if __name__ == "__main__":
    main()