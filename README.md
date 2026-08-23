# Q-settle — 본선 제출본

결제 교착(gridlock) 해소를 QUBO 로 인코딩해 **IonQ(게이트) · Pasqal(중성원자) ·
Quandela(광자)** 세 플랫폼에 올리고, **고전(MILP)과 나란히 놓아** 판정하는 도구다.

이 폴더는 개발 저장소에서 **심사에 필요한 것만 추린 자립 사본**이다 (파이썬 56개).

**모든 스크립트는 같은 디렉터리를 기준으로 파일을 열기 때문에 평면 구조를 유지했다.**
폴더로 나누면 경로가 깨진다. 시작점은 `START_HERE.md` 이다.
파일 배치는 평평하게 유지했다 — 그대로 실행하면 원본과 같은 숫자가 나온다.
전체 이력과 분류 근거는 [`CODEMAP.md`](CODEMAP.md) 에 있다.

---

## 1. 먼저 이것부터

```bash
pip install -r requirements.txt
python step0_env_check.py                 # 환경·버전 점검
```

측정은 전부 **Python 3.11.15 / numpy 2.4.6 / qiskit 2.5.1 / pulser 1.8.0** 에서 냈다.
`pulser` 가 없으면 격자 친화도 항목만 "측정 불가"로 빠지고 나머지는 그대로 돈다.

**클라우드 자격증명은 저장소에 없다.** 환경변수로 읽는다 —
`IONQ_API_KEY`, `PASQAL_USER`/`PASQAL_PASS`/`PASQAL_PROJECT`, `QUANDELA_TOKEN`.
아래 2·3절은 토큰 없이 전부 재현된다.

## 2. 핵심 결과 하나 — 진단 도구

```bash
python qsettle_diagnose.py --instance shock_instance.json --self-check
```

인스턴스 하나를 **3탐침(올릴 수 있나 / 잘 풀리나 / 왜 어려운가) + PACE 처방**으로 읽는다.
`--self-check` 는 알려진 값 8개와 항목별로 대조해 표로 찍는다.
자세한 설명은 [`README_DIAGNOSE.md`](README_DIAGNOSE.md).

**이 도구의 기본 답은 "아직 쓰지 마세요"다.** 결제 8건 교착 인스턴스에서 양자는
최적해(-11.0)를 찾지만 같은 답을 MILP 가 약 1만 배 빨리 낸다. 그래서 판정이 **보류**다.
언제 뒤집히는지(재검토 조건: 샷 시간 0.789 µs 이하, 또는 결제 466건 초과)를 숫자로 같이 낸다.

## 3. 단축 실행

```bash
python qsrun.py            # 평시 (shock_instance.json, 18큐빗)
python qsrun_stress.py     # 스트레스 70% (shock_stress70.json, 20큐빗)
python qs_run_all.py       # 전체 스테이지 -> results/
python qs_selftest.py      # 자가검사
```

## 4. 실기(QPU) 경로 — 토큰 필요

```bash
python ionq_launch.py      # IonQ 발사. 1차 실기 job 01a0134b (forte-1, 1000샷)
python cloud1_pasqal.py    # Pasqal 에뮬 리허설 -> 실기
python fetch_by_id.py      # job id 로 결과 회수
python qrc_smoke.py        # 3사 플랫폼 스모크 테스트
```

실기 증거는 이미 폴더에 들어 있다 — `ionq_qpu_launch.json`(발사 조건),
`ionq_qpu_result.json`, `ionq_qpu_counts_01a0134b.json`(평시 18비트 · 1000샷),
`ionq_qpu_counts_01a0144c.json`(스트레스 20비트 · 1000샷).

---

## 파일 구성 — 4층 (파이썬 56개)

배치는 평평하지만 역할은 아래 4층으로 나뉜다.

### A. 코어 라이브러리 (13) — 알고리즘 전부. import 전용

`qs_core.py`(토대, 나머지 40개가 부른다) · `qs_data.py`(원장 읽기·조각내기) ·
`qs_ionq.py`(게이트 경로) · `qs_pasqal.py`(아날로그 경로) · `qs_classical.py`(고전 솔버) ·
`qs_bridge.py`(게이지 변환) · `qs_layout.py`(격자 배치) · `qs_embed.py`(가중 MDS) ·
`qs_pareto.py` · `qs_figures.py` · `qs_toy.py` · `qs_fix.py` · `qs_shock.py`(인스턴스 생성)

### B. 진입점 (7) — 심사자가 실행하는 것

`qsettle_diagnose.py`(헤드라인) · `qs_run_all.py` · `qs_selftest.py` ·
`qsrun.py` · `qsrun_stress.py` · `step0_env_check.py` · `qs_check_files.py`

### C. 클라우드 실기 (8)

`cloud2_ionq.py` · `ionq_launch.py` · `ionq_rest.py` · `cloud1_pasqal.py` ·
`cloud1_fetch.py` · `fetch_by_id.py` · `qrc_smoke.py`
(퀀델라 경로는 아래 E 항목으로 따로 뺐다)

### D. 실험·측정 (14) — 발표 숫자를 만든 코드

`qs_probe2_v3.py`(탐침2 원인 분해) · `qs_coverage2.py` · `qs_ablation.py` ·
`crossover.py`(교차점) · `gridlock_scan.py` · `shock_pair.py` · `ionq_shock_exp.py`(각도 은행) ·
`build_shock_qubo.py` · `q7_check.py` · `Tier_check.py` · `transplant_check.py` ·
`qs_compat_classifier.py` · `Grid2d.py` · `pareto_check.py`

### E. Quandela 광자 경로 (4) — 형식이 둘이라 따로 둔다

| 파일 | 무엇 |
|---|---|
| `quandela_v3_full.ipynb` | **제출 실행물.** 24셀, Run All 로 전체가 돈다. 설명(markdown)이 붙어 있다 |
| `quandela_v3.py` | 위 노트북을 평평하게 내보낸 것. **코드 255줄이 노트북과 100% 동일**하다 |
| `step2_quandela_local.py` | 토큰 없이 100% 로컬. 광자 회로 샘플링 + M(pi) 경계 + 고전 완전탐색 비교 |
| `step2_quandela_result.json` | 위의 기록된 출력 (로컬 6모드 3광자) |

v3 는 COBYLA → Powell 2단계 각도 최적화를 쓰고, `PLATFORM = "sim:belenos"` 상태에서는
**크레딧을 쓰지 않는다**. 실기는 `"qpu:belenos"` 로 바꾸면 된다.

> **실행 전 확인 — `quandela_v3.py` / 노트북은 토큰이 있어야 실기 경로가 돈다.**
> 둘 다 `from real_instances import REAL_INSTANCES` (스크립트 288행 / 노트북 셀 10)
> 로 인스턴스를 읽으며, **`real_instances.py` 는 이 제출본에 포함돼 있다**
> (12개 인스턴스, `REAL_INSTANCES`). 셀 2가 `PLATFORM = "sim:belenos"` 이면
> 크레딧 없이 돌고, `"qpu:belenos"` 로 바꾸려면 `QUANDELA_TOKEN` 이 필요하다.
> `step2_quandela_local.py` 는 이 의존이 없어 토큰 없이 단독으로 돈다.
> 실기 결과를 토큰 없이 확인하려면 `verify_quandela.py` 를 쓴다.

### 데이터·결과

| | |
|---|---|
| 인스턴스 | `shock_instance.json`(평시 18큐빗) · `shock_stress70.json`(20큐빗) · `shock_friendly/unfriendly.json` |
| 원장 | `ledger.csv` · `ledger_stress30/50/70.csv` · `합성데이터_은행거래_202606.csv` · `Main_*.csv` |
| QUBO | `shock_qubo.npz` · `shock_qubo_gauged.npz` · `shock_qubo_report.json` |
| 각도 은행 | `ionq_shock_s30.json` (시드 30개. 진단 도구는 각도를 새로 최적화하지 않고 이걸 읽는다) |
| 결과 | `results/` (스테이지 JSON + 그림 9개) · `diagnose_shock.json` · `crossover_result_v2.json` |

원장 데이터가 어떻게 만들어졌는지는 [`DATA_ORIGIN.md`](DATA_ORIGIN.md) 와
`data_generation/` 폴더에 있다 — 생성 코드 14개, 원천 자료 4종, 작업보고서.

---

## 원본 저장소와의 차이

제외한 41개는 전부 **개발 이력**이다 — 세대만 늘어난 일회용 진단 스크립트(`shock_gate` 1~5,
`ionq_diag` 1~3, `b2_gate` 3종), 소스를 문자열 치환으로 고치는
패치 도구 5개, 그리고 7월 초기 스파이크 18개(현재 A~C 층으로 완전히 대체됨).
바이트 단위 중복 2쌍(`qs_resource.py`=`qs_ablation.py`, `python 2_교정.py`=`qs_shock.py`)과
0바이트 파일도 여기서 걸렀다.

`requirements.txt` 의 `amazon-braket-*` 는 제외된 7월 스크립트 전용이라
이 제출본을 돌리는 데는 필요 없다.

**개명한 파일 3개** — 전부 *파일 자신의 문서에 적힌 이름*으로 되돌린 것이다.

| 원본 | 제출본 | 이유 |
|---|---|---|
| `Step 0 env check.py` | `step0_env_check.py` | 공백이 있으면 `import` 불가 |
| `transplant check.py` | `transplant_check.py` | 〃 |
| `qundela_v3.py` | `quandela_v3.py` | 철자 오타. 파일 13행의 실행 예시부터 이미 `quandela_v3.py` 로 적혀 있다 |

`step2 qundela local.py` → `step2_quandela_local.py` 도 같은 경우다. 이 파일의
docstring 2행과 `step0_env_check.py` 61행이 안내하는 이름이 원래 `step2_quandela_local.py`
였는데 디스크상의 이름만 달랐다.

---

## 11. 데이터 파일 두 이름에 대하여

`ledger.csv` 와 `합성데이터_은행거래_202606.csv` 는 **내용이 완전히 같은 파일**이다 (md5 동일).
프로젝트 진행 중 스크립트마다 다른 이름으로 참조하게 되어 둘 다 보존했다.

| 파일명 | 참조하는 스크립트 |
|---|---|
| `ledger.csv` | `gridlock_scan.py`, `crossover.py`, `q7_check.py` |
| `합성데이터_은행거래_202606.csv` | `qs_data.py` (DATA_FILE 기본값), `qs_run_all.py` |

둘 중 하나를 지우면 해당 스크립트가 실행되지 않는다.

---

## 12. 결과 재현 확인

발표 자료의 IonQ 실기 수치가 원시 counts에서 나오는지 직접 확인할 수 있다.

```bash
python -X utf8 recheck_counts.py
```

기대 출력 — 1차 266샷(26.60%) / 실행 가능 29.80%, 2차 193샷(19.30%) / 실행 가능 43.50%.

채점 경로는 발사 스크립트와 동일하다. 비트열은 **오른쪽이 큐빗 0**(Qiskit 규약)이고,
counts는 게이지 변환된 좌표에 있으므로 `qs_bridge.gauge_transform` 이 돌려준 flip 마스크로
되돌린 뒤 `qs_core.raw_objectives` 로 채점한다. 이 두 단계를 건너뛰면 최적 도달이 0으로 나온다.

측정 분포 그림은 다음으로 생성한다.

```bash
python -X utf8 mkfig_ionq2.py
```

## 13. 사전 선언 파일 형식

`predeclare_ionq_20260818.md` 는 노션에서 작성해 내보낸 것을 마크다운 텍스트로 추출한 판이다
(내용 동일, 원본 노션 내보내기는 팀 저장소에 보존).
`predeclare_ionq2_stress_20260818.pdf` 는 노션 PDF 내보내기 원본 그대로다 — 이미지 기반이라
텍스트 검색은 되지 않으나 열람에는 문제가 없다. 두 문서 모두 2026-08-18, 발사 이전에 작성되었고
결과를 본 뒤 수정하지 않았다.

---

## 자원 사용 — 3사 실기 (2026-08-23 확인)

### IonQ (유일한 직접 과금 플랫폼)

회차별 청구액은 IonQ API `GET /v0.3/jobs/{id}` 의 `cost_usd` 필드에서 읽은
**실측값**이다(조회만 수행, 과금 없음). 과금 모형은 `2QGE_operations` 로
**2큐빗 게이트 수가 단가를 지배**한다.

| 회차 | 청구액 | 큐빗 | 2q 게이트 | 오차 완화 | 비고 |
|---|---|---|---|---|---|
| 1차 평시 18q | $76.42 | 18 | 55 | 끔 | 규약 버그 판 |
| 2차 장애 20q | **$100.48** | 20 | **75** | 끔 | 2q 최다 = 최고가 |
| 3차 eps0 17q | $69.99 | 17 | 50 | 끔 | **폐기 (회로 구조 불일치)** |
| 4차 평시 수정 | $76.42 | 18 | 55 | 끔 | 1차와 동일 회로·동일 단가 |
| 5차 eps0 수정 | **$67.20** | 17 | 50 | 끔 | 최저가 (1q 게이트도 적음) |
| 6차 영각도 대조 | $73.46 | 18 | 55 | 끔 | 1q 72개로 적음 |
| 7차 디바이어싱 | **$168.20** | 18 | 55 | **켬** | 4차의 **2.20배** |
| **합계** | **$632.17** | | | | 콘솔 총액 $632.16 과 $0.01 차(반올림) |

| 항목 | 값 |
|---|---|
| 예산 | $900 (집행률 70.2%, 잔액 $267.83) |
| 과금 대상 샷 | **7,000** (7발 × 1,000). 7차는 992샷 회수됐으나 과금은 1,000샷 기준 |
| 샷당 평균 | $0.0903 |
| 발당 평균 | $90.31 — 단 7차 제외 6발은 **$77.33** |

발사 전 추정은 약 $500 이었고 실제는 $632.17 로 **26.4% 높았다.**
추정이 낮았다는 사실을 그대로 기록한다.

**단가는 균등하지 않다.** 샷당 평균을 회차에 그대로 곱하면 맞지 않는다.
2큐빗 게이트가 75개인 2차가 가장 비싸고($100.48), 50개인 5차가 가장 싸다($67.20).

### 디바이어싱의 비용 — 새로 확인된 사실

7차는 1차·4차와 큐빗·게이트가 완전히 같은데(18큐빗 / 2q 55개) 청구액이 **2.20배**다.
차이는 `error_mitigation: {"debias": true}` 하나뿐이다.

| | 4차 (보정 없음) | 7차 (디바이어싱) |
|---|---|---|
| 청구액 | $76.42 | **$168.20** |
| 최적 결제조합 도달 | 251회 | **296회** |
| 정답 1회당 비용 | $0.3045 | **$0.5682 (1.87배)** |

**추가로 얻은 45회에 $91.78 이 들었다 — 1회당 $2.04.** 발표에서 "QAOA 는
기여한다, 단 오차 보정이 전제"라고 말할 때, **그 전제에는 2.2배의 비용이 붙는다**는
것을 함께 밝힌다.

### 폐기분과 게이트의 효과

3차 발사(ε=0, 17큐빗)는 **회로 구조를 확인하지 않고 쏘아** 결제조합 0회로 폐기됐다.
손실 **$69.99** — 총액의 11.1% 다. 이 사고 직후 발사기에 **회로 구조 게이트**를
신설했다(`ionq_launch.py` — 변형 warm 여부와 `--no-warm` 이 불일치하면 중단).

게이트 없이 4~7차를 같은 방식으로 발사했다면 동일한 사고가 반복될 수 있었다.
4발이면 **$279.96** 인데 남은 예산은 $267.83 이므로 **$12.13 을 초과해 예산이
바닥났을 것이다.** 실제로는 게이트 신설 후 4발 전부 유효했다.

### Pasqal (파트너 크레딧)

| 항목 | 값 |
|---|---|
| 장치 | FRESNEL_CAN1 |
| 8/13~16 | 8배치 (에뮬 4 + 실기 4), 약 1,000샷 |
| 8/22 통제쌍 | 에뮬 2배치 4,000샘플 + **실기 2배치 200샷** |
| 실기 샷 잔여 | **0** (배정분 전량 소진) |
| 직접 과금 | 없음 — 파트너 제공 크레딧 |

실기 200샷은 제출 `2026-08-22T11:24:46Z` → 회수 `11:34:57Z`, **611초** 소요.
대기열 포함 시간이며 순수 샷 시간은 배치 메타에 없어 분리하지 못했다.

### Quandela (파트너 크레딧)

| 조건 | 샘플 | job id |
|---|---|---|
| 학습 각도 (Recycling 끔) | 20,000 | `d28cc429-29f9-4041-8917-58dbc25b203b` |
| Recycling 켬 | 20,000 | `b874c749-61b0-46f6-846f-3561ff3936ae` |
| 랜덤 각도 (대조군) | 20,000 | `fc9af50e-600c-4fe1-8df3-7aa0c7d61bbc` |
| **합계** | **60,000** | qpu:belenos (Seoul region), 2026-08-18 |

`PLATFORM = "sim:belenos"` 로 두면 크레딧을 쓰지 않는다. 직접 과금은 없다.

### 요약

**세 플랫폼 중 직접 과금이 발생한 것은 IonQ 뿐이며 $632.17 을 썼다**(예산의 70.2%).
Pasqal 은 실기 샷 배정분을 전량 소진했고, Quandela 는 60,000 샘플을 실행했다.
