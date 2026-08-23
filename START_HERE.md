# 여기서부터 보세요

**Q-Settle** · QRC2026 본선 · 팀 이카이다케데스요~

장애가 복구된 직후 밀린 결제를 제한된 유동성 안에서 어떻게 처리할지 결정하는 문제를,
양자 하드웨어 3종에 실제로 올려 **어디까지 되고 어디서 왜 막히는지** 측정했습니다.
결론은 "됩니다"가 아니라 **"아직 아닙니다, 그리고 이 조건이 충족되면 됩니다"** 입니다.

---

## 1. 3분 안에 확인하는 법

토큰도 인터넷도 필요 없습니다. 아래 세 개면 이 제출물의 핵심이 전부 검증됩니다.

```bash
pip install -r requirements.txt
```

### ① 코드가 온전한가 — 자체 검사 33개

```bash
python -X utf8 qs_selftest.py
```
기대 출력: **33개 전부 통과**. 게이지 변환의 스펙트럼 보존 오차가 `0.00e+00` 으로 나옵니다.

### ② 발표 수치가 원자료에서 나오는가 — 실기 counts 재채점

```bash
python -X utf8 recheck_counts.py
```
기대 출력:

| | 최적 도달 | 실행 가능 |
|---|---|---|
| 1차 평시 18큐빗 | **266샷 (26.60%)** | 298샷 (29.80%) |
| 2차 장애 20큐빗 | **193샷 (19.30%)** | 435샷 (43.50%) |

발표 자료의 네 숫자가 IonQ QPU 원시 counts에서 그대로 재현됩니다.
비트열은 오른쪽이 큐빗 0이고, counts는 게이지 변환된 좌표에 있어
`qs_bridge.gauge_transform` 의 flip 마스크로 되돌린 뒤 채점합니다.

### ③ 프레임워크가 실제로 도는가 — 진단부터 처방까지

```bash
python -X utf8 qsettle_diagnose.py --instance shock_instance.json --self-check
```
인스턴스 하나를 넣으면 사람 개입 없이 여기까지 갑니다.

`pulser` 가 설치되지 않은 환경에서는 격자 관련 한 항목이 `SKIP` 으로 빠지고
`7개 통과 / 실패 0 / 건너뜀 1` 로 나옵니다. **실패가 아니라 측정 불가입니다** —
`pip install -r requirements.txt` 를 하면 8개 전부 측정됩니다.

```
문제 진단(탐침 1·2·3) → 고전 기준선 비교 → 인코딩 등급 판정
→ 플랫폼 권고 → 실행 설정 생성 → 최종 판정
```

이 인스턴스에 대한 최종 판정은 **"보류 — 고전 MILP 가 수천 배 빠르다"** 입니다.
같은 실행이 재검토 조건도 같이 냅니다: **결제 466건을 넘거나** 샷 시간이 수 마이크로초 이하가 되면 다시 계산하십시오.

**배수와 샷 시간 임계값은 실행하는 기계의 CPU 에 따라 달라집니다.** 저희 측정 기록은
사용자 PC 817us (4,143배) · 컨테이너 1.08ms (3,208배) 이며, 심사자 환경에서는 또 다른 값이
나옵니다. **결제 건수 466건은 CPU 와 무관한 값이므로 그쪽을 기준으로 보십시오.**

---

### ④ 파스칼 통제쌍 채점이 재현되는가 — 8/22 실기

```
python -X utf8 score_pair.py --in pasqal_20260822_qpu_pair.json --counts-from pasqal_20260822_qpu_fetched.json --emu-ref pasqal_20260822_emu_scored.json --out pasqal_20260822_qpu_scored.json
```

기대 출력:

```
비트순서 게이트: 동등쌍 2개 편차 정순 0.0000 < 역순 0.4100 — 통과
점추정 +0.1029 / bootstrap 95% CI [-0.0083, +0.2199]
판정: 구분 불가 (CI 가 0 포함) — 성공도 실패도 아님, 그대로 기록
```

`pulser` 가 설치돼 있지 않아도 됩니다. 없으면 `shock_friendly.json` /
`shock_unfriendly.json` 에서 문제를 직접 재구성하며, 두 경로가 같은 값을
내는 것은 확인돼 있습니다(정답지 -2.5 대조 + 정합 게이트 + 비트순서 게이트).

### ⑤ 퀀델라 실기가 재현되는가 — 광자가 최적해를 지목했는가

```
python -X utf8 verify_quandela.py
```

기대 출력 (**일부 발췌** — 실제로는 `on` 줄과 [1]·[3]·[4] 항목이 더 출력됩니다):

```
off     11001000 결제[0, 1, 4] 금액 9 위반0 -> 최적        보고 True  OK
random  11100000 결제[0, 1, 2] 금액 7 위반2 -> 규칙 위반    보고 False OK
샷당 정답률 OFF   계산 0.000141  보고 0.000141  OK
Recycling 개선 배수 계산 39.749296 보고 40.0  OK
실패 0건
```

학습 각도의 최빈 비트열을 저희 채점 함수로 직접 채점해 3광자 조건부 최적(금액 9)임을,
랜덤 각도의 최빈값은 유동성을 위반하는 조합임을 확인합니다. 토큰 불필요.

### ⑥ 플랫폼별 교차점이 재현되는가

```
python -X utf8 crossover_platform.py
```

IonQ 276건 / Pasqal 정의 불가(p=0) / Quandela 교차점 없음. 근거와 민감도까지 출력합니다.

## 2. 크레딧이 나가는 파일 (그 외에는 전부 무료)

기본값은 전부 시뮬레이터입니다. 아래를 실행하지 않는 한 과금되지 않습니다.

| 파일 | 무엇 |
|---|---|
| `ionq_launch.py` | IonQ QPU 발사 (`--fetch <job_id>` 로 기존 결과 조회만 하면 무료) |
| `cloud1_pasqal.py` | Pasqal QPU 제출 |
| `quandela_v3_full.ipynb` | 셀 2가 `PLATFORM = "sim:belenos"` 이면 무료 |

---

## 3. 발표에 나오는 숫자는 어느 파일에서 나왔나

| 발표 수치 | 만든 코드 | 원자료 |
|---|---|---|
| 결제 조합 26.60% / 19.30% | `ionq_launch.py` | `ionq_qpu_counts_01a0134b.json`, `..._01a0144c.json` |
| 실기 각도 (워름0.10, 워름+꼬리) | `ionq_shock_exp.py` | `ionq_shock_s30.json`, `ionq_stress_local.json` |
| 발사 전 예측과 반증 판정 | — | `predeclare_ionq_20260818.md`, `predeclare_ionq2_stress_20260818.pdf` |
| 격자 부적합 93%, 결합비 | `cloud1_pasqal.py`, `qs_layout.py` | `cloud1_fetch_result.json` |
| 광자 79.0%, 생존율 0.95배 | `quandela_v3_full.ipynb`, `quandela_v3.py` | `angles_v3_S70-8건_n3.npy`, `real_instances.py`, `quandela_v3_result.json` |
| **광자 최빈값 = 3광자 조건부 최적(금액 9)** | `verify_quandela.py` | `quandela_v3_result.json` (job id 3개 포함) |
| **플랫폼별 교차점 (IonQ 276건 등)** | `crossover_platform.py` | `crossover_result_v2.json` |
| p(N) 18큐빗 경계 | `qs_probe2_v3.py` | `probe2_m55c.json`, `probe2_m70.json` |
| **파스칼 통제쌍 사전선언** | — | `predeclare_pasqal_pair_20260822.md` |
| **IonQ 7발 결제조합 (266·193·0·251·24·233·296)** | `ionq_launch.py` | `ionq_qpu_counts_*.json` 7종 |
| **파레토 86점 = 지지 42 + 비지지 44 (51.2%)** | `pareto_v1.py` | `pareto_all.json`, `real_instances_block.txt` |
| **ε-제약 실기 24회 (무작위의 6배)** | `make_eps.py`, `ionq_launch.py` | `shock_eps0.json`, `ionq_qpu_counts_01a02802_ae3e_5차eps0.json` |
| **영각도 대조군 233 → 디바이어싱 296 (+6.5%p, z=3.30)** | `ionq_launch.py --debias` | `ionq_zero_result.json`, `ionq_debias_result.json` |
| **규약 버그 (자기수정 18) 규명 기록** | `폐기_주의/eps_exact_왜곡규약진단용_발사금지.py` | — (실행 금지, 기록용) |
| **파스칼 에뮬 Δlift +0.2452** | `cloud1_pasqal.py`, `score_pair.py` | `pasqal_20260822_emu_fetched.json` → `_emu_scored.json` |
| **파스칼 실기 Δlift +0.1029 (구분 불가)** | `cloud1_pasqal.py`, `score_pair.py` | `pasqal_20260822_qpu_fetched.json` → `_qpu_scored.json` |
| 교차점 (샷 시간 민감도 포함) | `crossover.py` | `crossover_result_v2.json`, `crossover_stress70.json` |
| 교착 채택률 | `gridlock_scan.py` | `gridlock_scan.json`, `gridlock_stress30/50/70.json` |
| 파레토 프론티어 · ε-제약 | `qs_pareto.py`, `pareto_check.py` | `results/stage6.json` |
| 고전 기준선 (어림법·SA·MILP) | `qs_classical.py`, `qs_core.milp_best_settle` | — |
| 게이지 마스크 검증 | `flipcheck.py`, `flipcheck2.py` | — |
| **실기 인스턴스의 원장 출처 (94,329행)** | `data_generation/코드/` (4단계 파이프라인) | `DATA_ORIGIN.md`, `data_generation/보고서/작업보고서.md` |

---

## 4. 파일 계층

파일이 많은 이유는 **결과를 만든 코드를 남겨두었기 때문**입니다.
결과만 있고 그것을 만든 코드가 없으면 재현이 되지 않는다고 판단했습니다.

| 층 | 무엇 | 파일 |
|---|---|---|
| **정본 모듈** | 다른 모든 코드가 이것을 부릅니다 | `qs_core` · `qs_ionq` · `qs_bridge` · `qs_classical` · `qs_data` · `qs_layout` |
| **진입점** | 직접 실행하는 것 | `qsettle_diagnose` · `qs_selftest` · `recheck_counts` · `crossover` · `gridlock_scan` · `qs_probe2_v3` · `Tier_check` |
| **실기 발사** | 클라우드 접속 | `ionq_launch` · `cloud1_pasqal` · `cloud2_ionq` · `quandela_v3` |
| **생성 스크립트** | 인스턴스와 각도를 만든 것 | `ionq_shock_exp` · `shock_pair` · `build_shock_qubo` · `qsrun` · `qsrun_stress` · `qs_shock` |
| **검증 유틸** | 특정 함정을 확인하는 것 | `flipcheck` · `flipcheck2` · `transplant_check` · `q7_check` · `qs_check_files` |
| **환경 점검** | 처음 받았을 때 | `step0_env_check` · `qrc_smoke` |
| **예선 산출물** | 31종 비교 · 33조건 · 격자 | `qs_ablation` · `qs_coverage2` · `Grid2d` · `results/` |

---

## 5. 이 코드가 스스로 밝히는 한계

- 교차점 수치는 **성공확률이 문제 크기와 무관하다**는 가정 위에서 계산된 값입니다.
  그런데 `qs_probe2_v3.py` 의 측정이 그 가정이 성립하지 않음을 보여줍니다(18큐빗 부근에서 증폭이 사라짐).
  따라서 제시한 교차점은 값이 아니라 **하한**입니다.
- 기획서 표 4-2의 수용량(파스칼 61/60/59건 등)은 회귀식 대입값이며 **실기 확인값이 아닙니다.**
- 파스칼 SHOCK 배치는 규약 누락이 있어 분포만 기록했고 성능은 해석하지 않았습니다.
- 파스칼 아날로그 회로는 `rydberg_global` 단일 채널이라 **QUBO 대각항이 하드웨어에
  실리지 않습니다**(로컬 디튜닝 수단 없음). 실리는 것은 원자 간 거리로 만든 결합뿐입니다.
  따라서 파스칼 실기가 재는 것은 **결합 구조의 실현 정확도**이지 QUBO 전체를 푸는
  능력이 아닙니다. 무잡음 에뮬에서도 최적 도달이 0/2000인 것은 이 구조의 귀결입니다.
- 8/22 통제쌍 실기는 **주 예측이 반증됐습니다**. 무잡음 에뮬에서 확실했던 격자
  부적합도 효과(Δlift +0.245)가 실기 100+100에서는 구분되지 않았습니다(+0.103,
  95% CI가 0을 포함). 발사 전 '검정력 100%'로 선언한 예측이 틀린 것이며,
  원인은 잡음이 두 조건의 차이를 58% 지웠기 때문입니다.
- 일부 결과 JSON(`cloud1_pasqal_result.json`)에는 표준 JSON 이 아닌 `NaN` 토큰이
  들어 있습니다(해당 없음 표시). Python `json.load` 는 그대로 읽지만 엄격한
  파서에서는 실패할 수 있습니다. 8/22 산출물은 `null` 로 표준화했습니다.
- 실행 스크립트 여러 곳에 저희 PC 경로(`C:\Users\kimyo\...`)가 주석·기본값으로
  남아 있습니다. 실행 기록을 그대로 두기 위한 것이며, 재현 시에는 해당 경로만
  바꾸면 됩니다.
- `폐기_주의/` 폴더의 파일은 **실행하면 안 됩니다.** 규약 버그가 있던 시점의 회로를
  재현하는 진단 도구(`eps_exact_...py`)와 3차 실기에 쓴 실패 각도(`ionq_eps0_angles_...json`)이며,
  버그를 어떻게 규명했는지의 기록으로만 보존합니다. 5차 정본 각도는 `ionq_eps0_angles_v3.json` 입니다.
- IonQ 실기 1~3차는 **규약 버그가 있던 회로**입니다(결합 2배). 성능 근거로 쓰지 않으며,
  4~7차가 수정판입니다. 두 판의 차이는 span 하나뿐이라(5617.0 대 1548.5) 4차가
  "변수가 규약 하나뿐인 대조"가 됩니다.
- 자세한 내용은 `README.md` 와 발표 자료 부록 C(자기수정 16건)에 있습니다.

---

자세한 실행 순서·데이터 출처·재현 주의사항은 **`README.md`**,
AI 도구 사용 내역은 **`AI_활용내역.md`** 에 있습니다.
