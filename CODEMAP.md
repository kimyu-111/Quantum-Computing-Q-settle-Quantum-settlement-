# CODEMAP — 용도별 코드 지도 (본선 제출 정리용)

> **주의:** 이 문서는 파일 선별 시점(2026-08-20) 기준이며, 이후 공백·한글이 들어간
> 파일명 일부가 언더스코어 형식으로 개명됐다(본 문서 §"파일명에 공백·한글" 참조).
> **본 작업 폴더 사본은 그 개명을 반영했다.**
> **제출본의 실제 파일명과 진입점은 `START_HERE.md` 를 보라.**

루트에 `.py` 83개가 평평하게 쌓여 있다. 아래는 **import 그래프 + 실행 진입점 유무 +
최종 수정일**로 기계적으로 분류한 결과다. 각 항목의 `<-N`은 "다른 파일 N개가 이 모듈을
import 한다"는 뜻이고, 이 숫자가 곧 제출 필수도다.

분류 요약

| 층 | 개수 | 제출 |
|---|---|---|
| A. 코어 라이브러리 | 14 | **필수** |
| B. 진입점 (심사자가 실행) | 7 | **필수** |
| C. 클라우드 실기 경로 | 8 | **필수** |
| D. 실험 · 측정 (근거 숫자 생산) | 14 | 권장 |
| E. 일회용 진단/게이트 스캐폴딩 | 17 | 부록 or 제외 |
| F. 패치 스크립트 | 5 | **제외** |
| G. 구세대 스파이크 (7월, 대체됨) | 18 | **제외** |

---

## 이 분류는 어떤 기준으로 나왔나

파일 이름이나 감이 아니라, **세 가지를 기계적으로 측정해서** 나눴다.

**1. 피참조 수 (import 그래프)** — 83개를 전부 AST 파싱해서 "누가 누구를 부르는가"를
전수 조사했다. 이게 1차 기준이다. *많이 불리는 것일수록 코어, 아무도 안 부르는 것일수록
말단*이다. `qs_core.py` 는 40개가 부르고 `dump_pasqal.py` 는 0개가 부른다 — 둘의 위치는
논쟁거리가 아니다. 코어 13개(A층)를 이 숫자 하나로 확정했다.

**2. 진입점 여부 (`__main__` 유무 × 피참조 0)** — 아무도 부르지 않으면서 자기가 실행되는
파일이 "잎사귀"다. 이게 B·C·D 층 후보다. 반대로 피참조가 있으면서 `__main__` 이 없으면
순수 라이브러리(A층)다.

**3. 시간축 (최종 수정일)** — 잎사귀들을 7월 / 8월 중순 / 8월 하순으로 갈랐다.
같은 일을 하는 파일이 여러 개일 때 **어느 것이 살아남은 판인지**는 날짜가 말해준다.
`shock_gate` 1→5, `ionq_diag` 1→3 같은 세대열이 이렇게 드러났다.

여기에 **폐포 검사(closure check)** 를 얹었다 — 제출 집합을 정한 뒤, 그 안의 파일이
부르는 모든 로컬 import 가 집합 안에서 해결되는지 다시 전수 확인했다. 이 검사가
`quandela_v3.py` 의 `real_instances` 누락을 잡아냈다 (제출본에는 포함돼 있다).

**한계 — 이 방법이 못 보는 것.** (a) 1차 조사는 `.py` 만 훑어서 노트북
`quandela_v3_full.ipynb` 를 놓쳤다. 지금은 포함돼 있다. (b) import 그래프는 "어느 파일이
발표 자료의 어느 숫자를 만들었는가"를 모른다. D층 내부의 우선순위는 사람이 정해야 한다.

---

## A. 코어 라이브러리 — 계산 엔진 (import 전용, 진입점 없음)

이 14개가 저장소의 실제 알고리즘 전부다. 다른 모든 파일은 여기를 부른다.

| 파일 | 줄 | 피참조 | 역할 |
|---|---|---|---|
| `qs_core.py` | 604 | **<-40** | 토대. QUBO 구성 / 목적함수 / MILP 기준해 |
| `qs_data.py` | 499 | <-13 | 합성데이터 읽기 · 적합성 검사 · 조각내기 |
| `qs_ionq.py` | 335 | <-11 | 게이트(IonQ) 경로 — 회로 생성 · 기대값 · QUBO 대각 |
| `qs_bridge.py` | 144 | <-9 | qs_core(진짜 인스턴스) ↔ step 스크립트 연결, 게이지 변환 |
| `qs_classical.py` | 197 | <-7 | 고전 솔버 (greedy / MILP 비교군) |
| `qs_toy.py` | 302 | <-7 | 토큰 불필요 로컬 유틸 |
| `qs_pasqal.py` | 210 | <-5 | 아날로그(중성원자) 경로 |
| `qs_layout.py` | 514 | <-3 | 원자를 격자 구멍에 배치, 격자 친화도 |
| `qs_embed.py` | 153 | <-2 | 중성원자 배치 (가중 MDS) |
| `qs_pareto.py` | 174 | <-2 | 균형선(파레토) 도구 |
| `qs_figures.py` | 346 | <-2 | 기획서용 그래프 8개 |
| `qs_fix.py` | 80 | <-2 | `qs_core.slack_layout` 구멍 메우기 패치 |
| `qs_shock.py` | 157 | — | 장애 복구 직후 인스턴스 생성 (shock_instance.json 생산자) |
| `qsettle_common.py` | 120 | <-3 | 구세대(G층) 전용 공용 도구 — G를 버리면 같이 버림 |

## B. 진입점 — 심사자가 직접 실행하는 것

| 파일 | 줄 | 역할 |
|---|---|---|
| `qsettle_diagnose.py` | 768 | **헤드라인.** 3탐침 + PACE 처방. 문서: `README_DIAGNOSE.md` |
| `qs_run_all.py` | 714 | 통합 실행기 (전체 스테이지 → `results/`) |
| `qs_selftest.py` | 394 | 자가검사 |
| `qsrun.py` | 272 | "이것 하나만 실행하면 된다" — 평시 단축 실행 |
| `qsrun_stress.py` | 273 | 위의 스트레스(70%) 판 |
| `step0_env_check.py` | 67 | 환경/버전 점검 — 제일 먼저 실행 |
| `qs_check_files.py` | 129 | 산출 파일 저장 확인 |

## C. 클라우드 실기 경로 — 실제 QPU 제출/회수

| 파일 | 줄 | 역할 |
|---|---|---|
| `cloud2_ionq.py` | 506 | IonQ: 무료 시뮬 → 비용 견적 → 실기 |
| `ionq_launch.py` | 220 | IonQ 실기 발사 (v3). 1차 실기 `01a0134b` 생산 |
| `cloud1_pasqal.py` | 646 | Pasqal: 에뮬레이터 리허설 → 실기 |
| `cloud1_fetch.py` | 244 | 제출 배치 결과 회수 |
| `fetch_by_id.py` | 83 | job id 로 결과 직접 회수 |
| `ionq_rest.py` | 82 | IonQ REST 직접 호출 (SDK 우회) |
| `qrc_smoke.py` | 203 | **QRC2026 본선 3사 플랫폼 스모크 테스트** |

## C-2. Quandela 광자 경로 — 형식이 둘 (4)

| 파일 | 줄/셀 | 역할 |
|---|---|---|
| `quandela_v3_full.ipynb` | 24셀 | 제출 실행물. Run All. `sim:belenos` 면 크레딧 0 |
| `quandela_v3.py` | 464 | 위 노트북의 평평한 내보내기 — **코드 255줄 100% 동일** |
| `step2_quandela_local.py` | 151 | 토큰 없이 로컬. M(pi) 경계 + 고전 완전탐색 비교 |
| `step2_quandela_result.json` | — | 위의 기록된 출력 |

⚠ 앞의 둘은 `from real_instances import REAL_INSTANCES` (스크립트 288행 / 노트북 셀 10)
에 의존한다. 이 문서를 쓴 시점에는 `real_instances.py` 가 저장소에 없었으나,
**제출본에는 포함돼 있다**(12개 인스턴스). 토큰이 있으면 실기 경로가 돈다.
파일명 오타(`qundela` → `quandela`)도 있다 — 파일 13행의 실행 예시는 이미 `quandela_v3.py`.

## D. 실험 · 측정 — 본선 근거 숫자를 만든 스크립트

| 파일 | 줄 | 무엇을 재나 |
|---|---|---|
| `qs_probe2_v3.py` | 925 | 탐침 2 원인 분해 |
| `qs_coverage2.py` | 326 | 커버리지 스윕 |
| `qs_ablation.py` | 284 | E3 인코딩 어블레이션 (⚠ `qs_resource.py`와 **바이트 동일**) |
| `shock_pair.py` | 288 | 충격 쌍 후보 탐색 |
| `gridlock_scan.py` | 252 | 교착(gridlock) 스캔 v2 |
| `crossover.py` | 188 | 고전-양자 교차점 v2 |
| `ionq_shock_exp.py` | 188 | IonQ 충격 실험 (각도 은행 `ionq_shock_s30.json` 생산) |
| `q7_check.py` | 172 | Q7 점검 |
| `Tier_check.py` | 123 | 티어 판정 (미커밋) |
| `build_shock_qubo.py` | 119 | shock QUBO 생성 → `shock_qubo.npz` |
| `transplant_check.py` | 110 | 심사평 3 "절차 무수정 이식" 검증 |
| `qs_compat_classifier.py` | 133 | 호환성 분류기 (기획서 5-5) |
| `Grid2d.py` | 38 | 2D 격자 결과 |
| `pareto_check.py` | 26 | 파레토 점검 |

## E. 일회용 진단 · 게이트 스캐폴딩 — 세대별로 쌓인 것

같은 목적의 파일이 버전만 늘어난 자리. **각 계열의 마지막 버전만 남기면 된다.**

- shock 게이트 5세대: `shock_gate.py` → `shock_gate2` → `3` → `4` → `shock_gate5.py` ← 최종
- IonQ 진단 3세대: `ionq_diag.py` → `ionq_diag2` → `ionq_diag3.py` ← 최종, + `ionq_counts_probe.py`
- B2 동일성 게이트: `b2_gate_min.py` / `b2_gate_min12.py` / `b2_gate3.py` ← 최종
- flip 점검: `flipcheck.py` → `flipcheck2.py` ← 최종 (둘 다 미커밋)
- Pasqal 디버그: `diag3.py` / `diag4.py` / `dump_pasqal.py` (9줄)
- 한글명 진단: `python 1_진단.py` / `python 2_교정.py` (⚠ 후자는 `qs_shock.py`와 **바이트 동일**)

## F. 패치 스크립트 — 다른 소스를 문자열 치환으로 고치는 도구. 제출 제외

`patch_ionq_instance.py` · `patch_ionq_warm.py` · `patch_ionq_warmfix.py` ·
`patch_ionq_warmfix2.py` · `patch_shock_stage.py`

이미 대상 파일에 반영 완료됐고, 남은 `.bak_*` 4개가 그 증거다. 제출본에는 패치 결과만
있으면 되고 패치 도구는 오히려 "코드가 자기 자신을 고친다"는 인상을 준다.

## G. 구세대 스파이크 (7/23–7/31) — A~C 로 완전히 대체됨. 제출 제외

- 초기 스파이크: `Qsettle IonQ.py` · `Q-settle IonQ2.py` · `Qsettle pasqal.py` ·
  `Qsettle compare.py` · `Qsettle methods.py` · `qsettle_Toy.py` · `qsettle resource.py`
- 2세대 방법론: `qsettle_common.py` · `qsettle_ion_method_new.py` ·
  `qsettle_pasqal_method_new.py` · `qsettle_compare_new.py`
- 토큰 없이 로컬 3사 데모: `step1 pasqal local.py` · `step3 ionq local.py`
  — **예외적으로 제출 가치 있음** (심사자가 토큰 없이 재현 가능).
  `step2_quandela_local.py` 는 위 C-2 층으로 옮겼다.
- 잔여물: `TIME.py`(26줄) · `pulser Tutorial.py`(**0 바이트**) · `qs_resource.py`(중복)

---

## 제출 전 반드시 처리할 것

1. **바이트 동일 중복 2쌍** — `qs_ablation.py` == `qs_resource.py`,
   `qs_shock.py` == `python 2_교정.py`. 각각 하나만 남긴다.
2. **0 바이트 파일** — `pulser Tutorial.py` 삭제.
3. **파일명에 공백·한글** — `import` 가 불가능하고 OS 따라 깨진다. 제출본은 snake_case 로 통일.
   **(8/23 처리 완료)** `Step 0 env check.py` → `step0_env_check.py`,
   `transplant check.py` → `transplant_check.py`,
   `step2 qundela local.py` → `step2_quandela_local.py`,
   `qundela_v3.py` → `quandela_v3.py` 로 개명했고 구 이름 파일은 `_구판_보관/` 에 격리했다.
   **남은 것** — `python 1_진단.py`, `python 2_교정.py`, `step1 pasqal local.py`,
   `step3 ionq local.py`, `Qsettle IonQ.py` 등 개발 저장소 전용 파일은 그대로 두었다.
4. **미커밋 4개** — `Tier_check.py` · `flipcheck.py` · `flipcheck2.py` ·
   `qsrun_stress.py` 가 아직 git 밖에 있다.
5. **빈 디렉터리 골격** — `solvers/` `qubo/` `repair/` `eval/` `generator/`
   `experiments/` `data/` 가 만들어만 두고 비어 있다. 아래 구조의 밑그림으로 보인다.

## 제안 구조

```
qsettle/
  core/         A 층 14개 (qs_core, qs_data, qs_ionq, qs_pasqal, qs_classical, ...)
  run/          B 층 진입점 7개
  cloud/        C 층 실기 경로 8개
  experiments/  D 층 측정 스크립트 14개
  instances/    shock_instance.json, shock_stress70.json, ledger*.csv, *.npz
  results/      기존 results/ (JSON + figs 9개) 그대로
  archive/      E·F·G 층 — 이력 보존용, 심사 대상 아님
  README.md     진입점 3개와 재현 절차만
```

주의: 현재 import 는 전부 평평한 `import qs_core` 형태다. 폴더로 나누면
**A층은 한 폴더에 함께 두거나 패키지화(`core/__init__.py` + 상대 import)** 해야
깨지지 않는다.
