# Q-Settle 가상 데이터 — 공유 폴더

> **[제출본 배치 안내 — 2026-08-23]** 이 제출본에서는 아래 표의 `가상데이터/`
> 폴더를 두지 않았다. 최종 산출물 `Main_Data_Outage_Stress_Combined.csv` 는
> **제출본 루트에 이미 있어** 중복을 피했고(원본과 md5 동일),
> `원천데이터/` 는 이 폴더 바로 아래로 한 단계 올렸다.
> 나머지 서술은 원본 그대로다. 전체 안내는 제출본 루트의 `DATA_ORIGIN.md` 를 보라.

이 폴더는 `E:\0815_가상데이터` 작업 전체 중 공유가 필요한 산출물만 추려 코드/보고서/가상데이터 3개로 정리한 것이다.

## 구성

| 폴더 | 내용 |
|---|---|
| `코드/` | 가상 데이터 생성부터 장애·충격 시나리오 추가까지, 보고서가 설명하는 파이프라인 코드 14개 (아래 3단계 하위 폴더로 구분) |
| `보고서/` | 최종 작업 보고서(`가상데이터_정리.pdf`, 원본 `작업보고서.md`)와 보고서 삽입 차트(`assets/`) |
| `가상데이터/` | 최종 산출물 `Main_Data_Outage_Stress_Combined.csv`(장애+충격 30/50/70% 통합, 94,329행)와, 그 데이터를 만들 때 사용한 원천데이터(`원천데이터/`) |

## 코드 구성 — 역할별 3단계

| 하위 폴더 | 역할 | 파일 |
|---|---|---|
| `코드/1차_가상데이터_생성/` | 실데이터 통계로 최초의 가상 원장을 만든 콜랩 노트북(참고용, 이후 단계는 재실행 없이 이어받음) | `qsettle_datagen_colab.py` |
| `코드/2차_가상데이터_생성/` | 1차 산출물을 재현·보강하고, 장애·충격까지 결합해 최종 데이터를 만드는 코드 | `config.py`, `generate_ledger.py`, `full_ledger_stress.py`, `final_virtual_scenario.py` |
| `코드/테스트/` | 새 데이터를 만들지 않고 기존 산출물이 맞는지 확인하는 코드 | `validate.py`, `cut_instances.py`, `adapter_to_team_format.py`, `_team_qsettle_core_ref.py`, `ecb183_stress_validation.py`, `check_preprocessing.py`, `verify_stress.py`, `balance_and_compare.py`, `cut_instances_on_stress.py` |

## 실행 순서 (재현 시)

1. `1차_가상데이터_생성/qsettle_datagen_colab.py` — 1차 가상 원장 생성
2. `2차_가상데이터_생성/config.py` + `generate_ledger.py` — 평시 기준 원장 재현·보강
3. `테스트/validate.py` — 원본 대비 검증
4. `테스트/cut_instances.py` + `adapter_to_team_format.py` + `_team_qsettle_core_ref.py` — 팀 파이프라인 교차검증
5. `테스트/ecb183_stress_validation.py` → `2차_가상데이터_생성/full_ledger_stress.py` — 충격(담보가치 30/50/70%) 단독 적용 및 검증
6. `테스트/check_preprocessing.py` / `verify_stress.py` / `balance_and_compare.py` / `cut_instances_on_stress.py` — 품질·정합성 검증
7. `2차_가상데이터_생성/final_virtual_scenario.py` — 장애+충격을 결합한 **최종 시나리오 생성기** (`가상데이터/`의 산출물을 만드는 스크립트)

각 스크립트는 이전 단계 산출물을 입력으로 받으므로, 처음부터 재현하려면 위 순서대로 실행해야 한다. 자세한 설명·수치·해석은 `보고서/가상데이터_정리.pdf`를 참고.

## 가상데이터/원천데이터 — 생성에 사용한 원천 데이터

| 파일 | 무슨 데이터인가 | 쓰임 |
|---|---|---|
| `한은금융망_25173101.csv` | 한국은행이 발표한 한은금융망(원화자금이체) 월별 집계 통계(1995.01~2026.06) | 은행 구성·거래집중도·금액분포 등 통계적 성격의 원천 실데이터 (보고서 "2. 사용 데이터 분석" 참고) |
| `virtual_ledger_2026-07-01_seed20260726.csv` | 위 실데이터 성격을 반영해 만든 1차 가상 원장(130개 은행, 33,000건, 913.06조원) | `코드/2차_가상데이터_생성/config.py`의 `[측정]` 파라미터(유동성 소요 비율, 꼬리분포 등)를 실제로 집계해 뽑아낸 원본 — 이 파일 없이는 config.py 상수의 출처를 재확인할 수 없음 |
| `ecbop183.en.pdf` | ECB Occasional Paper No.183, *Stress-testing of liquidity risk in TARGET2* | "충격(Stress)" 담보가치 충격 30/50/70% 방법론과 "지급여력" 정의의 근거 |
| `how-has-the-liquidity-saving-mechanism...chaps.pdf` | Davey & Gray(2014), Bank of England Quarterly Bulletin | "일중 유동성 요구량(Peak Net Debit)" 정의의 근거 |
| `2025년도 지급결제보고서(2026년 4월).pdf` | 한국은행 연간 지급결제 시스템 통계 보고서 | 총량 앵커 후보로 검토(채택은 안 함, 보고서 "2. 사용 데이터 분석" 참고) |
| `Q-Settle_가상데이터_생성_보고서.pdf` | 팀이 `virtual_ledger_2026-07-01_seed20260726.csv`를 실측 분석해 작성한 자체 보고서 | `config.py`의 `[측정]` 파라미터가 이 보고서의 어느 분석에서 나왔는지 확인하는 근거 문서 |

## 정리하며 제외한 것

원본 디렉토리(`E:\0815_가상데이터`)에는 이 폴더에 없는 자료도 남아 있다(삭제하지 않았음). 제외한 이유:

- 중간·초안 산출물(장애/충격 단계별 CSV, 인스턴스 절단 JSON, 검증 로그 등) — 재현 가능하고 최종본이 아니라서 제외
- 근거 문서가 없는 것으로 확인돼 폐기된 `ecb_like`/`boe_like` 시나리오 산출물, 폐기 초안 `combined_outage_stress.py`
- 구버전 보고서 3종(`보고서pdf/`) — 지금의 통합 보고서로 대체됨
- `__pycache__`, `desktop.ini`, 실행 로그(`.txt`) 등 빌드/시스템 부산물
- 이 프로젝트의 문서화된 파이프라인과 무관한 `qs_data.py`(의존 모듈 `qs_core`/`qs_classical` 자체가 프로젝트에 없어 현재 실행도 불가능한 별개 스크립트)
