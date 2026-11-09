# 움직임 기반 이상탐지

- **목표** — 움직임 센서 기록을 30개씩 묶어, 평소 범위에서 크게 벗어난 값이 있는 구간을 검토 대상으로 표시
- **최종 선택** — 정해진 규칙으로 구간마다 점수를 계산하고, 점수가 기준값(약 2.24) 이상이면 경보 표시
- **최종 평가** — 한 시점의 큰 변화와 여러 시점에 걸친 수준 변화를 주로 평가. 변화를 넣은 구간 285개 중 165개를 찾았고(57.89%), 변화를 넣지 않은 구간 285개 중 133개에서도 경보 발생(46.67%). 움직임이 오르내리는 폭이 커진 경우는 별도로 평가
- **평가 범위** — 센서 기록에 일부러 넣은 변화를 얼마나 잘 찾는지 평가. 실제 위험 상황이었는지 확인할 근거가 부족해 환자 위험 여부는 평가에서 제외

## 학습 방향 전환

- **초기 계획** — 실제 파형을 수동 검토해 정상·이상·판단 불가를 구분하고 모델 평가에 활용. 신뢰할 수 있는 판정 확보 시 위험 라벨 기반 학습 검토
- **입력 4개** — 움직임지수(현재 수준), MA3(최근 수준), 잔차(평균과의 차이), 차분(직전 대비 변화)
- **라벨링 보류** — 시험 검토에서 주변과 비슷한 변동이 반복됐고, 뚜렷한 순간 급증도 몸 돌리기 같은 일상 동작과 구분할 근거 부족
- **전환 방향** — 확정 정상·이상 라벨 없이 원본 Train에서 비지도·자기지도 학습. 실제 파형은 점수 해석에 활용하고, 정량 평가는 변형 여부가 알려진 실험으로 진행

![급격한 상승 구간의 실제 센서 파형. 음영은 30시점 검토 구간](results/detection_goal_and_evaluation/figures/waveform_peak.png)

*검토 구간 끝에서 큰 급증과 바로 다음 시점의 복귀 관찰. 파형으로 변화 형태를 확인했으나 동작 원인은 미확정.*

## 모델과 평가 설계

| 방법 | 선택 이유와 구현 |
| --- | --- |
| 규칙 기반 | 학습 없이 비교할 기준점. 변수 간 척도를 맞춘 뒤 유효값의 **최대 절댓값**으로 큰 상승·하락을 모두 반영하고, 짧은 변화를 윈도우 평균으로 희석하지 않도록 설계 |
| Isolation Forest | 라벨 없이 흔치 않은 통계 조합을 찾는 비지도 후보. 윈도우별 요약 특성 28개로 `scikit-learn` 구현을 원본 Train에서 학습 |
| Conv1D Autoencoder | 시점 순서를 보존해 국소 움직임 패턴을 복원하는 자기지도 후보. Keras 공개 예제의 구조를 참고해 PyTorch로 구현하고, 일부 관측을 가린 뒤 원래 값을 복원하도록 프로젝트 자료에서 학습 |

- **공통 비교 단위** — 모든 방법에 같은 30시점 윈도우·마스크·실험 라벨 적용, 윈도우당 점수 1개
- **통제된 변형** — 동일 구간의 미변형본(0)과 변형 복사본(1)을 비교. 움직임지수만 변형한 뒤 파생 변수 재계산
- **평가 구분** — 단일 급증·수준 변화는 주 평가, 생성 성공 건수가 적은 변동 폭 증가는 보조 평가
- **분할 유지** — 기존 환자·장비 그룹 분할 유지. Train은 원본 학습, Validation은 임계값·모델 선택, Test는 확정 후 평가
- [평가 설계 상세·변형 예시·모델 출처](docs/evaluation_protocol.md) · [평가 자료 설정](results/evaluation_dataset/latest/dataset_config.json)

## 첫 제출 이후의 변경

| 단계 | 선택 기준 | 규칙 모델의 Validation 주 평가 |
| --- | --- | --- |
| 첫 제출 | 변형 유형별 F1 평균 최대 | 오탐률 96.14%, 미탐률 1.75% |
| 오탐 제한 | 주 평가 유형별 오탐률 5% 이하 | 오탐률 3.16%, 미탐률 95.79% |
| 최종 | 통합 오탐률과 미탐률 중 큰 값 최소화 | 오탐률 43.86%, 미탐률 43.51% |

- **초기 결과** — F1 기준에서 경보가 지나치게 많아졌고, 5% 상한에서는 대부분의 변형을 놓침
- **중간 검토** — 임계값별 추가 경보와 추가 탐지 건수를 비교. 경보 검토 용량을 확인할 수 있을 때 적용할 선택 방식으로 검토
- **최종 결정** — 운영상 처리 가능한 경보량이 정해지지 않아 세 방법에 동일한 균형 기준 적용. 초기 완전연결 Autoencoder는 시계열 구조를 활용하는 Conv1D 후보로 교체
- [첫 제출 비교표](results/model_comparison/latest/validation_comparison.csv) · [5% 상한 결과](results/rule_baseline/fpr_05/validation_type_metrics.csv) · [경보량 검토 후보](results/model_comparison/tradeoff_candidates/rule_threshold_candidates.csv)

![세 방법의 Validation 임계값별 오탐률과 미탐률. 점은 각 방법의 선택 임계값](results/model_comparison/figures/validation_error_tradeoff.png)

## 최종 결과와 산출물

- **Validation** — 두 오류율 중 큰 값이 규칙 기반 **43.86%**, Conv1D **46.32%**, Isolation Forest **46.67%**로 규칙 기반 선택
- **Test 주 평가** — 변형 285개 중 165개 탐지·120개 미탐, 미변형 285개 중 133개 경보. 높은 오탐과 미탐이 남아 운영 성능 판단에는 추가 검증 필요
- **추론 검증** — 표준화된 윈도우와 유효값 마스크를 입력해 Test 630개의 점수·경보 완전 재현

![선택 모델의 Test 통합 및 유형별 오탐률과 미탐률](results/inference_pipeline/figures/test_error_rates.png)

| 단계 | 노트북 | 주요 결과 |
| --- | --- | --- |
| 01 목표·파형 검토 | [탐지 목표와 평가 설계](01_detection_goal_and_evaluation.ipynb) | [설계 설정](results/detection_goal_and_evaluation/latest/design_config.json) |
| 02 평가 자료 | [변형 자료 생성](02_evaluation_dataset.ipynb) | [생성 이력](results/evaluation_dataset/latest/generation_log.csv) |
| 03 기준 모델 | [규칙 기반 모델](03_rule_baseline.ipynb) | [규칙·임계값](results/rule_baseline/balanced/baseline_config.json) |
| 04 AI 후보 | [비지도·자기지도 모델](04_ai_models.ipynb) | [Isolation Forest 설정](results/ai_models/isolation_forest/balanced/model_config.json) · [Conv1D 설정](results/ai_models/conv1d_autoencoder/balanced/model_config.json) |
| 05 모델 선택 | [Validation 비교](05_model_comparison_and_selection.ipynb) | [비교표](results/model_comparison/balanced/validation_comparison.csv) · [선택 설정](results/model_comparison/balanced/selection_config.json) |
| 06 최종 평가 | [Test 평가·추론](06_inference_pipeline.ipynb) | [주 평가표](results/inference_pipeline/balanced/test_primary_metrics.csv) · [유형별 평가표](results/inference_pipeline/balanced/test_type_metrics.csv) · [추론 코드](results/inference_pipeline/balanced/rule_inference.py) |
