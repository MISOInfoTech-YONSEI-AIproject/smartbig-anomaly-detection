# 움직임 기반 이상탐지

- **목표** — 움직임 센서 기록을 30개씩 묶어, 평소 범위에서 크게 벗어난 값이 있는 구간을 검토 대상으로 표시
- **최종 선택** — 정해진 규칙으로 구간마다 점수를 계산하고, 점수가 기준값(약 2.24) 이상이면 경보 표시
- **최종 평가** — 한 시점의 큰 변화와 여러 시점에 걸친 수준 변화를 주로 평가. 변화를 넣은 구간 285개 중 165개를 찾았고(57.89%), 변화를 넣지 않은 구간 285개 중 133개에서도 경보 발생(46.67%). 움직임이 오르내리는 폭이 커진 경우는 별도로 평가
- **평가 범위** — 센서 기록에 일부러 넣은 변화를 얼마나 잘 찾는지 평가. 실제 위험 상황이었는지 확인할 근거가 부족해 환자 위험 여부는 평가에서 제외

## 학습 방향 전환

- **초기 계획** — 실제 움직임지수 파형을 직접 보고 구간을 정상·이상·판단 불가로 나눠 모델 평가에 활용하려 함. 실제 위험 여부를 신뢰할 수 있게 확인한 경우에는 그 판정을 학습용 정답으로 쓰는 방법도 검토
- **입력값 4개**
  - 움직임지수 — 현재 시점의 움직임 값
  - MA3 — 현재와 직전 두 시점의 움직임지수 평균
  - 잔차 — 현재 움직임지수에서 MA3를 뺀 값
  - 차분 — 현재 움직임지수에서 직전 시점의 움직임지수를 뺀 값
- **라벨링 보류** — 파형에서 비슷한 오르내림이 반복됨. 값이 크게 치솟는 순간도 있었지만, 몸을 돌리는 것과 같은 일상 동작에서도 생길 수 있어 파형만으로 이상 여부를 판단하기 어려웠음
- **학습 방향 변경** — 사람이 붙인 정상·이상 정답 없이 원본 학습 자료를 사용할 수 있는 비지도 학습과 자기지도 학습을 선택
- **평가 방식 변경** — 원본 센서 기록을 복사해 급증이나 수준 변화 등을 일부러 넣고, 모델이 그 변화를 얼마나 잘 찾아내는지 확인

![급격한 상승 구간의 실제 센서 파형. 음영은 30시점 검토 구간](results/detection_goal_and_evaluation/figures/waveform_peak.png)

*검토 구간 끝에서 움직임지수가 크게 올랐다가 다음 시점에 내려갔음. 어떤 동작이 이 변화를 일으켰는지는 파형만으로 확인하기 어려웠음.*

## 모델과 평가 설계

| 방법 | 선택 이유와 적용 방식 |
| --- | --- |
| 규칙 기반 | 학습 없이 쓸 수 있는 비교 기준. 한 구간의 네 가지 입력값을 같은 기준으로 맞춘 뒤, 가장 크게 벗어난 값 하나로 구간 점수를 계산 |
| Isolation Forest | 정상·이상 정답 없이 흔하지 않은 움직임 구간을 찾기 위해 선택. 구간마다 평균, 최댓값 등 28개 요약값을 만들고 `scikit-learn`의 모델을 원본 학습 자료로 학습 |
| Conv1D Autoencoder(1차원 합성곱 오토인코더) | 시간 순서에 따른 움직임 패턴을 활용하기 위해 선택. Keras 공개 예제의 구조를 참고해 PyTorch로 구현하고, 일부 값을 가린 뒤 원래 값을 복원하도록 학습 |

- **공통 비교 기준** — 세 방법에 같은 30개 기록과 유효값 표시를 제공하고, 구간마다 점수 하나를 계산. 점수가 기준값 이상이면 경보 표시
- **평가용 데이터** — 같은 구간의 원본과 일부러 변화를 넣은 복사본을 비교. 원본은 `0`, 변화를 넣은 복사본은 `1`로 표시하고, 움직임지수를 바꾼 뒤 MA3·잔차·차분도 다시 계산
- **주 평가** — 한 시점의 급증과 여러 시점에 걸친 움직임 수준의 변화를 합쳐 비교. 두 유형은 검증·최종 평가 자료에서 각각 290쌍, 280쌍 확보
- **보조 평가** — 움직임이 오르내리는 폭을 키운 경우를 별도로 평가. 값의 범위를 지키며 변형할 수 있는 구간이 적어 69쌍만 확보했고, 모델과 경보 기준을 고를 때는 제외
- **데이터 분할** — 기존 환자·장비 그룹 분할을 유지. 학습용(Train)은 모델 학습, 검증용(Validation)은 모델과 경보 기준 선택, 최종 평가용(Test)은 선택한 방법의 성능 확인에 사용
- [평가 설계 상세·변형 예시·모델 출처](docs/evaluation_protocol.md) · [평가 자료 설정](results/evaluation_dataset/latest/dataset_config.json)

## 첫 제출 이후의 변경

| 단계 | 경보 기준값을 고른 방법 | 규칙 모델의 검증 결과 |
| --- | --- | --- |
| 첫 제출 | 단일 급증과 수준 변화의 F1 점수를 각각 계산하고, 두 점수의 평균이 가장 높은 기준값 선택 | 오탐률 96.14%, 미탐률 1.75% |
| 오탐 제한 | 단일 급증과 수준 변화에서 오탐률이 각각 5% 이하인 기준값만 남기고, 그중 평균 F1이 가장 높은 기준값 선택 | 오탐률 3.16%, 미탐률 95.79% |
| 최종 | 두 변형 유형의 결과를 합쳐 오탐률과 미탐률을 계산한 뒤, 두 오류율 중 더 큰 값이 가장 낮은 기준값 선택 | 오탐률 43.86%, 미탐률 43.51% |

- **첫 제출** — F1은 변화를 얼마나 많이 찾았는지와 경보가 얼마나 정확했는지를 함께 보는 점수. 이번 검증 자료에서는 경보 기준값을 낮춰 더 많은 변화를 찾았을 때 F1이 높아졌음. 그 결과 세 방법 모두 미탐률은 낮았지만, 변화를 넣지 않은 구간에도 경보가 많이 울려 오탐률이 90%를 넘었음
- **오탐 제한** — 잘못 울리는 경보를 줄이기 위해 주 평가의 두 변형 유형에 각각 오탐률 5% 상한을 적용. 세 방법 모두 이 조건을 충족했지만, 변화를 넣은 구간의 90% 이상을 놓쳤음
- **중간 검토** — 경보 기준값을 여러 단계로 바꿔 가며, 기준값을 낮출 때 변화를 몇 건 더 찾고 잘못 울리는 경보가 몇 건 더 늘어나는지 비교
- **최종 결정** — 이번 검증에서 비교한 기준값에서는 오탐률과 미탐률을 모두 낮게 유지하기 어려웠음. 실제로 검토할 수 있는 경보 건수가 정해지지 않아, 두 오류율 중 어느 한쪽이 지나치게 높아지는 것을 줄이는 기준을 세 방법에 공통 적용
- **모델 변경** — 첫 제출에서는 30개 시점의 값을 한 줄로 펼쳐 완전연결 Autoencoder에 입력. 이후 급증이나 수준 변화처럼 이웃한 시점 사이에서 나타나는 패턴을 더 직접적으로 살펴보기 위해 Conv1D Autoencoder로 교체
- [첫 제출 비교표](results/model_comparison/latest/validation_comparison.csv) · [5% 상한 결과](results/rule_baseline/fpr_05/validation_type_metrics.csv) · [경보량 검토 후보](results/model_comparison/tradeoff_candidates/rule_threshold_candidates.csv)

![세 방법의 Validation 임계값별 오탐률과 미탐률. 점은 각 방법의 선택 임계값](results/model_comparison/figures/validation_error_tradeoff.png)

## 최종 결과와 산출물

| 방법 | 검증 오탐률 | 검증 미탐률 |
| --- | ---: | ---: |
| 규칙 기반 | 43.86% | 43.51% |
| Conv1D Autoencoder | 45.26% | 46.32% |
| Isolation Forest | 46.67% | 45.61% |

- **최종 선택** — 검증 자료에서 두 비율 중 더 큰 값이 가장 낮았던 규칙 기반 방법 선택. 경보 기준값은 약 `2.24`
- **최종 평가** — 변화를 넣은 285개 구간 중 165개를 찾았고 120개를 놓침. 변화를 넣지 않은 285개 구간 중 133개에서도 경보가 울림
- **코드 확인** — 저장한 추론 코드에 같은 평가 구간 630개를 다시 넣었을 때, 기존과 동일한 점수와 경보 결과가 나오는지 확인

![최종 평가의 전체 및 변형 유형별 오탐률과 미탐률](results/inference_pipeline/figures/test_error_rates.png)
*그림은 검증(Validation)에서 정한 경보 기준을 최종 평가(Test) 자료에 적용한 결과다. 주 평가 전체의 오탐률은 46.67%, 미탐률은 42.11%이며, 그래프에는 소수점 첫째 자리까지 표시했다.*

[검증 비교표](results/model_comparison/balanced/validation_comparison.csv) · [최종 평가표](results/inference_pipeline/balanced/test_primary_metrics.csv) · [추론 코드](results/inference_pipeline/balanced/rule_inference.py)

| 단계 | 노트북 | 주요 결과 |
| --- | --- | --- |
| 01 목표·파형 검토 | [탐지 목표와 평가 설계](01_detection_goal_and_evaluation.ipynb) | [설계 설정](results/detection_goal_and_evaluation/latest/design_config.json) |
| 02 평가 자료 | [변형 자료 생성](02_evaluation_dataset.ipynb) | [생성 이력](results/evaluation_dataset/latest/generation_log.csv) |
| 03 기준 모델 | [규칙 기반 모델](03_rule_baseline.ipynb) | [규칙·임계값](results/rule_baseline/balanced/baseline_config.json) |
| 04 AI 후보 | [비지도·자기지도 모델](04_ai_models.ipynb) | [Isolation Forest 설정](results/ai_models/isolation_forest/balanced/model_config.json) · [Conv1D 설정](results/ai_models/conv1d_autoencoder/balanced/model_config.json) |
| 05 모델 선택 | [Validation 비교](05_model_comparison_and_selection.ipynb) | [비교표](results/model_comparison/balanced/validation_comparison.csv) · [선택 설정](results/model_comparison/balanced/selection_config.json) |
| 06 최종 평가 | [Test 평가·추론](06_inference_pipeline.ipynb) | [주 평가표](results/inference_pipeline/balanced/test_primary_metrics.csv) · [유형별 평가표](results/inference_pipeline/balanced/test_type_metrics.csv) · [추론 코드](results/inference_pipeline/balanced/rule_inference.py) |

## 한계

- **평가 범위** — 센서 기록에 직접 넣은 변화를 찾아내는지 평가함. 실제 환자의 위험 여부를 확인할 자료가 부족해, 실제 위험 상황을 얼마나 잘 찾는지는 확인하지 못함
- **경보 기준** — 이번 실험에서는 변화를 넣지 않은 구간의 46.67%에서 경보가 울렸고, 변화를 넣은 구간의 42.11%를 놓침. 현장에 적용하려면 실제 기록에서 하루 경보 건수와 놓친 위험 사례를 별도로 확인해야 함
