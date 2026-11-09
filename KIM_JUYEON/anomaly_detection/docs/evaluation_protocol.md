# 평가 설계 및 모델 선택 근거

[README로 돌아가기](../README.md)

## 실제 파형 검토

- **시험 검토** — Validation의 서로 다른 환자 3명에서 30시점 구간을 하나씩 추출하고 주변 기록과 비교
- **추가 검토** — 움직임지수가 약 1.0까지 상승한 사례에서 다음 관측의 복귀와 잔차·차분의 반응 확인
- **판정 보류** — 큰 변화의 원인을 파형만으로 구분하기 어려워 정상·이상 판정 보류. 변형 실험의 라벨은 이 수동 검토 결과와 독립적으로 생성
- [시험 파형 1](../results/detection_goal_and_evaluation/figures/waveform_review_01.png) · [시험 파형 2](../results/detection_goal_and_evaluation/figures/waveform_review_02.png) · [시험 파형 3](../results/detection_goal_and_evaluation/figures/waveform_review_03.png) · [급증 추가 검토](../results/detection_goal_and_evaluation/figures/waveform_peak.png)

## 통제된 변형

| 유형 | 생성 조건 | Validation / Test 성공 쌍 |
| --- | --- | --- |
| 단일 급증 | 1시점에 ±0.15·0.30·0.45 | 144 / 146 |
| 수준 변화 | 3·5·10시점에 ±0.10·0.20·0.30 | 141 / 139 |
| 변동 폭 증가 | 5·10시점의 평균 대비 편차를 1.5·2·3배 확대 | 39 / 30 |

- **변형 전후 비교** — 같은 윈도우를 쌍으로 유지해 기본 움직임과 결측 조건을 공유. Train의 표준화 설정을 두 입력에 동일하게 적용
- **생성 제약** — 연속 유효 구간에서만 변형. 움직임지수 범위 0~1 유지 및 실제 값 변화 확인. 전체 배정 870건 중 639건 성공
- **주·보조 분리** — 변동 폭 증가는 생성 성공 건수가 적어 보조 평가로 분리. 지표는 성공한 변형 조건에 한정
- **분할별 규모** — Validation 324쌍(648개), Test 315쌍(630개). 주 평가 각 285쌍
- [평가 자료 설정](../results/evaluation_dataset/latest/dataset_config.json) · [Train 표준화 설정](../results/evaluation_dataset/latest/normalization_config.json) · [변형 생성 이력](../results/evaluation_dataset/latest/generation_log.csv)

![Validation 자료의 변형 유형별 미변형·변형 움직임지수 예시. 주황 점은 변경 위치](../results/evaluation_dataset/figures/controlled_transformations.png)

*유형별로 유효 시점이 많고 변화가 잘 보이는 설명용 예시 한 쌍씩 선택.*

## 모델 구현 출처

- **규칙 기반** — 프로젝트에서 정의한 점수. 표준화된 유효값의 절댓값 최댓값을 사용해 한 시점의 큰 변화도 반영. 미변형 구간의 큰 값이나 센서 잡음에도 민감. [점수·임계값 설정](../results/rule_baseline/balanced/baseline_config.json)
- **Isolation Forest** — `sklearn.ensemble.IsolationForest` 사용. 변수별 요약 통계 7개씩 총 28개를 입력해 원본 Train으로 학습. 집계 특성은 윈도우의 시점 순서를 직접 보존하지 않음. [공식 구현 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) · [저장 설정](../results/ai_models/isolation_forest/balanced/model_config.json)
- **Conv1D Autoencoder** — Keras 공개 예제의 합성곱 복원 구조를 참고. 마스크를 받는 PyTorch 구조로 구현하고 가중치는 원본 Train에서 학습. 원래 유효값 일부를 가린 뒤 관측값 자체를 복원 목표로 활용. 추론 점수는 유효 위치의 평균 제곱 복원 오차. [Keras 공개 예제](https://keras.io/examples/timeseries/timeseries_anomaly_detection/) · [저장 설정](../results/ai_models/conv1d_autoencoder/balanced/model_config.json) · [학습 이력](../results/ai_models/conv1d_autoencoder/balanced/training_history.csv)

## 임계값과 지표 해석

- **선택 방식** — Validation의 두 주 평가 유형을 합산하고, 임계값별 `max(오탐률, 미탐률)`을 비교. 동률이면 미탐률이 낮은 후보, 다시 동률이면 높은 임계값 우선
- **오탐률** — 미변형 표본 중 경보가 발생한 비율. 첫 제출 274/285, 5% 상한 실험 9/285, 최종 Validation 125/285
- **미탐률** — 변형 표본 중 경보를 놓친 비율. 첫 제출 5/285, 5% 상한 실험 273/285, 최종 Validation 124/285
- **운영 해석** — 경보 검토량을 정하는 방안은 후보 비교에 활용. 실제 허용 경보량은 미설정이며 Test 지표는 통제된 변형에 한정
- [규칙 임계값 탐색](../results/rule_baseline/balanced/threshold_search.csv) · [Isolation Forest 임계값 탐색](../results/ai_models/isolation_forest/balanced/threshold_search.csv) · [Conv1D 임계값 탐색](../results/ai_models/conv1d_autoencoder/balanced/threshold_search.csv)

## 최종 추론 재현

- **입력** — 기존 Train 설정으로 표준화한 `(윈도우 수, 30, 4)` 배열과 같은 형태의 유효값 마스크. 변수 순서는 `motion_index`, `motion_ma3`, `motion_residual_ma3`, `motion_delta1`
- **출력** — 구간별 점수·경보·유효값 개수. 유효값 0개는 판정 불가
- **재현** — [06번 노트북](../06_inference_pipeline.ipynb)에서 [추론 코드](../results/inference_pipeline/balanced/rule_inference.py)와 [추론 설정](../results/inference_pipeline/balanced/inference_config.json)으로 기존 Test 점수·경보 확인
- **자료 준비** — 06번 실행에는 기존 `results/`의 평가 배열·모델 설정 필요. 02번부터 평가 자료를 새로 만들 경우 별도로 보관한 `data/patient_model_dataset.csv` 필요
- [Test 윈도우별 점수·경보](../results/inference_pipeline/balanced/test_predictions.csv) · [Test 유형별 성능표](../results/inference_pipeline/balanced/test_type_metrics.csv)
