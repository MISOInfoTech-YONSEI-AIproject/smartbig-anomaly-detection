# 한국 시간과 시간순 데이터 분리

시간대가 없는 시각도 한국 시간(Asia/Seoul, UTC+9)으로 해석했습니다. 시계 값에 9시간을 더한 것이 아니라 시간대를 붙였습니다. 원문의 KST 표기와 이번 가정은 구분했으며 공식 시간대·시각 역할은 아직 기업 확인이 필요합니다. 원문은 cleaned/, 한국 시간 표는 kst/에 남깁니다.

먼저 키 오류·모호한 날짜를 보관하고, 나머지 기록의 중복을 비교했습니다. 사용할 값이 같으면 한 건을 남기고 다르면 그룹을 격리한 뒤 시간순으로 분리했습니다. [실제 입력 정제 기준](cleaning_report.md)을 먼저 확인하세요. 모션이 주 입력이며 게이트웨이 관측표는 참고용입니다.

고유 시각을 정렬해 앞 60%·다음 20%·마지막 20%로 나눴습니다. 검증 경계는 2026-06-05T06:30:00+09:00, 평가 경계는 2026-06-06T16:40:00+09:00입니다. 행 수·환자 수의 비율과는 다릅니다. 같은 시각은 환자·센서가 달라도 한 구간에만 넣습니다.

학습 데이터는 모델이 패턴을 배우는 데, 검증 데이터는 모델과 설정을 고르는 데, 평가 데이터는 마지막 성능 확인에 사용합니다. 이번에는 이 세 자료를 나누는 것까지 했으며 모델을 학습하거나 성능을 계산하지는 않았습니다.

|센서|학습|검증|평가|
|---|---:|---:|---:|
|gateway|88,589|31,298|28,992|
|motion|89,177|31,571|29,185|

환자·시각을 확인할 수 없는 기록, 날짜가 불분명한 기록, 서로 다른 값이 충돌한 기록, 같은 값의 반복으로 줄인 기록은 정제 단계에서 따로 셉니다. 그 뒤 경계 앞뒤 3분을 제외합니다. 나중에 연속된 과거 기록으로 입력을 만들 때 서로 다른 구간이 너무 가까이 붙지 않게 하기 위한 초기 설정입니다. 앞으로 몇 분의 과거를 보고 몇 분 뒤를 예측할지 정하면 이 간격도 다시 정해야 합니다. `cleaning_counts.csv`와 `split_exclusions.csv`는 서로 다른 단계의 수치이므로 같은 항목을 두 번 빼지 않습니다.

학습과 평가에 동시에 포함된 환자는 두 센서 모두 0명입니다. 학습·검증에는 17명, 검증·평가에는 게이트웨이 15명·모션 16명이 겹칩니다. 시간순으로 나눈 결과이지 환자가 전혀 겹치지 않게 나눈 결과는 아닙니다. 같은 환자의 미래를 예측할지, 처음 보는 환자에게도 적용할지는 따로 정해야 합니다. 실제 위험을 나타내는 정답 연결과 모델 학습·성능 평가는 아직 하지 않았습니다.

![시간순 관측 수](../sample_results/figures/16_temporal_split.png)

[분할 수치](../sample_results/summary/split_counts.csv) · [정제 집계](../sample_results/summary/cleaning_counts.csv) · [분할 제외](../sample_results/summary/split_exclusions.csv) · [환자 겹침](../sample_results/summary/patient_overlap.csv) · [설정](../sample_results/summary/split_config.json)

전체 실행은 `python run_analysis.py --data-dir data/raw --output-dir results_private`입니다. 기존 원문 보존 표에 새 단계만 적용하려면 `python prepare_learning.py --data-dir results_private/cleaned --output-dir results_private`를 사용합니다. `--train-fraction`, `--validation-fraction`, `--embargo-seconds`로 설정을 바꿀 수 있습니다. `--eda-only`는 원래 기본 EDA만 실행합니다.

상세 표·분할 인덱스·입력 행렬은 learning/private/에 생성하며 공유하지 않습니다. 새 구성의 Colab 전체 실행은 미확인입니다.
