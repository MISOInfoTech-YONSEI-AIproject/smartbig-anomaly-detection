# 한국 시간과 시간순 데이터 분리

시간대가 없는 시각도 한국 시간(Asia/Seoul, UTC+9)으로 해석했습니다. 시계 값에 9시간을 더한 것이 아니라 시간대를 붙였습니다. 원문의 KST 표기와 이번 가정은 구분했으며 공식 시간대·시각 역할은 아직 기업 확인이 필요합니다. 원문은 cleaned/, 한국 시간 표는 kst/에 남깁니다.

먼저 키 오류·모호한 날짜를 보관하고, 나머지 기록의 중복을 비교했습니다. 사용할 값이 같으면 한 건을 남기고 다르면 그룹을 격리한 뒤 시간순으로 분리했습니다. [실제 입력 정제 기준](cleaning_report.md)을 먼저 확인하세요. 모션이 주 입력이며 게이트웨이 관측표는 참고용입니다.

고유 시각을 정렬해 앞 60%·다음 20%·마지막 20%로 나눴습니다. 검증 경계는 2026-06-05T06:30:00+09:00, 평가 경계는 2026-06-06T16:40:00+09:00입니다. 행 수·환자 수의 비율과는 다릅니다. 같은 시각은 환자·센서가 달라도 한 구간에만 넣습니다.

|센서|학습|검증|평가|
|---|---:|---:|---:|
|gateway|88,589|31,298|28,992|
|motion|89,177|31,571|29,185|

키 오류·모호한 날짜·충돌·동일값 초과 중복은 정제 단계에서 별도로 기록합니다. 그 뒤 경계 앞뒤 3분을 분할에서 제외합니다. `cleaning_counts.csv`와 `split_exclusions.csv`는 서로 다른 단계의 수치이므로 원래 행 수에서 같은 항목을 두 번 빼지 않습니다. 경계 여유 시간은 향후 입력 창·예측 지평에 맞춰 다시 정해야 합니다.

이번 결과에서 train/test 공통 환자는 두 센서 모두 0명입니다. train/validation은 17명, validation/test는 게이트웨이 15명·모션 16명이 겹칩니다. 순수 환자 그룹 분할이나 동일 환자의 미래 예측 평가라고 확정하지 않습니다. 시간순 관측 분리와 입력 생성까지이며 실제 위험 라벨·모델 학습·성능 평가는 없습니다.

![시간순 관측 수](../sample_results/figures/16_temporal_split.png)

[분할 수치](../sample_results/summary/split_counts.csv) · [정제 집계](../sample_results/summary/cleaning_counts.csv) · [분할 제외](../sample_results/summary/split_exclusions.csv) · [환자 겹침](../sample_results/summary/patient_overlap.csv) · [설정](../sample_results/summary/split_config.json)

전체 실행은 `python run_analysis.py --data-dir data/raw --output-dir results_private`입니다. 기존 원문 보존 표에 새 단계만 적용하려면 `python prepare_learning.py --data-dir results_private/cleaned --output-dir results_private`를 사용합니다. `--train-fraction`, `--validation-fraction`, `--embargo-seconds`로 설정을 바꿀 수 있습니다. `--eda-only`는 원래 기본 EDA만 실행합니다.

상세 표·분할 인덱스·입력 행렬은 learning/private/에 생성하며 공유하지 않습니다. 새 구성의 Colab 전체 실행은 미확인입니다.
