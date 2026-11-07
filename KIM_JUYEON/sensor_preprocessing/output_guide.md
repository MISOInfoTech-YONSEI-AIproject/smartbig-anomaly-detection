# 결과 파일 안내

## 1. 폴더 및 파일 구성

- 기준 위치: KIM_JUYEON/sensor_processing
- 코드: 같은 폴더의 노트북 3개
- 결과: results 아래 단계별 latest 폴더
- 통합본 열 정의: [데이터 명세서](data_specification.md)
- latest는 재실행 시 같은 파일에 덮어쓰는 고정 경로

| 단계 | 폴더 | 주요 저장 내용 |
|---|---|---|
| 준비 | results/data_inspection_and_preparation/latest/ | 준비 데이터·설정 |
| 필터 비교 | results/filter_comparison/latest/ | 신규 필터 데이터·기존 MA3 파형·비교 표와 그림·설정 |
| 입력 점검 | results/sequence_input_checks/latest/ | 전체 점검 데이터·후보 정보·결측 및 충돌 집계·설정 |

## 2. 저장 파일별 용도

### 준비 결과

| 파일 | 내용 |
|---|---|
| prepared_dataset.parquet | 날짜·시간 변환 및 정렬 후 데이터, 180,000행·145열 |
| processing_config.json | 준비 데이터 정보와 다음 단계 계산 설정 |

### 필터 비교 결과

| 파일 | 내용 |
|---|---|
| filter_comparison_dataset.parquet | 신규 비교 열을 추가한 데이터, 180,000행·158열 |
| existing_ma3_plot_data.csv | 기존 MA3 파형에 사용한 환자의 표시값 |
| existing_ma3_waveform.png | 움직임지수·기존 MA3·잔차 그림 |
| filter_metrics.csv | 훈련 자료의 신규 필터별 비교 지표 |
| filter_metrics.png | 비교 지표의 막대그래프 |
| comparison_config.json | 계산 조건·추가 열·비교 범위 |

### 입력 점검 결과

| 파일 | 내용 |
|---|---|
| sequence_checked_dataset.parquet | 입력 구간 번호를 추가한 전체 데이터, 180,000행·159열 |
| window_metadata.csv | 후보별 위치·품질·조건 통과 여부 |
| segment_summary.csv | 구간별 후보 수와 묶음에 포함되지 않은 끝부분 시점 수 |
| window_usage_summary.csv | 전체 및 분할별 조건 통과 수·비율 |
| feature_summary.csv | 입력 변수 13개의 마스크·유효값 현황 |
| feature_window_detail.csv | 후보별·변수별 유효 시점 수와 완전 관측 여부 |
| feature_diagnostics.csv | 변수별 관측률·완전 관측·전체 결측 후보 집계 |
| completeness_summary.csv | 충돌 조건 적용 전후의 13개 변수 완전 관측 후보 수 |
| conflict_window_detail.csv | 후보별 충돌 종류와 움직임 기준 통과 여부 |
| conflict_diagnostics.csv | 충돌 종류별 영향 시점·후보 수 |
| conflict_impact_summary.csv | 움직임 기준 통과 후보의 충돌 유형별 구분 |
| sequence_check_config.json | 입력 변수·마스크·묶음 길이·이동 간격·비교 기준 |

## 3. 신규 필터 및 추가 열

| 열 | 의미 |
|---|---|
| cmp_motion_input | 신규 필터 계산에 사용하는 유효 움직임값, 무효 위치는 결측 |
| cmp_motion_valid | 신규 필터 계산 대상 여부, 1은 유효·0은 무효 |
| cmp_motion_run_id | 신규 필터 계산용 연속 구간 번호, 무효 위치는 결측 |
| cmp_motion_ma3, cmp_motion_ma5, cmp_motion_ma7 | 각 3·5·7시점 이동평균 |
| cmp_motion_ema3 | span=3, adjust=False인 지수 이동평균 |
| cmp_motion_median3 | 3시점 이동중앙값 |
| cmp_motion_residual_필터명 | 유효 움직임값 − 해당 신규 필터값 |

- 잔차 열 이름: cmp_motion_residual_ma3, cmp_motion_residual_ma5, cmp_motion_residual_ma7, cmp_motion_residual_ema3, cmp_motion_residual_median3
- 신규 필터는 관측 연속성 기준의 비교용 값
- 상태 변화만으로 계산을 초기화하지 않는 observed_run 방식 참고
- 계산 경계와 상세 설정: [comparison_config.json](results/filter_comparison/latest/comparison_config.json)의 motion_filter_plan
- 기존 motion_ma3와 신규 cmp_motion_ma3는 같은 열이나 같은 출력 위치를 보장하지 않음
- 신규 필터 열은 현재 13개 입력 후보에서 제외

- input_segment_id: 환자·split·sequence_id 변경 또는 60초가 아닌 시간 간격에서 생성한 입력 구간 번호

## 4. 30시점 후보 정보

- 길이 30시점, 이동 간격 30시점, 후보 간 중복 없음
- 후보 6,000개: Train 4,200개·Validation 900개·Test 900개
- 후보 정보는 구간의 위치와 품질 기록이며 모델 입력 배열은 미생성
- 전체 점검 데이터에서 후보를 찾을 때 환자·기존 구간·입력 구간 번호·시작 및 종료 시각 사용

| window_metadata.csv 열 | 의미 |
|---|---|
| window_id | 후보 묶음 식별자 |
| patient_id·split·sequence_id | 후보의 환자·분할·기존 구간 |
| input_segment_id | 시간 연속성을 반영한 입력 구간 번호 |
| start·end | 첫 번째·마지막 기록 시각 |
| motion_valid_count | 유효 움직임 시점 수, 0~30 |
| motion_valid_fraction | 유효 움직임 시점 수 ÷ 30, 0~1 |
| motion_max_missing_run | 연속된 무효 움직임 시점 수의 최댓값 |
| all_feature_valid_fraction | 변수 13개 × 30시점 중 유효한 값의 비율, 0~1 |
| all_features_complete | 변수 13개 × 30시점의 값이 모두 유효한지 여부 |
| motion_conflict_count | 움직임 관련 충돌 표시가 있는 시점 수 |
| criterion_1_passed | 움직임 유효값 1시점 이상 |
| criterion_2_passed | 움직임 유효값 24시점 이상 및 연속 무효 최대 2시점 |
| criterion_3_passed | 기준 2 통과 및 움직임 관련 충돌 없음 |
| criterion_4_passed | 13개 변수 완전 관측 및 움직임 관련 충돌 없음 |

- fraction 열은 0~1 비율이며 백분율 표시는 100을 곱한 값
- 기준별 통과 표시는 후보 삭제나 최종 입력 선정을 뜻하지 않음
- 후보 사이에 입력 시점이 겹치지 않아도 이동평균 계산에 쓰인 과거 기록은 후보 경계를 넘을 수 있음
- 이번 후보 집계는 과거 계산 지원 기록의 후보 간 공유를 제거한 결과가 아님
- 설정: [sequence_check_config.json](results/sequence_input_checks/latest/sequence_check_config.json)

## 5. 결과 해석 기준

- 전체 점검 데이터는 결측과 마스크를 보존한 행 단위 표
- 후보 정보와 실제 모델 입력 배열을 구분
- 입력 변수 목록: sequence_check_config.json의 feature_columns
- 마스크 목록: 같은 파일의 mask_columns
- 159개 저장 열 전체를 입력으로 사용하지 않음
- 필터 비교 지표는 훈련 자료 기준, 후보 품질 집계는 전체·분할별 범위 구분
- 최종 입력 길이·이동 간격·배열 생성 상태: sequence_check_config.json 확인
- 필터 추가 열·계산 완료 상태: comparison_config.json의 result_dataset 확인
- 준비 단계 설정의 상태값과 후속 단계에서 추가된 결과 상태를 구분
