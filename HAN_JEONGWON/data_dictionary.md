# 데이터 명세

전체 열의 실제 타입·결측 수·고유값 수는 `quality/column_profile.csv`에 있습니다. 아래는 해석과 사용 기준입니다.

## 식별·시간·추적

| 열 / 패턴 | 정의 |
|---|---|
| `patient_id` | 원본 환자번호. 문자열 유지 |
| `device_id` | 원본 장비번호. 단독으로 환자 식별 불가 |
| `source_row` / `_motion` / `_gateway` | 원본 CSV 레코드 또는 Excel 행번호. 헤더 포함 1부터 시작 |
| `source_sequence` | 센서 원본 번호. 시간키가 아님 |
| `*_raw` | 원문 또는 원문에 가까운 값. 시간과 수치의 표준값은 별도 열 |
| `event_time` | 측정/이벤트 시각. ISO 8601, +0900 |
| `secondary_time` | 게이트웨이 마지막 시간 열. 의미 미확정 |
| `secondary_minus_event_seconds` | 두 시간 열의 차이, 초. 전송 지연이라고 단정하지 않음 |
| `snapshot_date` | 환자·장비 목록의 파일 기준일 2026-06-13 |
| `window_start`, `window_end` | 15분 구간의 포함 시작·제외 종료 |
| `window_id` | 환자번호 + 구간 시작시각 |
| `available_at` | 구간 종료에 집계 가능하다는 오프라인 가정 |
| `availability_confirmed` | 실수신시각으로 가용성을 검증했는지. 현재 false |

## 환자·장비·이벤트

`patients`: `age_years`는 나이 문자열에서 추출한 연수입니다. `sex`는 M/남→male, F/여→female이며 숫자코드는 `sex_code_unmapped`로 표시합니다. `ward_raw`는 표기를 유지합니다. `admitted_at`은 입원일이고 `admission_after_snapshot`은 기준일 이후 여부입니다. `patient_status`는 현재 스냅샷 상태로 과거 센서의 당시 상태를 의미하지 않습니다.

`patient_devices`: 키는 `(patient_id, device_id)`입니다. `device_type`, `firmware`는 원본 의미 유지, `installed_at`은 설치일, `device_id_shared`는 다른 환자에도 같은 장비번호가 있는지입니다. 설치일만으로 배정 종료나 교체 이력을 추정하지 않습니다.

`equipment_events`: `operation`, `status`, `error_code`, `note`는 원본 기록입니다. `same_time_multiple_events`는 같은 환자·장비·시각의 여러 로그이며 중복 확정 판정이 아닙니다.

`nursing_events`: `event_type`, `note`는 간호기록 원문입니다. 임의 라벨이나 학습 입력으로 사용하지 않습니다.

## 센서

게이트웨이 헤더는 존재하지 않습니다. 다음 순서로 임시 스키마를 부여했습니다.

| 원본 위치 | 표준 열 | 의미 확정 여부 |
|---|---|---|
| 1 | `source_sequence` | 일련번호로 해석 |
| 2 | `patient_id` | 환자목록과 일치 |
| 3 | `device_id` | 환자-장비 목록과 일치 |
| 4 | `event_time_raw` / `event_time` | 측정시각으로 잠정 해석 |
| 5 | `value_1_raw` / `value_1` | 수치 채널1, 단위/물리량 미확정 |
| 6 | `value_2_raw` / `value_2` | 수치 채널2, 단위 대응 미확정 |
| 7 | `reported_unit_raw` / `reported_unit` | mL, rpm, %. mL/ML/ml만 통합, 상호 단위변환 없음 |
| 8 | `value_3_raw` / `value_3` | 수치 채널3, 단위/물리량 미확정 |
| 9 | `signal_quality_raw` / `signal_quality` | GOOD/FAIR/POOR 등 대문자·공백 통합 |
| 10 | `note_raw` / `note` | 원문 메모. 오류코드로 단정하지 않음 |
| 11 | `secondary_time_raw` / `secondary_time` | 두 번째 시각, 수신시각 여부 미확정 |

`schema_confirmed=false`는 위 해석에 기업의 확인이 필요함을 뜻합니다. 채널의 큰 값·음수는 물리량이 불명확하므로 지우지 않았습니다. `value_*_parse_failed`는 알려진 결측 토큰이 아닌 수치 변환 실패, `value_*_missing`은 표준값 결측입니다.

Motion은 원본 헤더의 의미를 사용합니다. `movement_index`는 움직임지수(원본 관측 0~1, 물리 단위 미명시), `immobility_raw_value`는 부동시간(단위 미명시), `presence`와 `exit_flag`는 0/1/결측입니다. `posture`는 supine, prone, left_lateral, right_lateral, sitting, out_of_bed로 문자 동의어만 매핑합니다. 미정의 숫자 등은 `posture_token`에 남고 `posture_unmapped=true`가 됩니다.

## 품질 표시

| 열 / 패턴 | 의미 |
|---|---|
| `patient_matched`, `patient_device_matched` | 환자 또는 환자-장비 쌍이 스냅샷 목록에 존재 |
| `before_admission`, `before_installation` | 센서 시간이 목록 날짜보다 이전. 값 수정 근거는 아님 |
| `motion_conflict`, `gateway_conflict` | 같은 시간키의 측정값 충돌로 해당 센서값을 격리 |
| `motion_observed`, `gateway_observed` | 충돌 격리 후 사용할 센서 행 존재. 모든 값이 유효하다는 뜻은 아님 |
| `gateway_missing` | 사용할 gateway 행 부재. 원본 누락/충돌은 conflict와 함께 구분 |
| `movement_missing`, `value_*_missing` | 해당 수치 결측 |
| `*_parse_failed`, `*_unmapped` | 수치 변환 실패 또는 코드북 미정의 |
| `*_invalid_negative` | 움직임지수·부동시간 음수 표시 |
| `previous_interval_seconds` | 직전 환자 관측시각과 간격, 초 |
| `gap_over_60s` | 이전 관측 간격이 가정한 1분보다 큼 |

1분 표는 실제로 등장한 시간키의 합집합입니다. 관측 범위 전후의 미수집 시간은 생성하지 않습니다. 미래 데이터가 추가되면 중간 누락분의 grid 생성과 수집 지연 처리를 서비스에서 명시해야 합니다.

## 15분 특징

| 열 / 패턴 | 정의 / 단위 |
|---|---|
| `observed_minutes` | 구간 내 고유 시간키 수. 충돌 시간도 포함 |
| `motion_count`, `gateway_count` | 충돌 제외 사용 가능한 센서 행 수 |
| `*_conflict_count` | 충돌로 격리된 시각 수 |
| `expected_samples_assumed` | 기본 15개, 1분 수집 가정 |
| `motion_coverage`, `gateway_coverage` | 유효 센서 행 수 / 기대 15개 |
| `movement_count` | 결측 아닌 움직임지수 수 |
| `movement_mean/std/min/max` | 결측 제외 움직임 통계, std는 표본표준편차(ddof=1) |
| `movement_zero_ratio` | 유효 움직임 중 0의 비율 |
| `movement_abs_change_mean` | 연속 60초 간격인 두 유효 값의 절대차 평균. 직전 구간 마지막 값 포함 가능 |
| `presence_ratio`, `exit_ratio` | 각각 알려진 0/1 중 1 비율. 분모는 `presence_count`, `exit_count` |
| `immobility_*_raw_unit` | 부동시간 평균/최댓값. 단위 미확정으로 학습 기본 제외 |
| `posture_unmapped_ratio` | 유효 motion 행 중 자세 해석 불가 비율 |
| `poor_signal_ratio` | quality가 알려진 gateway 중 POOR 비율 |
| `gateway_value_1/3_mean/std` | 의미 미확정 탐색용 수치 통계. 기본 모델 제외 |
| `gateway_value_2_reported_<unit>_mean/std/count` | 보고 단위별 채널2 통계. 단위가 다른 값을 합치지 않음 |
| `movement_missing_ratio` | 1 - 유효 움직임 수 / 기대 15개 |
| `partial_window` | 전체 시간키가 기대 15개보다 적은 부분 구간 |
| `latest_secondary_time`, `secondary_after_window` | 구간 내 마지막 두 번째 시각과 종료시각 초과 표시 |
| `training_eligible` | 각 표 생성 단계의 적격 여부. 특징 표는 분할 전, split_manifest는 경계 제외 후 최종 상태. 정상 확정 라벨이 아님 |
| `split`, `purged_boundary` | 시간순 데이터 분할과 경계 구간 제외 표시 |
| `<feature>__missing` | 표준화 전 특징 결측 여부 0/1 |

## 기존 평가와 판정

`legacy_risk_reference`: `risk_type`은 excretion, pressure_injury, fall_or_exit, respiration, sleep입니다. `legacy_score`, `legacy_grade`는 기존 규칙 기반 결과입니다. `legacy_priority_reference`의 `legacy_total_score`, `legacy_priority`도 원본 값입니다. 새 위험도 점수로 간주하거나 순위를 재계산하지 않았습니다.

`label_history`: `label_start/end`, `label`, `label_source`, `review_status`를 보존합니다. `point_label`은 시작=종료, `confirmed_manager_label`은 출처 관리자판정 및 상태 확정, `label_interval_valid`는 시간/이진값 형식상 유효 여부입니다. `after_snapshot`은 기준일 이후 기록입니다. `eligible_supervised_pair`는 형식상 조건을 만족하는 후보이며 임상 타당성 확인을 의미하지 않습니다.

## 행 감사

`row_audit.csv`의 `reason`은 blank_record, footer_comment, malformed_field_count, non_data_excel_row, invalid_key_or_timestamp, equivalent_duplicate, conflicting_event_key, same_time_events_review 등입니다. `retained=true`는 검토 표시는 했지만 정제 테이블에 보존한 이벤트입니다. `raw_record`에 필요한 원본 내용이 남으므로 감사 파일에도 원본과 같은 접근관리가 필요합니다.


## 적격 여부의 단계 구분

`features/patient_features_15min.csv`의 training_eligible은 품질·입원일 조건까지 적용한 분할 전 후보 9,874구간입니다. 최종 학습 여부는 경계 제외까지 반영한 `ml/split_manifest.csv`의 training_eligible이며 9,846구간입니다. 최종 모델 입력은 후자를 따릅니다.
