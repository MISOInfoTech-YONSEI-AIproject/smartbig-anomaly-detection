# 데이터 명세서

원본의 9개 표·69개 항목을 정리했습니다. 열 이름이나 숫자의 크기만으로 의미와 단위를 확정하지 않았습니다. 코드에서 쓰는 열 이름은 그대로 표시했습니다.

## 이 표를 읽는 방법

|구분|뜻|
|---|---|
|원본 header·열 위치|파일에 실제로 적혀 있거나 놓여 있는 위치|
|임시로 해석한 뜻|항목명·표기 등을 보고 읽은 내용. 기업 확인 전 확정하지 않음|
|분석용 열|원문과 별도로 숫자·날짜·상태를 읽어 저장한 열|
|기업 확인 상태|공식 항목·단위표를 받아 확인했는지 표시|

## 아직 뜻과 단위를 모르는 항목

gateway c05/c06/c08의 측정량·단위와 c07의 대응 수치는 미확정입니다. 시간대 없는 시각이나 숫자 자세 코드에도 뜻을 임의로 붙이지 않았습니다. 아래 `pending_enterprise_confirmation`은 기업 확인이 필요하다는 뜻입니다.

## 항목별 명세

|표|열 위치|원본 header|파일에서 확인한 내용|임시로 해석한 뜻|분석용 열|기업 확인 상태|단위·확인할 점|빈칸 수|뜻이 불분명한 기호 수|
|---|---|---|---|---|---|---|---|---|---|
| gateway | c01 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c02 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c03 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c04 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| gateway | c05 |  | 11개 위치 필드; header 없음 | 심박수 가능성; 사용자 설명은 데이터 전체 주제만 확인 | c05_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c06 |  | 11개 위치 필드; header 없음 | 측정량 미확정 | c06_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c07 |  | 11개 위치 필드; header 없음 | 단위처럼 보이는 표기; 대응 수치 미확정 |  | pending_enterprise_confirmation | 단위처럼 보이는 원문 토큰; 대응 열 미확정 | 12182 | 42407 |
| gateway | c08 |  | 11개 위치 필드; header 없음 | 호흡수 가능성; 개별 열 매핑 미확정 | c08_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c09 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 2482 | 8345 |
| gateway | c10 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 38612 | 137483 |
| gateway | c11 |  | 11개 위치 필드; header 없음 | 원본 항목명 또는 위치에 근거한 해석 | audit/time_interpretation_by_field: secondary_audit_only | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| motion | c01 | NO | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| motion | c02 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| motion | c03 | 측정일시 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| motion | c04 | 움직임지수 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | motion_index | pending_enterprise_confirmation | 측정 단위 미확인 | 14970 | 0 |
| motion | c05 | 자세 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2053 | 7004 |
| motion | c06 | 재실 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2059 | 7025 |
| motion | c07 | 부동시간 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | immobility_duration | pending_enterprise_confirmation | 측정 단위 미확인 | 0 | 0 |
| motion | c08 | 이탈 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2057 | 7054 |
| motion | c09 | 비고 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 182000 | 0 |
| equipment_events | c01 | 일자 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| equipment_events | c02 | 설비 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c03 | 구분 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c04 | 상태 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c05 | 오류코드 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 490 | 1798 |
| equipment_events | c06 | 담당 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c07 | 메모 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 543 | 1745 |
| equipment_events | c08 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c01 | No | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c02 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c03 | 등록번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c04 | 나이 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c05 | 성별 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 24 | 0 |
| patients | c06 | 병동 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 64 | 76 |
| patients | c07 | 입원일 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| patients | c08 | 상태 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c09 | 비고 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 1000 | 0 |
| devices | c01 | No | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c02 | 장비번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c03 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c04 | 장비종류 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c05 | 펌웨어 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 177 | 369 |
| devices | c06 | 설치일 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| devices | c07 | 비고 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 362 | 599 |
| nursing_events | c01 | No | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c02 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c03 | 일시 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| nursing_events | c04 | 구분 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c05 | 작성자 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c06 | 내용 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c01 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c02 | 평가일시 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| risk_assessments | c03 | 항목 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c04 | 점수 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | risk_score | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| risk_assessments | c05 | 등급 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c06 | 담당 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c07 | 비고 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 1605 | 3132 |
| judgment_history | c01 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c02 | 시작 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| judgment_history | c03 | 종료 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | ended_at_local_candidate; audit/time_interpretation_by_field | pending_enterprise_confirmation | 종료 시각 후보; 시간대 미확정; 시각별 원장 참조 | 0 | 0 |
| judgment_history | c04 | 항목 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c05 | 판정 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c06 | 판정출처 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c07 | 검토상태 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| integrated_assessments | c01 | 환자번호 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| integrated_assessments | c02 | 평가일시 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| integrated_assessments | c03 | 통합점수 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | integrated_score | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| integrated_assessments | c04 | 우선순위 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 | priority | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| integrated_assessments | c05 | 최고위험 | 원본에 header 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
## 코드에서 사용하는 이름과 연결 자료

전체 명세 CSV와 상세 해석 기록은 로컬 실행 시 생성됩니다. 원문은 `raw_cXX`, 숫자로 읽은 값은 `c05_numeric` 같은 열에 저장합니다. `candidate`가 붙은 이름은 기업 확인 전 임시로 해석한 값입니다.

[처리 기준과 미확인 사항](preprocessing_report.md)

## 추가된 한국 시간·분할 열

`timestamp_kst`는 한국 시간(+09:00), `timestamp_utc`는 같은 순간의 UTC입니다. 원문은 그대로 남습니다. `timezone_policy`는 원문 KST 표기와 이번 요청으로 적용한 가정을 구분합니다. 판정 종료는 `ended_at_kst`이며 `split`은 train/validation/test/excluded, `split_exclusion_reason`은 제외 이유입니다. 원본 69개 항목의 의미가 공식 확인됐다는 뜻은 아닙니다.

후속 단계에서 한국 시간 적용과 학습·검증·평가 분리를 수행했습니다. [적용한 규칙과 결과](preprocessing_report.md)를 함께 확인하세요. scaling·모델 학습·위험 감지 성능 평가는 아직 수행하지 않았습니다.

학습용 숫자 입력은 `motion_index`, `motion_missing`, `seconds_since_last_observation`, `observation_history_available` 네 열입니다. 식별자·시각·연속 구간·검토 표시는 별도 추적 파일에 둡니다. [열의 뜻과 결측 처리](preprocessing_report.md)를 확인하세요.
