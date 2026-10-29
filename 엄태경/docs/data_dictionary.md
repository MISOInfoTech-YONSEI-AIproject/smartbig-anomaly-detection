# 해석 가정 확인 상태를 구분한 데이터 명세서

원본에서 관측했다는 사실과 기업이 의미를 확인했다는 사실을 분리했습니다. 원문은 raw_cXX, 숫자 구문 해석은 c05_numeric 같은 열, 상태·연결 해석은 candidate 열에 저장합니다. 공식 항목 정의와 단위는 아직 미확정입니다.

## 구분 기준
- 관측 사실: 파일에 실제로 있는 문자열·헤더·열 위치·숫자 구문.
- 잠정 해석: 해당 열이 무엇을 뜻할지에 대한 후보. 채택 사실과 정답 여부는 다릅니다.
- 적용 가정: 날짜 순서·식별자·코드 대응 등 코드에 사용한 규칙.
- 공식 확인 상태: 기업 정의·코드북으로 확인했는지. 이번에는 공식 정의 미제공으로 pending입니다.

## 항목별 명세
| table | position | observed_header | observed_fact | candidate_meaning | derived_column | official_meaning_status | unit | blank_count | unconfirmed_marker_count |
|---|---|---|---|---|---|---|---|---|---|
| gateway | c01 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c02 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c03 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| gateway | c04 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| gateway | c05 |  | 11개 위치 필드; 헤더 없음 | 심박수 가능성; 사용자 설명은 데이터 전체 주제만 확인 | c05_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c06 |  | 11개 위치 필드; 헤더 없음 | 측정량 미확정 | c06_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c07 |  | 11개 위치 필드; 헤더 없음 | 단위처럼 보이는 표기; 대응 수치 미확정 |  | pending_enterprise_confirmation | 단위처럼 보이는 원문 토큰; 대응 열 미확정 | 12182 | 42407 |
| gateway | c08 |  | 11개 위치 필드; 헤더 없음 | 호흡수 가능성; 개별 열 매핑 미확정 | c08_numeric | pending_enterprise_confirmation | 측정 단위 미확인 | 14936 | 0 |
| gateway | c09 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 2482 | 8345 |
| gateway | c10 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 기업 명세 확인 필요 | 38612 | 137483 |
| gateway | c11 |  | 11개 위치 필드; 헤더 없음 | 원본 항목명 또는 위치에 근거한 해석 | audit/time_interpretation_by_field: secondary_audit_only | pending_enterprise_confirmation | 기업 명세 확인 필요 | 0 | 0 |
| motion | c01 | NO | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| motion | c02 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| motion | c03 | 측정일시 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| motion | c04 | 움직임지수 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | motion_index | pending_enterprise_confirmation | 측정 단위 미확인 | 14970 | 0 |
| motion | c05 | 자세 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2053 | 7004 |
| motion | c06 | 재실 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2059 | 7025 |
| motion | c07 | 부동시간 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | immobility_duration | pending_enterprise_confirmation | 측정 단위 미확인 | 0 | 0 |
| motion | c08 | 이탈 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 2057 | 7054 |
| motion | c09 | 비고 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 182000 | 0 |
| equipment_events | c01 | 일자 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| equipment_events | c02 | 설비 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c03 | 구분 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c04 | 상태 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c05 | 오류코드 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 490 | 1798 |
| equipment_events | c06 | 담당 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| equipment_events | c07 | 메모 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 543 | 1745 |
| equipment_events | c08 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c01 | No | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c02 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c03 | 등록번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c04 | 나이 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c05 | 성별 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 24 | 0 |
| patients | c06 | 병동 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 64 | 76 |
| patients | c07 | 입원일 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| patients | c08 | 상태 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| patients | c09 | 비고 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 1000 | 0 |
| devices | c01 | No | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c02 | 장비번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c03 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c04 | 장비종류 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| devices | c05 | 펌웨어 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 177 | 369 |
| devices | c06 | 설치일 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| devices | c07 | 비고 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 362 | 599 |
| nursing_events | c01 | No | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c02 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c03 | 일시 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| nursing_events | c04 | 구분 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c05 | 작성자 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| nursing_events | c06 | 내용 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c01 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c02 | 평가일시 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| risk_assessments | c03 | 항목 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c04 | 점수 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | risk_score | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| risk_assessments | c05 | 등급 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c06 | 담당 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| risk_assessments | c07 | 비고 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 1605 | 3132 |
| judgment_history | c01 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c02 | 시작 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| judgment_history | c03 | 종료 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | ended_at_local_candidate; audit/time_interpretation_by_field | pending_enterprise_confirmation | 종료 시각 후보; 시간대 미확정; 시각별 원장 참조 | 0 | 0 |
| judgment_history | c04 | 항목 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c05 | 판정 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c06 | 판정출처 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| judgment_history | c07 | 검토상태 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| integrated_assessments | c01 | 환자번호 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | patient_id_candidate | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |
| integrated_assessments | c02 | 평가일시 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | time_local_candidate | pending_enterprise_confirmation | 시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC | 0 | 0 |
| integrated_assessments | c03 | 통합점수 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | integrated_score | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| integrated_assessments | c04 | 우선순위 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 | priority | pending_enterprise_confirmation | 점수/순위: 정의 확인 필요 | 0 | 0 |
| integrated_assessments | c05 | 최고위험 | 원본에 헤더 존재 | 원본 항목명 또는 위치에 근거한 해석 |  | pending_enterprise_confirmation | 미확인 또는 해당 없음 | 0 | 0 |