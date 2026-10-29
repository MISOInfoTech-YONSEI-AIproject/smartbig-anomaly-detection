# 어떻게 구분되게 수정했나요

## 1. c07 예시
- 관측: 게이트웨이 7번째 위치에 ml, %, rpm과 기타 문자열이 있습니다.
- 잠정 해석: 단위처럼 보이는 표기입니다. c06의 단위인지는 확인되지 않았습니다.
- 코드: signal_b_unit 대신 c07_unit_token_unmapped로 저장합니다. 특정 수치에 붙이거나 단위 변환하지 않습니다.
- 확인 상태: pending_enterprise_confirmation. 기업의 공식 헤더·단위 대응표가 필요합니다.

## 2. 숫자 열 예시
signal_a/b/c 대신 c05_numeric/c06_numeric/c08_numeric을 사용합니다. 이 이름은 숫자로 읽었다는 뜻일 뿐 심박·호흡·용량으로 확정한 이름이 아닙니다. 심박·호흡 가능성은 명세서 candidate_meaning에서만 설명합니다.

숫자 해석 상태는 blank(원문 빈칸), marker_meaning_unconfirmed(NULL·미상 등 뜻 미확정 표기), numeric_syntax_parsed(숫자로 읽힘), non_numeric_text(그 외 숫자 해석 불가)로 나눕니다. 숫자 NaN 하나로 원인을 뭉개지 않습니다. 미상·- 같은 범주 토큰은 공통 정규화에서 지우지 않습니다.

## 3. 시각 예시
공통 event_at이라는 이름 대신 time_local_candidate와 source_time_role을 함께 둡니다. 입원일·설치일·평가일시·시작·측정일시를 같은 사건으로 취급하지 않습니다. 게이트웨이 c04는 역할 미확인이라고 표시합니다.

시간대가 없는 행을 KST라고 자동 지정하지 않습니다. time_zone_evidence가 not_stated면 UTC 열은 비워 둡니다. 원문에 KST가 있고 날짜 순서·세기 가정이 없는 행만 utc_from_explicit_time_token을 계산합니다. 이 계산도 원문 토큰에 따른 기계적 해석이지 시각의 업무 의미가 공식 확인됐다는 뜻은 아닙니다.

06/03/2026처럼 모호한 문자열은 MDY로 해석한 후보를 남기되 time_date_order_status=ambiguous_candidate_MDY로 표시합니다. 6/3/26처럼 두 자리 연도가 있으면 세기 가정도 별도 표시합니다. 원문은 그대로 남습니다.

## 4. 이진 코드 예시
occupied_candidate, departure_candidate, judgment_candidate는 사전에 따른 후보입니다. state_mapping_status 또는 judgment_mapping_status에 기업 미확인을 표시합니다. 후보 True를 실제 재실·이탈·임상 양성의 확정 사실이나 학습 정답으로 사용하지 않습니다.

## 5. 결과의 집계도 잠정 여부를 표시
센서 연결과 중복 키는 후보 환자번호와 시간대 미확정 벽시계로 비교한 탐색 결과입니다. 이 값이 같다고 절대시각·물리 장비·환자 배정까지 일치한다고 보장하지 않습니다. 연결 결과를 공식 학습 쌍으로 확정하지 않습니다.

## 어디에서 확인하나요
- assumption_register.csv/json: 적용 규칙, 상태, 근거, 영향, 다음 질문.
- 01_data_dictionary.csv/html: 69개 원본 항목의 관측·후보·가정·공식 상태.
- column_lineage.csv: 처리 열이 어떤 원본과 규칙에서 왔는지.
- interpretation_status_counts.csv: 표별 시간대 무표기·모호 날짜·UTC 계산 가능 행 수.
- cleaned/*.parquet: 원문과 행별 해석 상태.

pending은 분석을 안 했다는 뜻이 아니라 공식 의미를 확인할 자료가 아직 없다는 뜻입니다. 공식 확인을 받으면 근거 문서·확인일·적용 규칙 버전을 기록하고 재실행해야 합니다. 단순히 표의 status만 confirmed로 바꾸면 안 됩니다.
