-- 벽시계 후보와 명시 토큰 기반 UTC는 다른 열입니다. 연결 DB 이름을 확인하세요.
SELECT VERSION();
SELECT COUNT(*) AS records,COUNT(DISTINCT patient_id_candidate) AS candidate_patients FROM gateway;
SELECT patient_id_candidate,time_local_candidate,utc_from_explicit_time_token,
JSON_UNQUOTE(JSON_EXTRACT(interpretation_context,'$.source_time_role')) AS source_time_role,
JSON_UNQUOTE(JSON_EXTRACT(interpretation_context,'$.time_zone_evidence')) AS time_zone_evidence
FROM gateway ORDER BY source_row LIMIT 5;
SELECT c05_numeric,c06_numeric,c08_numeric,JSON_UNQUOTE(JSON_EXTRACT(raw_payload,'$.raw_c07')) AS c07_token_unmapped FROM gateway LIMIT 5;
SELECT COUNT(*) FROM gateway WHERE JSON_UNQUOTE(JSON_EXTRACT(interpretation_context,'$.time_zone_evidence'))='not_stated' AND utc_from_explicit_time_token IS NOT NULL;
SELECT SUM(c05_numeric=0) AS real_zero,SUM(c05_numeric IS NULL) AS numeric_unavailable FROM gateway;
SELECT COUNT(*) FROM motion WHERE JSON_UNQUOTE(JSON_EXTRACT(interpretation_context,'$.state_mapping_status'))='candidate_mapping_not_enterprise_verified';
