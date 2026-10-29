# EDA 및 전처리 검토 보고서

## 1. 범위
기업 제공 CSV 3종, Excel 2종을 기반으로 생성된 기존 집계 산출물을 정리했습니다. Excel 시트 분리로 총 10개 데이터셋이 집계되었습니다. **아래 값은 기존 저장 보고서의 기록이며 이번 패키지에서 원본부터 재실행해 검증한 값은 아닙니다.**

## 2. 기존 전처리 집계
| 데이터셋 | 처리 전 행 | 처리 후 행 | 삭제 중복 행 | 처리 후 결측 셀 |
|---|---:|---:|---:|---:|
| motion | 182,000 | 182,000 | 0 | 218,121 |
| gateway | 181,631 | 181,631 | 0 | 232,755 |
| equipment | 2,559 | 2,559 | 0 | 3,517 |
| patient_device_sheet1 | 0 | 0 | 0 | 0 |
| patient_device_sheet2 | 1,004 | 1,004 | 0 | 1,160 |
| patient_device_sheet3 | 1,004 | 1,004 | 0 | 1,212 |
| patient_device_sheet4 | 363 | 363 | 0 | 15 |
| legacy_risk_sheet1 | 5,002 | 5,002 | 0 | 3,678 |
| legacy_risk_sheet2 | 5,002 | 5,002 | 0 | 6 |
| legacy_risk_sheet3 | 1,002 | 1,002 | 0 | 4 |

기존 집계에서는 중복 행 제거가 0으로 보고됩니다. 중복이 없다는 뜻은 아니며, 보존 정책과 중복 후보 검토가 필요합니다. 빈 시트는 분석 대상에서 제외합니다.

## 3. 데이터 품질 플래그 (별도 분석 산출물)
| 테이블 | 컬럼/키 | 점검 항목 | 후보 수 |
|---|---|---|---:|
| motion | 환자번호+측정일시 | duplicate_key_candidate_rows | 4,000 |
| motion | 움직임지수 | 3IQR_outlier_candidate | 0 |
| motion | 부동시간 | 3IQR_outlier_candidate | 4,990 |
| gateway | c02+c03+c04 | duplicate_key_candidate_rows | 3,992 |
| gateway | c05 | 3IQR_outlier_candidate | 981 |
| gateway | c06 | 3IQR_outlier_candidate | 75 |
| gateway | c08 | 3IQR_outlier_candidate | 91 |
| patients | 나이 | 3IQR_outlier_candidate | 0 |
| risk | 점수 | 3IQR_outlier_candidate | 0 |
| integrated | 통합점수 | 3IQR_outlier_candidate | 0 |
| integrated | 우선순위 | 3IQR_outlier_candidate | 0 |

중복 키 후보 수는 실제 삭제 행 수와 다릅니다. IQR 후보는 오류로 확정되지 않았으며 센서 특성 및 기업 정의와 대조해야 합니다. 위 품질 플래그 보고서와 전처리 집계는 **서로 다른 분석 버전에서 생성되었을 수 있어** 직접 동일한 모수로 비교하지 않습니다.

## 4. 처리 원칙
1. 원본 수정 금지 및 원본 행 추적 정보 유지
2. 구분자, 날짜/시간, 문자형 숫자 등 형식 검토
3. 결측·중복·이상치 후보 표시 후 처리 방식 비교
4. 시계열 순서 및 환자·장비 키의 적합성 검증
5. 결과를 집계 형태로 공유하고 행 단위 환자 정보는 비공개

## 5. 미팅에서 확인할 사항
- 게이트웨이 임시 컬럼(`c01`~`c11`)의 실제 의미와 단위
- 중복 키 발생 시 정상 반복 측정인지 재전송인지
- 센서 결측치 보간 허용 구간 및 이상치 보존 기준
- 위험도 라벨의 확정 기준과 데이터 결합 키

## 6. 한계
현재 패키지는 기존 작업물의 정리본입니다. 모든 파일에 대해 실행 재현성, 결측 개선 효과, 모델 성능을 입증한 최종 검증 보고서는 아닙니다.
