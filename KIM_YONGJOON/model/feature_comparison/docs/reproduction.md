# 실행

## 환경

- 저장소 루트에서 실행
- Python 3.12·macOS ARM64·CPU 검증
- Linux·클라우드 배포의 실행 검증은 별도 단계
- 코드 공통 함수: 기존 model/anomaly_detection/src의 자료 연결·기본 특징·지표 사용
- 패키지 버전: [requirements.txt](../requirements.txt)

```sh
python3.12 -m venv .venv-model-comparison
.venv-model-comparison/bin/python -m pip install -r KIM_YONGJOON/model/feature_comparison/requirements.txt
```

## 재현

```sh
.venv-model-comparison/bin/python KIM_YONGJOON/model/feature_comparison/src/experiment.py \
  --repository . \
  --output KIM_YONGJOON/model/feature_comparison/local_runs/experiment \
  --stage all
```

- validation: 검증 비교와 설정 고정까지 실행
- test: 저장된 설정의 테스트·결측·보조 시험 실행
- all: 검증 → 설정 고정 → 테스트 순서 실행
- 원본 통합 전처리 결과·평가 쌍의 변경 없음
- 실행 중 모델·점수·결과의 설정별 저장
- 같은 명령 재실행 시 완료 설정 재사용
- 입력 파일·학습 코드·실험 기준 변경 시 기존 결과 재사용 차단
- 새 기준 실험은 새로운 output 경로 사용
- GitHub 포함: 선택 모델·집계 지표·설정·그림
- 로컬 보관: 나머지 후보 모델·개별 점수 배열·실행 로그
- 학습 코드와 저장본의 버전 일치 필요, 신뢰하는 저장본만 로드
- 추론 임계값: 저장 모델·selection_frozen.json의 값을 사용, 표시용 CSV의 반올림값 사용 제외

## 추론

```sh
.venv-model-comparison/bin/python KIM_YONGJOON/model/feature_comparison/src/inference.py \
  --model KIM_YONGJOON/model/feature_comparison/models/selected_model.joblib \
  --input KIM_YONGJOON/model/feature_comparison/example_input.json \
  --policy alarm_05
```

- 예제: 실행 확인용 가상 움직임, 실제 환자 사례와 구분
- 필수 입력: 움직임 30개·유효 표시 30개·시간대가 포함된 시각 30개
- 움직임: 공급 데이터의 0~1 범위, 이미 정규화한 값의 중복 입력 금지
- 시각: 오름차순·중복 없음·정확히 1분 간격
- history: 선택 입력, 과거 시각·움직임·유효 표시
- same_patient_and_device: 같은 환자·장비임을 호출 측에서 확인한 경우 true
- 과거 시각: 현재 구간 시작 전 기록만 허용, 최근 60분 범위만 집계
- 잘못된 시각·범위·유효값 입력: ValueError 반환

| policy | 의미 |
|---|---|
| alarm_01 | 검증 원본 알림 1% 이하 기준 |
| alarm_05 | 검증 원본 알림 5% 이하 기준 |
| alarm_10 | 검증 원본 알림 10% 이하 기준 |
| alarm_20 | 검증 원본 알림 20% 이하 기준 |
| balanced | 검증 미변형 알림·변형 미탐의 오류 균형 기준 |

- policy의 명시적 선택 필요, 운영 기본 임계값의 자동 확정 없음
- 비율은 검증 자료 기준, 새로운 입력의 같은 알림 비율 보장 없음

## 출력

| 항목 | 의미 |
|---|---|
| status=scored | 점수 계산 완료 |
| status=insufficient_data | 유효 관측 부족·긴 결측에 따른 판정 보류 |
| anomaly_score | 이상 후보 점수, 위험 확률과 구분 |
| review_required | 선택한 비교 임계값 이상 여부 |
| threshold | 사용한 점수 기준 |
| observed_count | 유효 관측 개수 |
| longest_missing_run | 연속된 무효 관측의 최장 길이 |
| personal_history_available | 직전 이력을 사용할 수 있는지 여부 |
| risk_classification=not_evaluated | 실제 위험 분류 미평가 |
| operating_policy_confirmed=false | 운영용 알림 기준 미확정 |

- 관측 부족 시 anomaly_score·review_required는 null
- 관측 부족을 정상 또는 비위험으로 대체하는 처리 없음
- timestamp: 구간 마지막 관측의 UTC 시각

## 검사

```sh
.venv-model-comparison/bin/python -m unittest discover \
  -s KIM_YONGJOON/model/feature_comparison/tests -v
```

- 결측·관측 0값·시간 간격·미래 이력·가린 정답의 입력 차단 검사
- 정규화 기준의 학습 자료 고정·특징 수·임계값 경계 검사
- 실제 결과의 모델 재로드·단독 및 일괄 점수 일치 검사
- [독립 확인](../results/independent_verification.json): 지표 2,320행의 재계산·과거 이력 100행의 별도 계산
- CSV 임계값 재검사 시 float_precision="round_trip" 적용, 경계값의 읽기 오차 방지

```sh
.venv-model-comparison/bin/python KIM_YONGJOON/model/feature_comparison/src/verify.py \
  --repository . \
  --run KIM_YONGJOON/model/feature_comparison/local_runs/experiment \
  --package KIM_YONGJOON/model/feature_comparison
```

## 그림

```sh
.venv-model-comparison/bin/python -m pip install -r KIM_YONGJOON/model/feature_comparison/requirements-figures.txt
.venv-model-comparison/bin/python KIM_YONGJOON/model/feature_comparison/src/report.py \
  --results KIM_YONGJOON/model/feature_comparison/local_runs/experiment \
  --destination KIM_YONGJOON/model/feature_comparison
```

- 한글 폰트 필요, 필요 시 --font 폰트파일경로 추가
- 2026-11-17 실험의 보고서 생성 도구, 다른 실험 결과의 해석 문구는 별도 검토 필요
- 실제 집계 CSV에 기반한 그림 6개
