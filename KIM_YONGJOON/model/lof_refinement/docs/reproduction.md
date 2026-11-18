# 실행

## 준비

- 저장소 전체를 기준으로 실행, 통합 전처리·평가 자료와 기존 모델 코드 필요
- Python 3.12·macOS CPU 확인 환경, Linux·클라우드 검증은 별도 단계
- 설치: `python -m pip install -r KIM_YONGJOON/model/lof_refinement/requirements.txt`
- 원본·기존 결과의 변경 없음, 새 실행마다 별도 output 권장

## 실험

```sh
python KIM_YONGJOON/model/lof_refinement/src/run_refinement.py \
  --repository . \
  --output KIM_YONGJOON/model/lof_refinement/local_runs/experiment \
  --stage all
```

- validation: 단일 모델·결합 비교와 선정 고정까지 수행
- test: 저장된 선정 설정으로 테스트·결측·추론 검사 수행
- all: 검증 선정 후 테스트 수행
- 완료 설정의 모델·점수 캐시 재사용, 입력·실험 코드 변경 시 재사용 차단
- 입력 구성·평가 기준·소스 파일 해시의 protocol.json 기록
- GitHub: 선택 모델, 집계 결과, 설명, 그림과 발표자료
- 개인 실행 폴더: 전체 후보 모델·상세 점수·로그, 원본 입력

## 보고서

```sh
python -m pip install -r KIM_YONGJOON/model/lof_refinement/requirements-report.txt
python KIM_YONGJOON/model/lof_refinement/src/report.py \
  --run KIM_YONGJOON/model/lof_refinement/local_runs/experiment \
  --destination KIM_YONGJOON/model/lof_refinement/local_runs/report \
  --font /path/to/korean_font.ttf
```

- 설치된 한글 글꼴의 파일 경로 지정, 기본값은 macOS Apple SD Gothic Neo
- 집계표·그림·모델 복사본 생성, 발표자료는 별도 산출물

## 추론

```sh
python KIM_YONGJOON/model/lof_refinement/src/inference.py \
  --model KIM_YONGJOON/model/lof_refinement/models/selected_model.joblib \
  --input KIM_YONGJOON/model/lof_refinement/example_input.json \
  --policy alarm_05
```

- 입력: 원시 움직임 30개·유효 표시 30개·시간대 포함 시각 30개
- 공급 자료의 움직임 범위 0~1, 정규화한 값을 다시 입력하는 처리 금지
- 시각: 오름차순·중복 없음·1분 간격
- 선택 입력 history: 과거 시각·움직임·유효 표시, 같은 환자·장비임을 호출 측에서 확인한 경우 same_patient_and_device=true
- 과거 시각은 현재 구간 시작 이전으로 제한, 모델에서 30분·60분 범위를 각각 집계
- --policy 필수: alarm_01·alarm_05·alarm_10·alarm_20·balanced
- 저장 모델과 함께 저장한 임계값 사용, 표시용 반올림 수치의 재사용 제외
- 예제 입력: 실행 확인용 가상 기록, 실제 환자 사례와 구분

| 출력 | 의미 |
|---|---|
| status=scored | 점수 계산 완료 |
| status=insufficient_data | 유효 관측 24개 미만 또는 연속 무효 3개 이상에 따른 보류 |
| anomaly_score | 선택한 방식의 이상 후보 점수 |
| review_required | 명시한 비교 임계값 이상 여부 |
| history_available | 60분 평균·30분 평균·60분 강건 이력의 확보 여부 |
| clinical_risk=not_evaluated | 실제 위험 분류 미평가 |
| operating_policy_confirmed=false | 운영용 알림 기준 미확정 |

- 관측 부족 시 점수·검토 표시 null, 정상·비위험으로의 대체 없음
- 점수와 위험 확률의 구분, 과거 이력 확보와 실제 사용된 특징의 구분

## 검사

```sh
python -m unittest discover -s KIM_YONGJOON/model/lof_refinement/tests -v
python KIM_YONGJOON/model/lof_refinement/src/verify_refinement.py \
  --repository . \
  --run KIM_YONGJOON/model/lof_refinement/local_runs/experiment
```

- 전체 실험 실행 폴더의 캐시·후보 모델 필요, 공유 집계만으로 검산 재현 불가
- CSV 읽기 시 float_precision="round_trip" 적용, 임계값 경계의 소수점 읽기 오차 방지
- `.joblib`은 신뢰하는 저장소의 파일만 사용
