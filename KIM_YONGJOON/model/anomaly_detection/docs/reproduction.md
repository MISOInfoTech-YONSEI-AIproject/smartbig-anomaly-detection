# 실행

## 환경

- 확인 환경: Python 3.12·macOS ARM64·CPU
- 패키지: [고정 버전](../requirements.txt)
- Linux·클라우드·SmartBIG 연계의 실제 실행 확인은 후속 범위
- 모델 파일: 본 저장소에서 생성한 신뢰 가능한 저장본만 로드

저장소 루트 기준 설치:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r KIM_YONGJOON/model/anomaly_detection/requirements.txt
```

## 추론

```sh
python KIM_YONGJOON/model/anomaly_detection/src/inference.py \
  --model-dir KIM_YONGJOON/model/anomaly_detection/models \
  --input KIM_YONGJOON/model/anomaly_detection/example_input.json
```

- 예시 입력: 코드로 만든 30시점, 실제 환자 기록과 무관
- motion: 정규화 전 원래 척도의 움직임지수 30개
- mask: 유효 1·무효 0, 충돌값의 무효 처리 완료 상태
- timestamps: 시간대가 포함된 1분 간격 시각 30개
- patient_id: 개인 기준선 이력과의 환자 일치 확인용
- history: 선택 입력, 같은 환자의 현재 구간 시작 이전 관측
- 이력 범위: 직전 60분, 유효 관측 24개 이상일 때 개인 기준선 사용
- 표준화된 기존 X 배열을 raw motion에 직접 넣는 방식의 금지
- 마스크 0의 저장값: 계산에서 제외, 실제 관측 0과의 구분

## 출력

| 항목 | 의미 |
|---|---|
| status=scored | 품질 조건을 통과한 점수 산출 |
| status=insufficient_data | 관측 부족, 점수·검토 표시 null |
| status=invalid_input | 입력 구조·시각·마스크 오류 |
| anomaly_score | 학습 구간과 다른 정도, 위험 확률과 구분 |
| review_flag | 실험 임계값 이상인 검토 후보 표시 |
| personal_baseline_available | 이전 관측에 기반한 개인 기준선 사용 여부 |
| clinical_risk=null | 실제 환자 위험 판정 미수행 |
| risk_categories | 배설·욕창·낙상/이탈·호흡·수면 모두 not_assessed |

- 점수 산출 시점: 30시점 구간 종료 후
- score_time: UTC 표기, 입력 시각의 시간대 반영 후 변환
- 관측 부족을 정상으로 대체하는 처리 없음
- 실제 허용 경보량 확정 전 운영 경보 기준으로 채택하지 않은 설정

## 재현

- 아래 실행의 입력: 저장소의 주연님 전처리 및 평가 파일
- 출력: 새 폴더의 후보 모델·점수·검사·선정 결과
- 기존 결과의 덮어쓰기 방지
- GPU 없이 실행 가능, 계산 시간은 장비별 차이

```sh
python KIM_YONGJOON/model/anomaly_detection/src/run_all.py \
  --repository . \
  --output /path/to/new_private_results
```

- 원본 위험 엑셀·통합 CSV 보유 시 `--legacy /path/to/raw_legacy_risk_assessment.xlsx --integrated /path/to/patient_model_dataset.csv` 추가
- 위 두 파일 지정 시 위험 판정 집계·전체 그림의 추가 생성
- 지정하지 않은 경우 모델 비교·추론 검사만 실행, 원본 라벨 집계 및 그림 생성 제외
- 그림의 한국어 글꼴: AppleGothic·NanumGothic·Noto Sans CJK KR·Malgun Gothic 중 하나 필요

## 검사

```sh
python -m unittest discover \
  -s KIM_YONGJOON/model/anomaly_detection/tests -v

python KIM_YONGJOON/model/anomaly_detection/src/validate_inference.py \
  --repository . \
  --model-dir KIM_YONGJOON/model/anomaly_detection/models \
  --output /path/to/existing_private_results
```

- 특징 검사: 0·결측·연속 구간·가린 값 누출·학습 통계 보존·임계값 동률
- 추론 검사: 저장본 점수 재현·관측 부족·잘못된 시각·다른 환자 이력·미래 이력
- 데이터 검사: 행 연결·시간 간격·환자·장비·그룹 분리·정규화 값 일치
- 검사의 의미: 구현·데이터 처리 일관성, 임상 위험 성능과 구분

## 파일

| 위치 | 내용 |
|---|---|
| README.md | 핵심 판단·그림·공통 비교 결과 |
| docs/models.md | 모델 설명·선택 및 보류 이유·출처 |
| docs/features.md | 특징 계산·개인 기준선·품질·라벨 경계 |
| docs/evaluation.md | 공통 평가 방식·성능·한계 |
| docs/risks.md | 위험별 정보·라벨 분포·확인 사항 |
| models/ | 선택 모델과 추론 설정 |
| src/ | 재현·평가·추론 코드 |
| results/ | 집계 결과·검사·분할·입력 파일 지문 |
| figures/ | 데이터 특성·비교·위험 라벨 관련 그림 |

- 별도 보관 대상: 원본 파일·환자별 상세 점수·연결 판정·전체 후보 저장본
- 모델별 결과 CSV: 검증·평가·주 변형·보조 변형·경보 기준을 구분한 확인 필요
