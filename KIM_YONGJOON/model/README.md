# 모델

## 최종 모델

**LOF · 이웃 45개 · 맨해튼 거리 · 증강 없음**. 30분 움직임과 이전 60분 기준선에서 얻은 특징 28개를 사용해 구간별 이상 점수 계산.

| 선정 근거 | 결과 |
|---|---|
| 시드 7·17·37 | 동일 입력으로 재학습한 기존 LOF의 검증 점수 차이 0 |
| 하이퍼파라미터 | Optuna 48회 및 52개 조합 전수 비교. 검증 탐색 평균 재현율 최고 21.94% |
| 보수적 증강 | 학습 구간 일부에서 관측 1분을 가린 복사본 추가. 세 시드 모두 점수 하락 |
| 공통 테스트 | 주 평가 570개에서 기존 대비 F1 개선(5%·10% 기준), 소폭 하락(1%·20%·균형 기준) |

[실험 및 실행 방법](seed_optuna/README.md) · [최종 모델](seed_optuna/models/final_lof.joblib) · [공통 테스트 성능표](seed_optuna/results/team_test.csv)

평가 대상은 통제된 움직임 변형. [기존 LOF 75개](lof_refinement/README.md) · [이전 모델 비교](feature_comparison/README.md) · [비지도·자기지도 모델 검토](anomaly_detection/README.md)

## 예측

- AI 개발 후보: **PatchTST**
- 기준 모델: **최근 30분 유효 움직임 평균**
- 검증 범위: 다음 1분 움직임 예측
- 현재 판단: 기준 모델 대비 개선 근거 미확인
- 위험 정밀도·재현율·F1·오탐·미탐: 해당 예측 입력에 연결된 위험 정답 부재로 미평가

## 흐름

```mermaid
flowchart LR
    A[통합 전처리 배열] --> B[과거 30시점]
    B --> C[13개 값과 유효 표시]
    C --> D[PatchTST]
    B --> E[30분 평균]
    D --> F[다음 움직임 예측]
    E --> F
    F --> G[다음 실제 관측과 비교]
    G --> H[예측 오차]
```

- 입력 출처: [KIM_JUYEON/sensor_preprocessing](../../KIM_JUYEON/sensor_preprocessing)
- 입력 버전: `149d3e4b6ba6a841bb4464cfc8a25ddc0c78733a`
- 학습·검증·평가 간 환자·확인 가능한 장비·분할 그룹의 중복 없음
- 외부 표준화 기준: 통합 전처리에서 선택한 학습 행의 유효값
- 위험 라벨 `-1`의 미확정 상태 유지

## 자료

![자료 범위](figures/data_coverage.png)

| 구분 | 학습 | 검증 | 평가 |
|---|---:|---:|---:|
| 전처리 배열 | 4,106 | 865 | 877 |
| 다음 시점 부재 | 691 | 146 | 145 |
| 다음 값 무효 | 318 | 75 | 60 |
| 예측 비교 | **3,097** | **644** | **672** |

- 선택 조건: 유효 움직임 24개 이상·연속 무효 최대 2개
- 예측 조건: 같은 환자·구간·분할의 정확히 1분 뒤 유효 관측
- 미래 움직임 크기를 이용한 선별 없음
- 원본 자료와 미선택 묶음의 보존

## 모델

| 모델 | 기본 방식 | 이번 활용 |
|---|---|---|
| PatchTST | 짧게 나눈 시간 구간 사이의 관계 학습 | 5시점 묶음 6개로 다음 움직임 예측 |
| PatchTSMixer | 시간·변수 정보를 작은 연산으로 반복 혼합 | 현재 입력에 맞춘 소형 구조 학습 |
| Chronos-2 Small | 다양한 시계열의 사전학습 활용 | 공식 가중치로 다음 움직임 예측 |
| MOMENT-1 Small | 가린 구간의 복원을 통한 시계열 특징 학습 | 복원 기반 활용을 위한 입력 처리 검토 |
| Time Series Transformer | 과거를 읽고 미래 분포를 생성하는 구조 | 시간 특징·지연값을 포함한 입력 검토 |

- 쉬운 설명과 선택 이유: [모델](docs/models.md)
- 환자 위험을 바로 판정하도록 학습된 의료 모델과 구분

## 비교

![검증 오차](figures/validation_rmse.png)

| 후보 | 확인 범위 | 판단 |
|---|---|---|
| **PatchTST** | 초기값별 3회 학습·저장·추론 | **개발 후보 선정** |
| PatchTSMixer | 초기값별 3회 학습·저장·추론 | 비교 후보 유지 |
| Chronos-2 Small | 공식 사전학습 모델의 추가 학습 없는 예측 | 미세조정 보류 |
| MOMENT-1 Small | 공식 마스크 함수의 입력 처리 검사 | 변수별 결측 처리 보완 필요 |
| Time Series Transformer | 지연값 조정 전후의 입출력 검사 | 시간 특징·지연값 설계 보완 필요 |

- 구조 선택: 3회 평균 검증 RMSE
- 저장본 선택: PatchTST 초기값 17·15번째 학습 시점
- 평가 자료를 이용한 설정·초기값 재선택 없음
- Chronos의 중앙값 예측과 MSE 학습 모델 간 목표 함수 차이
- 4·5번 후보의 전체 학습 성능 순위 제외
- 후보별 근거: [선정](docs/selection.md)

## 결과

![평가 비교](figures/test_comparison.png)

| 평가 672개 | RMSE | MAE |
|---|---:|---:|
| 최근 30분 평균 | **0.15770** | **0.11755** |
| 선택한 PatchTST 저장본 | 0.15819 | 0.11890 |

- 낮은 수치의 의미: 작은 움직임 예측 오차
- 차이: PatchTST RMSE − 평균 기준 RMSE = **+0.00048**
- 환자 150명 단위 2,000회 재추출 구간: **−0.00102~+0.00187**
- 탐색적 95% 구간의 0 포함
- 기준 모델 대비 개선 근거 미확인
- 현재 활용: AI 개발 후보와 평균 기준의 병행 비교

![조건별 오차](figures/error_groups.png)

- 조건 구분: 움직임값 0·양수, 입력 관측 개수
- 조건별 수치: [error_analysis.csv](results/error_analysis.csv)
- 정상·위험 라벨로의 해석 제외
- 위험 지표 상태: [clinical_metrics.json](results/clinical_metrics.json)의 `not_evaluated`
- 미평가 지표의 `null` 저장, 정밀도·재현율·F1의 0 대입 없음

## 실행

프로젝트 저장소의 `KIM_YONGJOON/model` 기준 실행

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/inference.py \
  --input ../../KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/test_arrays.npz \
  --window-index 0
```

- 포함 저장본: `results/models/patchtst_seed17/`
- 기본 입력: 통합 전처리의 정규화 완료 배열과 마스크
- 중복 정규화 없음
- 출력 시각: UTC
- 원시값 입력 함수: `MotionForecaster.predict(..., standardized=False)`
- 정규화값 입력 함수: `MotionForecaster.predict(..., standardized=True)`
- 입력 조건: [입력](docs/input.md)
- 검증 환경: Python 3.12·macOS ARM64·CPU 2개 스레드
- Linux·클라우드 실행: 미검증

| 입력 상태 | 출력 |
|---|---|
| 유효한 30시점 | `forecast_available`·다음 움직임 예측 |
| 유효 움직임 부족·긴 결측 | `insufficient_data`·점수 `null` |
| 다음 실제 관측 부재 | `awaiting_next_observation`·점수 `null` |
| 변수 순서·시간 간격·관측값 오류 | `ValueError`·실행 중단 |

`forecast_available`의 의미: 예측 실행 가능 상태, 환자 정상 판정과 구분

## 검증

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -v
```

| 항목 | 결과 | 근거 |
|---|---|---|
| 자료·분할·정규화·다음 관측 연결 | 49개 통과 | [검사](results/data_audit.json) |
| 실제 배열 기반 추론 계약 | 18개 통과 | [검사](results/inference_validation.json) |
| 공개 코드의 독립 입력 검사 | 18개 통과 | [검사](tests/test_inference.py) |
| 저장·재로드와 결측 자리 변경 | 6개 학습 저장본의 일치 | [실험](results/benchmark.json) |
| 전처리 사본 | 48개 원본 해시 일치 | [보존](results/source_preservation_check.json) |

- 독립 입력 검사의 수치: 코드 동작 확인용 가상 입력, 실제 위험 성능에서 제외
- 평가 지표 정의와 미평가 범위: [지표](docs/metrics.md)
- 실험 재실행: [재현](docs/reproduction.md)

## 구성

```text
model/
  src/       전처리 연결·학습·평가·추론
  results/   집계 결과·정규화·선택 모델
  figures/   실제 집계 기반 그림
  docs/      선정·입력·지표·재현 안내
  tests/     입력·결측·오류 검사
```

- 원본 환자 데이터·개별 예측 배열의 추가 업로드 없음
- 모델 저장본: HF 구현을 현재 자료에 맞춰 새로 학습한 가중치
- IBM 전력 데이터 사전학습 가중치와 구분

## 후속

- 입력 변수별 기여도 비교
- 문맥 길이·학습 설정의 추가 검증
- 새로운 최종 평가 자료 확보
- 위험 기준·판정 근거·판정 시점의 합의
- 검토된 라벨 확보 후 위험 분류 평가
- Linux·클라우드 환경의 추론 확인
