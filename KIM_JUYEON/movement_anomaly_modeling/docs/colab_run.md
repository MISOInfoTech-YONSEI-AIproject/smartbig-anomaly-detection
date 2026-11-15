# Colab 실행 안내

[README로 돌아가기](../README.md)

## 파일 배치

- 압축을 풀어 나온 `KIM_JUYEON` 폴더를 Google Drive의 `MyDrive/risk_project/` 아래에 배치
- 기본 프로젝트 경로는 `MyDrive/risk_project/`. 다른 경로를 사용하는 경우 각 노트북 첫 코드 셀의 `PROJECT_DIR` 수정

| 항목 | `MyDrive/risk_project/` 기준 경로 |
| --- | --- |
| 노트북 | `KIM_JUYEON/movement_anomaly_modeling/notebooks/` |
| 모델링 결과 저장 위치 | `KIM_JUYEON/movement_anomaly_modeling/results/<단계>/latest/` |
| 통합 CSV · 별도 입력 | `data/patient_model_dataset.csv` |
| 검증 표본 메타데이터 · 별도 입력 | `results/evaluation_dataset/latest/validation_metadata.csv` |
| 검증 시계열과 유효 마스크 · 별도 입력 | `results/evaluation_dataset/latest/validation_evaluation.npz` |

- 별도 입력 파일 3개는 기존 프로젝트에서 생성·관리한 파일 사용
- 검증 메타데이터와 NPZ는 같은 실행에서 저장한 한 세트 사용
- 결과 ZIP에 포함된 모델 파일, CSV, 그래프는 별도 입력 파일 없이 열람 가능

## 실행 순서

1. **통합 CSV 점검** — 데이터 분할, 관측 간격, 유효값 확인. [데이터 특성 확인](../notebooks/data_characteristics.ipynb)
2. **구간 특징 확인** — 구간 특징 CSV 저장 및 검증 데이터의 원본·변형본 간 특징값 변화 확인. [파생변수 검토](../notebooks/feature_review.ipynb)
3. **실험 설정 저장** — 모델과 평가에 사용할 설정을 JSON으로 저장. [모델과 평가 설계](../notebooks/model_and_evaluation_design.ipynb)
4. **모델 학습 및 검증 점수 산출** — Colab CPU 환경에서 첫 셀부터 순서대로 실행. NumPy, pandas, scikit-learn, joblib, PyTorch, `PatchTSTModel`을 지원하는 Transformers 사용. 한글 그래프 표시에는 나눔고딕 사용. [모델 학습](../notebooks/model_training.ipynb)
5. **검증 결과 비교** — 검증 표와 사례 파형 저장. 2.1절에서 LOF 특징 추가 실험, 6절에서 검증 결과 요약 확인. [모델 비교](../notebooks/model_comparison.ipynb)

## 저장 결과와 재실행 범위

- `results/model_training/latest/` — 모델별 검증 점수, 학습 데이터 기준 전처리 설정, `.joblib` 모델, `.pt` 가중치 저장
- `results/model_comparison/latest/` — 통합 점수, 임계값, LOF 비교, 변형 유형별 지표, 원본·변형 쌍별 경보 결과 저장
- 결과 ZIP의 비교 CSV는 기존 검증 점수를 다시 집계한 결과. PatchTST 파형은 비교 노트북에 저장된 실행 결과에서 추출
- 노트북에 남아 있는 실행 출력에는 이전 Drive 경로가 표시될 수 있음. 재실행 결과는 파일 배치 표의 모델링 결과 경로에 저장
- 현재 실행 범위는 검증 비교까지. 팀 공통 모델과 임계값 확정 후, 검증 때와 같은 입력 특징 및 학습 데이터 기준 전처리를 적용해 Test 점수 산출
