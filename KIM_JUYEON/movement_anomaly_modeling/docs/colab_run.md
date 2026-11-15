# Colab 실행 안내

[README로 돌아가기](../README.md)

## 파일 배치

압축을 풀어 나온 `KIM_JUYEON` 폴더를 Google Drive의 `MyDrive/risk_project/` 아래에 둔다. 노트북은 `risk_project`를 프로젝트 루트로 사용하며, 경로가 다르면 각 노트북 첫 코드 셀의 `PROJECT_DIR`을 사용 중인 경로에 맞춘다.

| 항목 | `MyDrive/risk_project/` 기준 경로 |
| --- | --- |
| 노트북 | `KIM_JUYEON/movement_anomaly_modeling/notebooks/` |
| 모델링 결과 저장 위치 | `KIM_JUYEON/movement_anomaly_modeling/results/<단계>/latest/` |
| 통합 CSV · 별도 입력 | `data/patient_model_dataset.csv` |
| 검증 표본 메타데이터 · 별도 입력 | `results/evaluation_dataset/latest/validation_metadata.csv` |
| 검증 시계열과 유효 마스크 · 별도 입력 | `results/evaluation_dataset/latest/validation_evaluation.npz` |

세 입력은 기존 프로젝트에서 생성·관리하는 파일이다. 검증 메타데이터와 NPZ는 같은 실행에서 저장한 한 세트를 사용한다. 결과 ZIP에 포함된 모델, CSV, 그래프는 입력 파일 없이 열어볼 수 있다.

## 실행 순서

1. [데이터 특성 확인](../notebooks/data_characteristics.ipynb)에서 통합 CSV의 분할, 관측 간격과 유효성을 점검한다.
2. [파생변수 검토](../notebooks/feature_review.ipynb)에서 구간 특징 CSV를 저장하고 검증 원본·변형 쌍의 특징 변화를 확인한다.
3. [모델과 평가 설계](../notebooks/model_and_evaluation_design.ipynb)에서 실험 설정 JSON을 생성한다.
4. [모델 학습](../notebooks/model_training.ipynb)을 위에서부터 실행한다. Colab CPU 환경에서 NumPy, pandas, scikit-learn, joblib, PyTorch와 `PatchTSTModel`을 지원하는 Transformers를 사용한다. 한글 그래프는 나눔고딕이 설치된 환경에서 표시한다.
5. [모델 비교](../notebooks/model_comparison.ipynb)를 실행해 검증 표와 사례 파형을 저장한다. 2.1절은 LOF 특징 추가 실험, 6절은 검증 결과 요약이다.

## 저장 결과와 재실행 범위

- `results/model_training/latest/`에 모델별 검증 점수, 학습 전처리 기준, `.joblib` 모델과 `.pt` 가중치를 저장한다.
- `results/model_comparison/latest/`에 통합 점수, 임계값, LOF 비교, 변형별 지표와 쌍별 경보를 저장한다. 이 패키지의 비교 CSV는 업로드된 검증 점수에서 재집계했고, PatchTST 파형은 비교 노트북에 저장된 실행 결과에서 가져왔다.
- 노트북에 남아 있는 실행 출력은 업로드 당시 기록이며 이전 Drive 경로가 보일 수 있다. 다시 실행하면 위 표의 모델링 결과 경로에 저장된다.
- 이 패키지는 검증 비교까지 포함한다. 최종 평가에서는 팀에서 모델과 임계값을 확정한 뒤 같은 입력 특징과 학습 전처리 기준으로 Test를 채점한다.
