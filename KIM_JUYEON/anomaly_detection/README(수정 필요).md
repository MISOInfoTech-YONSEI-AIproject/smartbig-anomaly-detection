# 움직임 기반 이상탐지 모델 개발·비교(수정 필요)

- 프로젝트: 실시간 이상 위험 감지 시스템
- 현재 목표: 새로운 환자의 30시점 관측 구간에 대한 움직임 패턴 특이성 점수·검토 우선순위 산출
- 구현 범위: 규칙 기반 기준 모델 1개·AI 모델 2개 비교, Autoencoder 잠정 선택, 추론 코드 저장·재현 확인
- 현재 상태: Validation 기반 초기 개발 완료·높은 오탐률 개선 필요·Test 평가 보류
- 문서 작성 기준: 노트북 실행 후 공유된 결과·파일 경로

## 1. 배경과 분석 범위

- 센서 파형에서 평소와 다른 움직임 크기·급변·변동 양상 탐색
- 통합본의 확정 위험 라벨 부재: `risk_label=-1`, `label_mask=0`
- 파형의 급증만으로 비정상 행동·환자 위험 확정 곤란: 정상적인 몸 돌리기 등도 포함 가능
- 학습: 원본 Train만 사용·위험 라벨과 인위적 변형 자료는 학습에서 제외
- 정량 평가: 동일 원본 구간에 통제된 변형을 적용한 쌍으로 탐지 특성 비교
- 실제 파형 검토: 결과 설명·해석에 활용·확정 정답으로 사용하지 않음
- 점수 의미: 움직임 패턴의 특이성·임상적 위험 확률로 해석하지 않음

## 2. 폴더와 노트북 구성

- 권장 배치: 프로젝트 루트의 `anomaly_detection/`에 노트북 6개와 본 README 배치
- 결과 폴더: 프로젝트 루트의 `results/` 유지·기존 Colab 경로 변경 불필요
- 통합본: GitHub 저장소에 미포함·Colab 실행용 Google Drive의 기존 `data/` 경로에 별도 보관
- GitHub 배치: `data/` 폴더 생성·통합본 업로드 불필요
- 실제 디렉터리명: `results/` 사용·`result/`와 구분

| 위치 | 내용 |
| --- | --- |
| [01_detection_goal_and_evaluation.ipynb](01_detection_goal_and_evaluation.ipynb) | 탐지 목표·학습 방향·분할 정책·통제된 변형 평가 설계 |
| [02_evaluation_dataset.ipynb](02_evaluation_dataset.ipynb) | 변형 생성·파생 변수 재계산·Train 설정 표준화·평가 자료 저장 |
| [03_rule_baseline.ipynb](03_rule_baseline.ipynb) | 규칙 점수 산출·Validation 임계값 선택·오탐·미탐 분석 |
| [04_ai_models.ipynb](04_ai_models.ipynb) | Isolation Forest·Autoencoder 학습·검증·모델 저장 |
| [05_model_comparison_and_selection.ipynb](05_model_comparison_and_selection.ipynb) | 공통 Validation 비교·Autoencoder 잠정 선택 |
| [06_inference_pipeline.ipynb](06_inference_pipeline.ipynb) | 모델 복원·표준화·추론 함수·별도 모듈 재현 확인 |
| [docs/evaluation_protocol.md](docs/evaluation_protocol.md) | 변형 조건·지표·임계값·평가 해석 범위 |
| [docs/inference_guide.md](docs/inference_guide.md) | 추론 입력 규격·실행 예시·정밀도 보존·파일 이동 시 처리 |

- 노트북명: 위 파일명으로 통일해 배치 시 링크 연결
- 본 문서의 결과 링크: 저장소의 `results/` 아래 지정 위치에 실제 Colab 산출물을 복사한 후 연결
- 링크 구분: GitHub 미포함 통합본은 파일명·Drive 경로로 안내·공유할 결과표·설정·추론 코드 등의 상대 링크 유지
- 현재 문서 묶음: Markdown 문서만 포함·노트북과 결과 자료는 별도 배치 필요

## 3. 입력 자료와 분할

- 통합본: `patient_model_dataset.csv`·180,000행·145열
- 파일 크기로 인해 GitHub 저장소에 미포함·다운로드 링크 미제공
- Colab 실행 전 Google Drive에 별도 배치 필요
  - 경로: `/content/drive/MyDrive/risk_project/data/patient_model_dataset.csv`
- 분석 입력: `motion_index`, `motion_ma3`, `motion_residual_ma3`, `motion_delta1`
- 마스크: 각 변수의 `_mask` 열·1 또는 `True`인 위치만 사용
- 입력 형태: 구간당 `(30, 4)`·1분 간격 30시점
- 기존 환자·장비 그룹 분할 유지·행이나 윈도우 재분할 미수행
- 표준화 설정: 선택된 Train 후보의 중복 없는 원본 123,180행에서 산출한 기존 설정 재사용
- 결측 처리: 모델 입력의 무효 위치는 0·마스크로 구분하고 복원 오차에서 제외

| 분할 | 원본 선택 윈도우 수 | 사용 목적 |
| --- | ---: | --- |
| Train | 4,106 | 원본 자료로 모델 학습 |
| Validation | 865 | 학습 상태 검토·실험 성능 비교·임계값 및 잠정 모델 선택 |
| Test | 877 | 평가 자료 생성·저장 완료·모델 성능 평가 미수행 |

- 입력 준비 근거: [윈도우 목록](../results/model_input_preparation/latest/selected_windows.csv), [기존 표준화 설정](../results/model_input_preparation/latest/normalization_config.json)
- 설계 근거: [탐지·평가 설정](../results/detection_goal_and_evaluation/latest/design_config.json)

## 4. 통제된 변형 평가 자료

- 평가 단위: 윈도우·30시점마다 점수 1개
- 실험 라벨: 미변형 0·변형 1·환자 정상/위험 라벨과 구분
- 원본과 변형 쌍 구성·세 방법에 동일 자료 적용
- 주 평가: 단일 급증·수준 변화
- 보조 평가: 변동 폭 증가·생성 성공 자료 부족으로 주 평가와 분리
- 실패 자료: 생성 이력에 보존·성공 자료만 평가 배열에 포함
- 미변형 자료: 정상으로 확정된 자료가 아닌 원본 대조군

| 분할 | 주 평가 쌍 | 보조 평가 쌍 | 전체 쌍 | 원본+변형 표본 수 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 285 | 39 | 324 | 648 |
| Test | 285 | 30 | 315 | 630 |

- 자료 근거: [평가 자료 설정](../results/evaluation_dataset/latest/dataset_config.json), [변형 배정](../results/evaluation_dataset/latest/transformation_assignments.csv), [생성 이력](../results/evaluation_dataset/latest/generation_log.csv)
- 평가 배열: [Validation](../results/evaluation_dataset/latest/validation_evaluation.npz), [Test](../results/evaluation_dataset/latest/test_evaluation.npz)
- 표본 정보: [Validation 메타데이터](../results/evaluation_dataset/latest/validation_metadata.csv), [Test 메타데이터](../results/evaluation_dataset/latest/test_metadata.csv)
- 상세 조건: [평가 설계·지표 정의](docs/evaluation_protocol.md)

## 5. 비교 방법과 Validation 결과

| 방법 | 학습·점수 산출 방식 |
| --- | --- |
| 규칙 기반 기준 모델 | 유효 위치에서 표준화 값의 절댓값 최댓값 산출·학습 미수행 |
| Isolation Forest | 원본 Train의 구간별 요약 특성 28개로 비지도학습·`-score_samples` 사용 |
| Autoencoder | 유효값 일부 가리기 기반 자기지도 복원 학습·추론 시 유효 위치 평균 제곱 복원 오차 사용 |

- 임계값 선택: Validation 주 평가 2종의 F1을 동일 가중 평균해 최대화
- 동점 처리: 전체 FP 최소·그다음 높은 임계값 선택
- 보조 평가 자료: 임계값 선택에 사용하지 않음
- 아래 정밀도·재현율·오탐률·미탐률: 주 평가 표본 전체 합산
- 아래 F1: 주 평가 종류별 F1의 동일 가중 평균

| 방법 | 주 평가 평균 F1 | 정밀도 | 재현율 | 오탐률(%) | 미탐률(%) | 저장 임계값 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 0.678797 | 0.518519 | 0.982456 | 91.228070 | 1.754386 | 0.0732409656047821 |
| Isolation Forest | 0.669029 | 0.503546 | 0.996491 | 98.245614 | 0.350877 | 0.39210762378706804 |
| 규칙 기반 기준 모델 | 0.667428 | 0.505415 | 0.982456 | 96.140351 | 1.754386 | 1.2951372861862183 |

- 항상 경보 기준의 평균 F1: 0.666667
- Autoencoder의 기준 대비 F1 개선: 약 0.0121·개선 폭 제한적
- Autoencoder 주 평가 혼동행렬: TP 280·FP 260·FN 5·TN 25
- 오탐률 91.23%: 미변형 대조군 285개 중 260개에 경보 발생
- 해석: 변형 탐지 재현율은 높지만 미변형 구간 구분 능력 부족
- 방법별 점수 단위 상이·임계값 크기 자체로 성능 비교 불가

- 결과 근거: [공통 비교표](../results/model_comparison/latest/validation_comparison.csv), [변형 종류별 비교표](../results/model_comparison/latest/validation_type_metrics.csv)
- 방법별 설정: [규칙 기반](../results/rule_baseline/latest/baseline_config.json), [Isolation Forest](../results/ai_models/isolation_forest/latest/model_config.json), [Autoencoder](../results/ai_models/autoencoder/latest/model_config.json)

## 6. 잠정 선택과 추론 구현

- 잠정 선택: Autoencoder·비교한 세 방법 중 평균 F1 최고·오탐률 최저
- 선택 목적: 추론 코드 연결과 후속 개선을 위한 초기 모델 선정
- 성능 판단: 운영 적용·실제 환자 위험 탐지 성능 입증 미완료
- 선택 근거: [잠정 선택 설정](../results/model_comparison/latest/selection_config.json)

| 항목 | 확인 결과 |
| --- | --- |
| 저장 가중치 | 복원·평가 모드 설정 완료 |
| 모델 입력·출력 | 구간당 `(30, 4)` |
| 원본 입력 경로 | 파생 변수 계산 완료 배열 → 기존 설정 표준화 → 복원 오차 → 경보 |
| 경보 조건 | 점수 `>= 0.0732409656047821` |
| 전체 유효값 부재 | 점수·경보 결측·`unscorable` 반환 |
| Validation 648개 | 정밀도 복원 후 표준화 입력·경보 완전 일치·점수 최대 절대 차이 0.0 |
| 저장 추론 모듈 | 별도 모듈 불러오기·기존 점수 및 경보 재현 확인 완료 |

- 정밀도 문제: 기존 `X_raw`의 float32 저장으로 표준화 재계산 시 경보 1개 불일치
- 해결: 기존 평가 파일 유지·float64 원본 별도 복원 및 저장·추론 재현 확인
- 근거: [원본 정밀도 복원 설정](../results/evaluation_dataset/precision_recovery/latest/recovery_config.json)
- 추론 파일: [movement_inference.py](../results/inference_pipeline/latest/movement_inference.py)
- 추론 설정: [inference_config.json](../results/inference_pipeline/latest/inference_config.json)
- 재현 결과: [validation_inference.csv](../results/inference_pipeline/latest/validation_inference.csv)
- 실행 방법: [추론 사용 안내](docs/inference_guide.md)

## 7. 실행·재현 순서

1. Google Drive의 `risk_project/data/`에 통합본, `risk_project/results/model_input_preparation/`에 기존 모델 입력 준비 산출물 배치·GitHub의 `data/` 폴더는 불필요
2. `01`에서 탐지·평가 조건 확정
3. `02`에서 평가 자료 생성·저장 및 원본 정밀도 보존용 9번 소주제 실행
4. `03`, `04`에서 규칙 기반·AI 모델의 Validation 결과와 모델 저장
5. `05`에서 공통 비교·잠정 선택 설정 저장
6. `06`에서 모델 복원·정밀도 보존 원본 연결·추론 모듈 검증 및 저장

- 실행 환경: Google Colab·프로젝트 루트 `/content/drive/MyDrive/risk_project`
- 주요 의존성: NumPy·pandas·scikit-learn·joblib·PyTorch
- Autoencoder 학습·추론 검증: CUDA 사용
- 모델만 사용 시: [추론 사용 안내](docs/inference_guide.md)의 기존 저장 모델 불러오기 절차 사용·재학습 불필요
- `latest/`: 재실행 시 덮어쓰기 가능·수정 실험 전 현재 모델·설정·결과를 함께 버전 보관
- 저장 설정의 절대 경로·SHA-256 검사 사용·파일 이동 시 경로 연결 수정 필요

## 8. 완료 범위와 후속 작업

| 항목 | 현재 상태 |
| --- | --- |
| 규칙 기반·AI 모델 비교 | Validation 비교 완료 |
| 정밀도·재현율·F1 및 오탐·미탐 분석 | 통제된 변형 평가 범위에서 완료 |
| 경보 임계값 | 기존 Validation 기준 값 저장·오탐 개선 필요 |
| 임상 위험도 등급·환자 우선순위 타당성 | 미검증·특이성 점수와 별도 정의 필요 |
| 모델·전처리 설정 및 추론 코드 | 저장·재현 확인 완료 |
| 실시간 센서 수신·파생 변수 생성·서비스 연결 | 본 추론 모듈 범위 밖·후속 구현 필요 |
| Test 최종 성능 평가 | 미수행·모델과 기준 확정 후 진행 |

- 후속 검토: 오탐 허용 수준을 반영한 임계값 선택·점수 산출 방식·변형 강도별 탐지 특성
- 입력 품질 개선: 최소 유효값 기준·관측 부족 구간의 처리 정책
- 평가 보완: 변형 생성 실패에 따른 조건 편향·실제 사건 근거 확보·그룹별 결과 차이
- 최종 평가: 수정 과정에서 Test 성능을 반복 확인하지 않고 설계 고정 후 평가
- 현재 결론: 움직임 패턴 특이성 분석의 비교·추론 흐름 구현 완료·탐지 성능 개선과 실제 위험 해석의 추가 검증 필요
