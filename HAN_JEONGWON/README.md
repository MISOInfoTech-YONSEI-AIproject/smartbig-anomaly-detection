# 한정원 — 센서 전처리 및 이상탐지 학습 입력 구성

제공된 5개 파일을 정제하여 환자·시각 통합, 충돌값 격리, 15분 특징 생성과 시간순 학습 분할을 수행한 개인 작업입니다. 공유 모델의 확정 기준은 아닙니다.

## 자료 구성

아래 링크는 실제 저장소에 올라간 파일입니다. 문서는 클릭하면 설명이 열리고, Python 파일은 구현 코드를 확인할 수 있습니다.

| 자료 | 위치 |
|---|---|
| 전처리 기준·사용 안내 | [상세 안내서](docs/pipeline_guide.md) |
| 특징·단위·코드·품질 표시 명세 | [데이터 명세](data_dictionary.md) |
| 어려웠던 점과 판단 이유 | [전처리 판단 기록](docs/preprocessing_decisions.md) |
| 팀원과의 비교·전후 차이 | [비교 보고서](docs/team_comparison.md) |
| 처리 결과·주의사항 | [품질 보고서](quality_report.md) |
| 전처리 구현 | [preprocess.py](preprocess.py) |
| 결과 검증 코드 | [verify_outputs.py](verify_outputs.py) |
| 설정·실행 환경 | [config.json](config.json), [requirements.txt](requirements.txt) |
| 실행 집계·검사 결과 | [실행 요약](quality/summary.json), [독립 검사](quality/independent_validation.json) |
| 전체 열의 타입·결측·고유값 | [column_profile.csv](quality/column_profile.csv) |
| 학습 전처리 파라미터 | [preprocessor.json](ml/preprocessor.json) |
| 행수 비교·그림 | [비교 CSV](sample_results/summary/preprocessing_comparison.csv), [그래프](figures/preprocessing_row_comparison.png) |
| 공유 코드 체크섬 | [code_manifest.json](code_manifest.json) |

## 주요 결과

- 정상 필드 수로 읽은 gateway 181,631행, motion 182,000행
- 동등 중복 정리와 충돌값 격리 후 gateway 178,203행, motion 178,494행
- 충돌 시간도 남긴 환자·시각 통합표 180,000행
- 15분 특징 12,909구간, 품질·입원일·경계 조건 통과 9,846구간
- 기본 학습 입력: 움직임 6개 통계와 재실·이탈 비율, 각각의 결측 표시

## 전후 비교 그래프

![기본안별 센서 행 수](figures/preprocessing_row_comparison.png)

김용준 기본안은 조사용 정규화 표에 원본 행을 보존하고, 한정원 분석용 표는 동등 중복을 줄이고 충돌값을 격리합니다. 행 보존율은 처리 목적의 차이이며 탐지 성능 비교가 아닙니다. 자세한 근거와 결측·보간 전후 수치는 [팀원 비교 보고서](docs/team_comparison.md)에 있습니다.

## 재실행

Python 3.12 환경에서 검증했습니다. 원본 5개를 개인 환경의 `HAN_JEONGWON/data/raw/`에 넣습니다.

```bash
cd HAN_JEONGWON
python -m pip install -r requirements.txt
python preprocess.py --input-dir data/raw --output-dir results_private
python verify_outputs.py --output-dir results_private
```

이 구현은 로컬 Python 실행용입니다. Colab에서 실제 실행을 검증한 노트북은 포함하지 않았습니다. 파이프라인 검사 15개와 저장 결과 독립 계산 검사 69개는 [검증 파일](quality/independent_validation.json)과 [품질 보고서](quality_report.md)에서 확인할 수 있습니다.

## 실행하면 생성되는 상세 데이터

아래는 `results_private/` 아래에 생성되는 파일입니다. 환자·장비 식별자가 포함되어 GitHub 링크로 공유하지 않았습니다.

| 생성 경로 | 용도 |
|---|---|
| `features/patient_sensor_1min.csv` | 환자·시각 통합, 결측·충돌 표시, 대시보드 입력 |
| `features/patient_features_15min.csv` | 15분 통계·변화량·관측률 |
| `ml/train_scaled.csv`, `ml/validation_scaled.csv`, `ml/test_scaled.csv` | 시간순 분할 및 변환한 비지도 모델 입력 |
| `clean/` | 정제된 센서·목록·장비·간호·기존평가 표 |
| `quality/row_audit.csv` | 제외·격리 사유와 원본 행 추적 |
| `quality/label_alignment_audit.csv` | 판정과 특징 시각의 일치 여부 |

## 사용 시 유의점

기본안은 센서값을 보간하거나 평활화하지 않습니다. 게이트웨이 채널 의미·일부 코드·부동시간 단위가 미확정이라 기본 모델은 움직임 중심의 비지도 탐색용입니다. 실제 센서 범위는 6/1~6/8이며 환자당 약 3시간입니다. 기존 위험도·판정은 학습 입력과 분리했습니다. 아직 모델 성능이나 임상 위험도 개선을 검증한 단계는 아닙니다.
