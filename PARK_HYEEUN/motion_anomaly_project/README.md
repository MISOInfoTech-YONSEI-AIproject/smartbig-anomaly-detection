# 움직임 파생변수 기반 이상탐지 모델 5종 비교

30시점 후보를 움직임 특징 한 행으로 요약하고 Isolation Forest, LOF, One-Class SVM, PCA 재구성 오차, Autoencoder를 동일한 입력으로 비교합니다.

**실제 통합 CSV의 실행 결과를 추가했습니다.** [실험 결과·그래프·발표 추천 모델](ACTUAL_RESULTS.md)을 먼저 확인하세요. 추천은 움직임 특징 65개를 사용한 LOF이며, 인위적 변화 주입 실험의 보조 지표를 기준으로 선정했습니다. 정답 라벨이 없어 임상적 최고 성능을 뜻하지 않습니다.

## 파일

- `motion_experiment.py`: 입력 검사 → 후보 구성 → 특징 생성 → Train 전처리 → 모델 비교 → CSV·그래프 저장
- `motion_model_comparison.ipynb`: Google Colab 실행 안내와 코드
- `FEATURE_SPEC.md`: 특징 계산 정의·최소 관측 조건
- `EXPERIMENT_PLAN.md`: 모델 선정 이유와 공통 평가·발표 방법
- `requirements.txt`: 실행 패키지
- `tests/test_pipeline.py`: 마스크·시간 공백·분할 검사 및 합성 데이터 통합 검증
- `VERIFICATION.md`: 제작 시 확인 범위

## 입력 데이터

권장: 기존 3단계 결과 `sequence_checked_dataset.parquet`. 통합 CSV `patient_model_dataset.csv`도 지원합니다.

필수 열: `patient_id, timestamp, split, sequence_id, motion_index, motion_index_mask`.
선택 열: `motion_residual_ma3, motion_residual_ma3_mask, immobility_raw, immobility_raw_mask, motion_conflict, motion_conflict_motion_index, device_id, split_group_id`.

잔차·부동시간 열과 마스크 쌍이 있으면 추가 특징을 생성합니다. 원본 `risk_label`·후보 이탈 라벨은 입력 특징이나 정답으로 사용하지 않습니다. 시간은 UTC로 읽어 경과 시간을 보존합니다. 원자료는 시간대가 명시된 시각을 사용하세요.

기존 환자·split·sequence_id 경계와 60초가 아닌 간격에서 분리하고, 길이/stride 30으로 후보를 다시 구성합니다. 유효 움직임값 24개 이상, 연속 무효 최대 2개인 후보를 선택합니다. 같은 데이터에서는 기존 criterion_2와 같은 기준을 적용하지만, 기존 window_id를 재사용하지 않고 `motion_0000001` 형식으로 새 식별자를 만듭니다. 기존 후보와 연결할 때 환자·구간·시작/종료 시각을 사용하세요. 30시점의 첫 시각과 마지막 시각 차이는 29분입니다.

관측된 장비·환자·split_group_id가 분할을 넘으면 실행을 중단합니다. 장비·그룹 열이 없으면 해당 검사는 수행하지 않습니다. 장비 식별자 결측은 중복 검사에서 제외됩니다.

## 로컬 실행

```bash
python -m pip install -r requirements.txt
python motion_experiment.py --data data/patient_model_dataset.csv --out results/baseline
```

Parquet 사용 예:

```bash
python motion_experiment.py --data data/sequence_checked_dataset.parquet --out results/baseline
```

기본 실행은 Validation만 점수화합니다. 특징·모델 설정과 검토 기준을 확정한 후 Test를 확인하세요.

```bash
python motion_experiment.py --data data/sequence_checked_dataset.parquet --out results/final --include-test
```

재실행 시 같은 출력 파일은 덮어씁니다. 후보 기준과 Train 임계값은 고정하고, 기본 상위 확인 비율은 5%입니다. 이를 위험 비율로 해석하지 않습니다. 설정: `--seed 42 --top-fraction 0.05`. 최소 Train 후보 20개, Validation 후보 1개가 필요합니다. One-Class SVM은 대규모 데이터에서 느려질 수 있습니다.

Google Colab에서는 이 폴더를 Drive에 풀고 노트북의 프로젝트·데이터 경로를 수정한 다음 위에서 아래로 실행합니다.

## 생성 파일

| 파일 | 용도 |
|---|---|
| features.csv | 선택된 전체 후보의 특징과 품질 정보 |
| feature_dictionary.csv | 특징별 Train 관측률·최종 사용 여부·제외 이유 |
| experiment_config.json | Train 임계값·대체값·표준화 기준·선택 특징·모델 설정·환경 버전 |
| comparison.csv | 모델별 실행 시간·시드 안정성·품질 편향 비교 |
| validation_scores.csv | 모델별 이상점수와 상위 후보 여부 |
| validation_review_candidates.csv | 5개 모델 상위 후보 합집합과 검토 기록 칸 |
| validation_top_overlap.csv | 모델 간 상위 후보 Jaccard 겹침 |
| validation_*_scores.png | 모델별 점수 분포 |
| validation_*_waveforms.png | 상위 3개와 중간 점수 후보 파형 |
| validation_overlap.png | 모델 간 상위 후보 겹침 그림 |

`--include-test`이면 test 접두어 파일도 생성합니다. 그래프의 window_id로 CSV의 환자·시간을 연결할 수 있습니다. 결과 CSV에는 식별 정보가 포함되므로 `.gitignore`로 제외하며, 발표용으로 검토한 집계·익명화 그래프만 명시적으로 공유하세요.

## 검증

```bash
python -m unittest discover -s tests -v
```

테스트는 임시 합성 데이터를 사용하며 실제 위험 감지 성능을 나타내지 않습니다. 원본 전처리 파일은 수정하지 않습니다. 패키지 설치 후 첫 실제 실행에서는 선택 후보가 예상한 5,848개인지 확인하세요. 다르면 후보 기준·원본 데이터 버전부터 대조하세요.

## 추가 실행 코드

- `stress_evaluation.py`: Validation에서 기본 6개·확장 65개 움직임 특징과 모델 5종의 인위적 변화 민감도 비교
- `final_evaluation.py`: Validation 보조 지표로 설정 고정 후 Test 1회 확인
- `ACTUAL_RESULTS.md`: 실제 실행 결과·비교표·그림·선정 근거·한계
- `experiment_results/`: 집계 CSV·설정·그래프. 원본 환자별 데이터는 제외

## 발표 자료

[PowerPoint·PDF·발표 대본 다운로드](presentation/README.md) — 본 발표 13장(약 9분)과 부록 3장.

## 2026-11-24 공통 Test 개선 실험

[공통 Test 평가·Optuna·SEED·증강·신뢰구간 결과](shared_test_improvement/README.md) — 18개 특징 LOF 개선 후보, 모델 스냅샷과 SmartBIG 로컬 추론 어댑터 포함.
