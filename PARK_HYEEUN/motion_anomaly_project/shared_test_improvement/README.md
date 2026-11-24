# 공통 Test 평가와 LOF 개선 결과 — 박혜은

2026-11-24 · [공통 Test](../../../shared_test_dataset) · 원본 저장소 기준 커밋 `be069753bd658ab2f7efee353485b2135b87006b`

**개선 후보는 18개 특징·이웃 35개·맨해튼 거리·RobustScaler LOF이며, 증강은 채택하지 않았습니다.** Test 주 평가 570개에서 AP는 **0.5839→0.6497**, 같은 Validation 보정 정책의 F1은 **0.1728→0.3485**였습니다. 동시에 원본 알림은 **11→23개** 늘었습니다. 균형 임계값에서는 F1이 낮아져 모든 기준에서 우수한 모델이라고 결론 내리지 않습니다.

## 1. 제출용 주 평가 결과

`evaluation_role == primary` 570개 = 원본 285개 + 인위적 변형 285개. y=0은 미변형, y=1은 변형이며 실제 정상·낙상·욕창 정답이 아닙니다.

| model | policy | precision | recall | f1 | ap | auroc | tp | fp | threshold |
|---|---|---|---|---|---|---|---|---|---|
| historical | historical_q95 | 0.7045 | 0.1088 | 0.1884 | 0.5839 | 0.5889 | 31 | 13 | 1.2827 |
| baseline_calibrated | alarm_05 | 0.7179 | 0.0982 | 0.1728 | 0.5839 | 0.5889 | 28 | 11 | 1.3074 |
| improved | alarm_05 | 0.7386 | 0.2281 | 0.3485 | 0.6497 | 0.6242 | 65 | 23 | 1.1898 |

- `historical`: 지난주 65개 특징·k20·유클리드·StandardScaler 구성과 기존 임계값 **1.282721880281088** 유지. 당시 모델 파일이 저장되지 않아 동일 Train/설정으로 재학습한 재구성 baseline입니다. 이전 Train 특징과 최대 차이 3.56e-15로 일치했습니다.
- `baseline_calibrated`: 같은 재구성 baseline 모델에 이번 별도 보정 Validation에서 정한 정책 적용.
- `improved`: 탐색 Validation에서 특징·설정 선택 후, 확인 그룹의 개선 조건을 통과한 모델. 별도 보정 그룹으로 임계값 고정.
- 주 비교 정책은 `alarm_05`: **보정 Validation 원본에서 5% 이하 알림**이 되도록 보수적으로 결정한 임계값입니다. 보정 원본이 55개로 적어 실제 보정 알림은 두 모델 모두 2/55=3.64%였습니다. Test 알림 상한 5%를 보장하지 않습니다. Test 원본 알림 비율은 baseline **3.86%**, 개선 **8.07%**였습니다.
- 기존 임계값 그대로인 historical과 비교하면 F1 0.1885→0.3485, 변형 탐지 31→65, 원본 알림 13→23입니다. 이는 모델 변경과 임계값 보정 차이가 함께 포함됩니다.
- 지난주 AUROC 약 0.866은 다른 주입 유형·강도의 보조 실험입니다. 이번 공통 Test의 개선 모델 AUROC는 **0.6242**이며 두 수치를 직접 비교하지 않습니다.

![주 평가 결과](figures/primary_metrics.png)

![PR 곡선](figures/precision_recall.png)

## 2. 이번에 적용한 개선

### 움직임 특징 정리·추가

기존 움직임 특징 65개와 새로 정의한 이벤트 특징 14개, 이벤트+과거 기준선 18개를 Optuna 후보로 비교했습니다. 65개를 무조건 유지하지 않고 중복 통계가 거리 계산에 반복 영향을 줄 수 있다는 점을 고려했습니다. 최종 18개는 다음과 같습니다.

| 묶음 | 변수 |
|---|---|
| 크기·분포 | mean, std(ddof=0), max, IQR, q90, zero_fraction |
| 인접 변화 | 유효한 연속 두 시점의 절대 차이 평균·최대 |
| 국소 피크 | 연속 세 시점의 abs(가운데−양옆 평균) 최댓값 |
| 수준 변화 | 전후반 중앙값 차이 절댓값, 허용 분할점의 앞뒤 평균 차이 최댓값 |
| 변동 | 연속 세 시점 2차 차이 절댓값 평균, 상위 3개 움직임 평균, 전후반 표준편차 차이 절댓값 |
| 개인 기준선 | 현재 mean/max/q90의 과거60분 대비 표준화 차이, 현재 std/과거 std |

- 관측 마스크가 True이고 유한한 값만 사용. 유효한 0은 관측으로 유지합니다.
- 차분·국소 피크는 결측을 건너 연결하지 않습니다. 30시점 중 관측 24개 이상·연속 무효 2개 이하 조건을 유지합니다.
- 과거60분은 **현재 구간 시작 이전** 같은 환자·장비 기록에서 계산했고, 제공된 Test 설명표의 mean/std/count와 별도 대조했습니다. 과거 std는 ddof=1입니다.
- 과거 관측 24개 미만이면 선택 Train의 전역 평균·표준편차로 대체하고, 개인 표준편차 하한은 Train 전역 표준편차의 0.25배입니다. 결측 count 표기는 NaN과 0을 동등한 “과거 정보 없음”으로 정규화했습니다.
- ID·쌍 번호·라벨·평가 유형·planned magnitude는 특징에서 제외합니다. 그룹 정보는 분할·신뢰구간 계산에만 사용합니다.
- 전체 특징의 정의는 [model_core.py](model_core.py)의 `feature_frame`과 [protocol.json](results/protocol.json)의 화이트리스트를 참조하세요.

### Optuna 3개 탐색 시드

학습은 원본 Train **4,106개**만 사용했습니다. 인위적 변형 라벨은 LOF 학습에 넣지 않고 Validation의 설정 선택·임계값 보정에만 사용했습니다. 원본 Train을 임상적으로 정상이라고 확정하지 않았습니다.

Validation primary 570개를 환자·장비 분할 그룹으로 나눠 원본·변형 쌍을 함께 유지했습니다.

| 용도 | 표본 | 쌍 | 그룹 |
|---|---:|---:|---:|
| 설정 탐색 | 348 | 174 | 79 |
| 개선 확인 | 112 | 56 | 27 |
| 임계값 보정 | 110 | 55 | 27 |

- TPE 탐색 시드 7·17·37, 각 30회 = **90회**, 서로 다른 설정 **66개**.
- 후보: 특징 65/14/18개, 이웃 10~150(step 5), 유클리드/맨해튼 거리, Standard/RobustScaler.
- 목표: 탐색 그룹에서 단일 급증·수준 변화의 AP를 같은 비중으로 평균.
- 탐색 최고 설정을 선택한 후 확인 그룹에서 기존 baseline보다 macro AP가 높으면 채택하는 사전 규칙 적용. 확인 그룹에서 다른 후보를 재선택하지 않았습니다.
- 확인 macro AP: **0.6196→0.6861**. 단, 확인 그룹 27개의 AP 차이 95% 구간은 **[-0.0095, 0.1211]**로 0을 포함합니다. 확인 자료만으로 확정적 개선을 주장하지 않습니다.
- 별도 보정 그룹의 원본 점수로 알림 상한을 고정. 비교용 균형 정책은 보정 그룹에서 max(원본 알림 비율, 변형 미탐 비율)을 최소화했습니다.
- 전처리 중심·척도는 Train에만 fit. 증강 실험에서도 원래 Train 전처리를 고정했습니다.

[탐색 기록 90행](results/optuna_trials.csv) · [시드별 선택](results/search_seed_results.csv) · [고정 설정](results/selection_frozen.json)

## 3. SEED 검사와 Train 표본 변화

LOF에는 random_state가 없습니다. 동일한 입력 순서·특징·설정으로 재학습한 세 번의 Validation 점수 최대 차이는 **0**이었습니다. 이것을 모델 일반화 성능의 증거로 해석하지 않습니다. Optuna의 시드는 모델 초기화가 아니라 탐색 경로에 영향을 줍니다.

별도로 시드마다 Train의 90%(3,695개 구간)를 비복원 추출해 재학습했습니다. 구간 단위 민감도 검사이며 환자 그룹 bootstrap 신뢰구간을 대체하지 않습니다.

| seed | train_windows | confirmation_macro_ap | top5_jaccard |
|---|---|---|---|
| 7.0 | 3695.0 | 0.6908 | 0.9310 |
| 17.0 | 3695.0 | 0.6901 | 0.9310 |
| 37.0 | 3695.0 | 0.6901 | 0.9310 |

`top5_jaccard`는 전체 primary Validation에서 선택 모델의 상위 후보 집합과의 겹침입니다. 앞선 구간은 int(570×0.05)=28개를 사용했습니다.

## 4. 보수적 결측 증강 — 최종 제외

원본 Train은 모두 유지하고 5%(205개)를 복사한 뒤 가능한 경우 유효한 한 시점을 가렸습니다. 관측 24개 이상·연속 무효 2개 이하를 유지할 수 없는 복사본은 그대로 두었고, 실제 가린 시점 수를 기록했습니다. 같은 구간을 그대로 복제한 대조군도 비교했습니다.

| seed | method | added_windows | actual_hidden_points | unchanged_copies | search_macro_ap |
|---|---|---|---|---|---|
| 7 | duplicate | 205 | 0.0 | 205.0 | 0.6652 |
| 7 | masked_one | 205 | 196.0 | 9.0 | 0.6628 |
| 17 | duplicate | 205 | 0.0 | 205.0 | 0.6654 |
| 17 | masked_one | 205 | 197.0 | 8.0 | 0.6660 |
| 37 | duplicate | 205 | 0.0 | 205.0 | 0.6633 |
| 37 | masked_one | 205 | 200.0 | 5.0 | 0.6628 |

무증강 탐색 macro AP는 **0.6683**입니다. 세 masked 실험은 모두 이 값보다 낮았습니다. 세 시드 모두 무증강보다 AP가 0.005 이상 높고 동일 시드 복제 대조군도 이겨야 채택한다는 규칙을 통과하지 못해 **증강 없음**으로 확정했습니다. 데이터 증강 자체를 성능 개선으로 포장하지 않습니다.

## 5. 임계값별 교환관계와 유형별 결과

| model | policy | precision | recall | f1 | tp | fp |
|---|---|---|---|---|---|---|
| baseline_calibrated | alarm_01 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| baseline_calibrated | alarm_05 | 0.7179 | 0.0982 | 0.1728 | 28 | 11 |
| baseline_calibrated | alarm_10 | 0.6000 | 0.2316 | 0.3342 | 66 | 44 |
| baseline_calibrated | alarm_20 | 0.5882 | 0.2807 | 0.3800 | 80 | 56 |
| baseline_calibrated | balanced | 0.5692 | 0.6351 | 0.6003 | 181 | 137 |
| improved | alarm_01 | 0.7812 | 0.1754 | 0.2865 | 50 | 14 |
| improved | alarm_05 | 0.7386 | 0.2281 | 0.3485 | 65 | 23 |
| improved | alarm_10 | 0.6852 | 0.2596 | 0.3766 | 74 | 34 |
| improved | alarm_20 | 0.6331 | 0.3754 | 0.4714 | 107 | 62 |
| improved | balanced | 0.6008 | 0.5544 | 0.5766 | 158 | 105 |

균형 정책에서는 baseline F1 **0.6003**, 개선 **0.5766**으로 낮아졌습니다. 개선 모델이 모든 운영 기준에서 우수하지 않습니다. 현장 알림 부담을 먼저 정한 뒤 운영 임계값을 별도로 결정해야 합니다. Test 결과를 보고 이번 제출 주 정책을 바꾸지는 않았습니다.

![알림 교환관계](figures/alarm_tradeoff.png)

| model | scope | precision | recall | f1 | tp | fp |
|---|---|---|---|---|---|---|
| baseline_calibrated | isolated_spike | 0.6667 | 0.0685 | 0.1242 | 10 | 5 |
| baseline_calibrated | level_shift | 0.7500 | 0.1295 | 0.2209 | 18 | 6 |
| improved | isolated_spike | 0.5897 | 0.1575 | 0.2486 | 23 | 16 |
| improved | level_shift | 0.8571 | 0.3022 | 0.4468 | 42 | 7 |

![유형별 재현율](figures/type_recall.png)

변동 폭 증가 auxiliary 60개는 주 평가와 분리했습니다. 개선 모델 alarm_05에서 변형 탐지 3/30, 원본 알림 2/30, F1 0.1714입니다. 상세 44개 집계 행은 [test_metrics.csv](results/test_metrics.csv)에 있습니다.

## 6. 신뢰구간

primary Test의 **133개 그룹**을 원본·변형 쌍과 함께 재표집한 paired bootstrap 2,000회, 시드 20261124, percentile 95% 구간입니다. 비교는 같은 보정 정책을 적용한 baseline 대비 개선 모델입니다.

| 차이 | 점추정 | 조건부 95% 구간 |
|---|---:|---:|
| AP | +0.0658 | [+0.0381, +0.0879] |
| F1(alarm_05) | +0.1757 | [+0.1127, +0.2372] |
| 재현율(alarm_05) | +0.1298 | [+0.0824, +0.1779] |

이 범위는 고정된 모델·임계값과 현재 Test 그룹에 조건부입니다. 학습 자료·Optuna·특징 선택·임계값 추정 불확실성은 포함하지 않습니다. 지난주에도 같은 원본 Test 환자·구간을 살펴봤고 팀원 공개 결과가 존재하므로, 완전 미공개 신규 최종 평가나 임상 검증으로 해석하지 않습니다. 이번 튜닝 자체에는 Test 점수·라벨을 사용하지 않았습니다.

![조건부 신뢰구간](figures/paired_intervals.png)

## 7. 입력 검증·모델 재적용

- 업로드된 Test NPZ SHA256: `6a15f9a3c5b4528d46de299c09dbca62ff6ac3d622c68ecc92da9399773856f3` — 팀 README와 일치.
- 첨부 Test 설명표는 저장소 설명표와 바이트 단위로 일치.
- 배열 630×30×4의 sample/pair/label 순서, Train-Test 원래 행 비중복, Validation-Test 그룹 비중복, 모든 Test 품질 기준 통과 확인.
- 이전 baseline 학습 특징 재현, 모델 저장 후 다시 읽기 점수 완전 일치.
- 저장 모델과 고정 임계값으로 **44개 집계 행 재계산·일치 확인**.
- 마스크·시간 간격·기준선 대체·특징 화이트리스트·품질 보류·동점 임계값의 단위 테스트 **8개 통과**.
- 최초 Test 입력 검사에서 과거 기록 없는 count=NaN과 원본 감사표의 count=0 차이로 중단됐습니다. “정보 없음” 표기를 정규화한 뒤 이미 고정한 모델·임계값을 그대로 적용했습니다. 설정·임계값 재탐색은 하지 않았습니다.

[검증 기록](results/verification.json) · [모델 파일 지문](results/verification.json) · [모델 3개](models)

### 관측량·과거 기록별 진단

[관측량·과거 기록별 집계](results/missingness_history_metrics.csv)도 추가했습니다. 개선 모델의 원본 알림은 관측 24~26개에서 7/64(10.94%), 27~28개에서 9/150(6.00%), 29~30개에서 7/71(9.86%)였습니다. 과거 기준선이 충분한 237쌍에서 변형 탐지 61개, 과거 부족 48쌍에서 4개였습니다. 표본 수와 탐지 난이도가 달라 인과적 효과로 해석하지 않습니다. 과거 기록이 부족한 시작 구간에 대한 추가 검증이 필요합니다.

## 8. SmartBIG 적용 준비

계정·연동 명세가 아직 없어 실제 SmartBIG 연결·배포는 수행하지 않았습니다. 로컬 어댑터 [predict.py](predict.py)는 원래 단위 움직임 30개와 bool 마스크, 선택적 과거60분 mean/std/count를 받아 점수·검토 필요 여부를 반환합니다. 관측 부족이면 `insufficient_data`로 보류합니다. 확률·임상 위험 확정값을 출력하지 않습니다.

연동 시 1분 간격 timestamps를 전달하고, 과거 기준선은 반드시 현재 구간 이전 같은 환자·장비로 계산해야 합니다. 계정 전달 후 실제 데이터 필드·시간대·단위·마스크 매핑과 운영 임계값을 확인해야 합니다. 현재 `alarm_05`는 연구 비교 정책으로 `operating_policy_confirmed=False`입니다.

## 9. 실행

저장소 루트에서 다음과 같이 실행합니다. 결과 검증은 재학습·튜닝 없이 저장 모델을 재적용합니다.

```bash
python -m pip install -r PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/requirements.txt
python PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/verify.py --dataset shared_test_dataset --results PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/results
python -m unittest discover -s PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/tests -v
python PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/predict.py --model PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/models/improved.joblib --input PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/example_input.json --policy alarm_05
```

전체 개발 재현은 원본 ZIP의 CSV를 `data/patient_model_dataset.csv`에 풀고 실행합니다. 새 결과 경로를 사용하세요. 이미 Test 집계가 있는 폴더에서는 재탐색을 막고 verify.py 사용을 안내합니다.

```bash
python PARK_HYEEUN/motion_anomaly_project/shared_test_improvement/run.py --repository . --source-csv data/patient_model_dataset.csv --test-npz shared_test_dataset/test_evaluation.npz --test-metadata shared_test_dataset/test_metadata.csv --out work/park_shared_reproduction --trials-per-seed 30
```

원본 CSV·환자별 점수·샘플별 특징·개발 캐시는 업로드하지 않았습니다. 모델 스냅샷·집계·설정·그림만 본인 폴더에 추가했습니다. pickled 모델의 클래스는 같은 폴더의 model_core.py에서 로드합니다.

## 10. 참고 및 기여 구분

- 박혜은 기존 [65개 특징 모델과 이전 평가](../ACTUAL_RESULTS.md): 이번 baseline과 기존 임계값의 출처.
- 엄태경 [공통 Test 평가](../../../EOM_TEAKYOUNG/motion_anomaly_detection/model_comparison/shared_test_evaluation): 국소 피크·전후반 수준 차이, 임계값 재보정과 모델 개선 효과를 분리하는 관점 참고.
- 김용준 [LOF refinement](../../../KIM_YONGJOON/model/lof_refinement) 및 [seed_optuna](../../../KIM_YONGJOON/model/seed_optuna): 과거60분 기준선, 그룹 분할, 같은 복사본 대조군, 그룹 신뢰구간 개념 참고.
- 김주연 전처리·평가 배열은 동일 커밋의 `KIM_JUYEON/anomaly_detection/results/`에서 읽음.
- 위 코드를 통째로 실행하거나 다른 팀원 결과를 본인 결과로 사용하지 않았습니다. 이번 특징·탐색·증강·평가 코드는 본 폴더에서 별도 구현하고 실제 실행한 결과입니다.
- [scikit-learn LOF](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html), [Optuna TPE](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).

팀 전체 우승 모델 선정은 같은 데이터·알림 정책·실현된 원본 알림 부담을 맞춘 비교가 필요합니다. 이번 결과는 본인 모델의 개선 후보 평가이며 팀 전체 최우수 모델 확정이 아닙니다.
