# 실제 통합 CSV 실행 결과와 발표 추천 모델

## 결론

**발표 추천 모델: 움직임 파생변수 65개를 사용한 LOF(Local Outlier Factor).**
선정 기준은 Validation의 네 가지 인위적 변화 주입 실험에서 평균 AUROC가 가장 높았다는 점입니다. 이는 실제 위험 정답에 대한 성능 순위가 아닙니다.

- 입력: 저장소의 patient_model_dataset.zip 내부 CSV. 180,000행·145열, 환자 식별자 1,000개.
- 원자료가 실제 임상 관측인지 합성 자료인지에 대한 출처 검증은 수행하지 않았습니다.
- 후보: Train 4,106 / Validation 865 / Test 877, 총 5,848개. 길이 30, stride 30.
- 생성 특징: 최대 101개 + 품질 진단 3개. 이번 데이터에서 101개 모두 Train 관측률·비상수 조건 통과.
- 첫 비교: 101개 공통 특징으로 5개 모델의 실제 후보 점수·파형·안정성 확인.
- 보조 비교: 기본 움직임 통계 6개와 확장 움직임 특징 65개 × 모델 5개, 총 10개 조합.
- 확장 65개는 움직임 1·2차 차이, 분포, 활동·정지 연속성, 피크, 추세 등을 포함. 잔차 17개·부동시간 19개를 제외해 주입된 움직임과 기존 상태값의 불일치가 보조 평가에 들어가지 않도록 함.
- LOF 기본 6개 특징 AUROC 0.8088 → 확장 65개 0.8654, 약 0.0567 증가.
- Validation으로 모델·특징 집합을 고정한 뒤 Test 1회 확인: 평균 보조 AUROC 0.8662.

## 1. 확장 움직임 특징으로 모델 비교 — Validation

| model | mean_perturbation_auc | mean_detection_at_original_q95 | fit_seconds |
|---|---|---|---|
| lof | 0.8654 | 58.79% | 0.147 |
| autoencoder | 0.8393 | 52.40% | 8.392 |
| one_class_svm | 0.7827 | 53.58% | 0.080 |
| pca | 0.7678 | 21.16% | 0.047 |
| isolation_forest | 0.7653 | 22.60% | 0.371 |

`mean_detection_at_original_q95`는 원래 Validation 점수의 95백분위수를 넘은 인위적 변화 후보의 평균 비율입니다. 임상 민감도나 정상 특이도로 해석하지 않습니다. 실행 시간은 이 환경의 단일 실행 측정값이며 하드웨어 통제 벤치마크가 아닙니다.

![기본·확장 특징 비교](experiment_results/stress_validation/feature_ablation.png)

![주입 유형별 보조 AUROC](experiment_results/stress_validation/perturbation_heatmap.png)

## 2. 변화 주입 방식과 해석

원래 Validation 후보 하나마다 다음 네 가지 복사본을 각각 만들고 유효 움직임값만 수정했습니다. 마스크·시간 위치는 보존하고 값은 0~1로 제한했습니다. Train은 변형하지 않았습니다.

- spike: 중앙 3시점에 +0.35
- sustained_increase: 전체 유효 움직임값에 +0.20
- late_suppression: 마지막 10시점에 ×0.15
- rising_trend: 첫 시점 0부터 마지막 +0.30까지 선형 증가

각 유형은 원래 후보 865개와 변형 후보 865개의 균형 비교입니다. AUROC의 정답은 `변형 여부`이며 위험 여부가 아닙니다. 원래 후보에도 실제 이상이 있을 수 있습니다. 네 유형은 동일 비중으로 평균했고, 같은 원래 후보를 공유하므로 독립된 임상 표본 4배로 해석하지 않습니다. 임계값은 주입되지 않은 Validation으로 계산했으므로 Test로 임계값을 맞추지 않았습니다.

## 3. Test 확인 — 선정한 LOF 65개 특징만

| scenario | perturbation_auc | detection_at_validation_q95 |
|---|---|---|
| spike | 0.6675 | 12.20% |
| sustained_increase | 1.0000 | 100.00% |
| late_suppression | 0.8309 | 35.69% |
| rising_trend | 0.9666 | 83.69% |

- 원래 Test 후보 877개 중 Validation q95 임계값 1.282722 초과: **41개(4.68%)**.
- 41개는 실제 위험으로 확정된 사례 수가 아니라 추가 검토 대상입니다.
- 짧은 피크의 검출 비율은 약 12.2%로 낮습니다. 이 유형은 Autoencoder의 Validation 보조 AUROC가 더 높았습니다(약 0.750 vs LOF 0.667).
- LOF는 지속 증가·상승 추세에 강하고, 짧은 피크에는 개선이 필요합니다. 피크 중심 특징과 별도 이벤트 탐지 보완을 후속 실험으로 제안합니다.

![선정 모델 점수 분포](experiment_results/selected_test/selected_score_distribution.png)

![선정 LOF Test 후보 파형](experiment_results/selected_test/selected_test_waveforms.png)

![선정 LOF 특징 프로필](experiment_results/selected_test/validation_feature_profile.png)

특징 프로필은 상위 후보와 나머지 후보 간 평균 차이를 Train 표준화 단위로 표시한 설명용 통계입니다. 모델의 인과적 특징 중요도가 아닙니다.

## 4. 데이터 품질 편향과 안정성

101개 공통 특징 기준의 실제 Validation 후보 비교:

| model | seed_top_jaccard | top_motion_valid_fraction | top_conflict_fraction |
|---|---|---|---|
| isolation_forest | 0.660 | 90.23% | 0.61% |
| lof | 1.000 | 88.33% | 0.98% |
| one_class_svm | 1.000 | 88.26% | 1.14% |
| pca | 1.000 | 90.08% | 0.91% |
| autoencoder | 0.517 | 90.15% | 0.98% |

전체 Validation 움직임 관측률은 91.65%, 충돌 시점 비율은 0.77%입니다. LOF·SVM은 관측률이 낮은 후보를 더 자주 선택하여 결측 영향을 추가 점검해야 합니다. LOF·SVM·PCA의 시드 안정성 1은 설정상 결정적이라는 뜻이며 좋은 위험 감지 성능의 증거가 아닙니다. Isolation Forest와 Autoencoder의 시드별 상위 후보 변화도 존재합니다.

선정된 LOF 65개 특징의 품질 진단은 아래 파일에 별도로 기록했습니다. 위 101개 비교와 구분하세요.

| split | flagged_count | flagged_motion_valid_fraction | all_motion_valid_fraction | flagged_conflict_fraction | all_conflict_fraction |
|---|---|---|---|---|---|
| validation | 44 | 86.82% | 91.65% | 1.06% | 0.77% |
| test | 41 | 89.19% | 91.51% | 0.65% | 0.83% |

![모델 간 상위 후보 겹침](experiment_results/validation_baseline/validation_overlap.png)

## 5. 재현 방법

프로젝트 폴더에서 requirements.txt 설치 후 실행합니다. 출력 폴더가 같으면 덮어쓰므로 실험별 폴더를 지정하세요. 이 저장소의 CSV 결과는 집계표만 명시적으로 포함했습니다. 원본 CSV·전체 특징 테이블·환자 ID/시각이 든 후보별 점수는 업로드하지 않았습니다.

```bash
python motion_experiment.py --data data/patient_model_dataset.csv --out results/validation_baseline
python stress_evaluation.py --data data/patient_model_dataset.csv --baseline results/validation_baseline --out results/stress_validation
python final_evaluation.py --data data/patient_model_dataset.csv --stress results/stress_validation --out results/selected_test
```

- 입력 ZIP Git blob: `e5516ba4a8395ec79a79c983cca62f8fc88b51ce (source ZIP)`
- 추출 CSV SHA256: `b9c633aba1b682911dd717048e23b20579045beae223e9cf16ca59f784ca35b4`
- seed=42. Train 유효값으로 활동 임계값·중앙값 대체·표준화 계산. 기존 분할 유지.
- LOF: novelty=True, n_neighbors=20. 상위 확인 기본 비율 5%.
- [선정 설정](experiment_results/selected_test/selected_model.json), [집계 결과](experiment_results/selected_test/final_summary.json), [전체 10조합](experiment_results/stress_validation/perturbation_summary.csv).

## 6. 발표 문장 예시

“움직임 파생변수 101개를 생성해 이상탐지 모델 5종을 구현했습니다. 이후 기본 통계 6개와 확장 움직임 특징 65개를 비교한 변화 주입 실험에서 LOF가 가장 높은 평균 AUROC를 보였습니다. Validation 0.865, 설정 고정 후 Test 0.866이었습니다. 정답 라벨이 없어 이 수치는 임상 위험 감지 성능이 아니라 인위적 움직임 변화에 대한 민감도입니다. 특히 짧은 피크 검출과 결측 편향이 남아 있어 이를 보완할 계획입니다.”

## 남은 검증

정답 위험 사건 정의·임상 라벨 확보, 전문가의 상위/일반 후보 공통 검토, 실제 위험 기준 성능 평가, 환자 단위 재표집 안정성, 추가 주입 강도·유형에 대한 민감도, 파라미터 조정이 필요합니다. 현재 결과로 “위험 감지 최우수 모델”이라고 결론 내릴 수는 없습니다.
