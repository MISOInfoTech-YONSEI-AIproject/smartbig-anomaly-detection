# LOF 결과의 탐색적 95% 신뢰구간

기존에 선정한 LOF 이웃 수 50, 움직임 특징 6개의 Test 결과를 사용했다. 경보 기준은 Validation에서 고정한 1.1005293656이다. Test는 환자 150명의 원본 대조 877구간과 합성 변형 877구간으로 구성했다.

## 결과

| 지표 | 결과값 | 탐색적 95% 신뢰구간 |
|---|---:|---:|
| AP | 0.8909 | 0.8752 ~ 0.9045 |
| ROC AUC | 0.8663 | 0.8468 ~ 0.8840 |
| F1 | 0.7750 | 0.7501 ~ 0.7975 |
| 합성 평가 정밀도 | 77.24% | 74.70% ~ 79.72% |
| 합성 변형 검출률 | 77.77% | 74.44% ~ 80.94% |
| 원본 대조 경보 비율 | 22.92% | 19.86% ~ 26.10% |
| 합성 변형 미검출률 | 22.23% | 19.06% ~ 25.56% |
| 스파이크 검출률 | 52.22% | 46.02% ~ 58.47% |
| 값 이동 검출률 | 81.51% | 76.33% ~ 86.32% |
| 고정값 유지 검출률 | 99.66% | 98.91% ~ 100.00% |
| AP 차이 (LOF − PCA) | 0.0138 | 0.0035 ~ 0.0254 |

![LOF 지표의 탐색적 95% 구간](confidence_intervals.png)

## 계산 방법

- 전처리 CSV의 `split_group_id`를 재추출 단위로 사용했다. Test 환자 150명은 환자·장비 연결 관계를 반영하면 148그룹에 해당한다.
- 148그룹을 복원 추출하고, 선택한 그룹에 속한 모든 구간과 원본·변형 쌍을 함께 유지했다.
- 난수 시드 20261114로 1,000회 반복했다. 각 지표 분포의 2.5·97.5 백분위수를 구간 경계로 사용했다.
- 모델과 경보 기준을 고정한 상태에서 점수 표본을 재추출했다. LOF−PCA AP 차이는 매 반복에 같은 그룹 표본으로 두 모델을 비교했다.
- 점 추정치와 유형별 검출률을 기존 저장 CSV와 대조해 일치를 확인했다. [검사 기록](verification.json)에 입력 해시와 계산 조건을 기록했다.

용준님의 [이상 탐지 신뢰구간 코드](../../../../KIM_YONGJOON/model/anomaly_detection/src/robustness.py)와 그룹 재추출·반복 횟수·분위수 계산 방식을 맞췄다. 각 실험의 모델, 합성 변형, 경보 정책은 해당 실험 조건을 따른다.

처음 확인한 환자 150명 단위 5,000회 구간과 이번 148그룹 단위 구간에는 재추출 단위와 반복 횟수 차이가 있다. 이 폴더는 팀 코드와 맞춘 148그룹·1,000회 결과를 담는다. 기존 [LOF−PCA AP 차이 구간](../results/paired_bootstrap.json)은 환자 단위 비교 기록으로 유지한다.

## 해석 범위

기존 Test를 재사용한 합성 센서 패턴 평가의 탐색적 구간이다. 실제 환자 위험 성능은 미평가 상태다. 학습·모델 설정 선택·임계값 선택·합성 변형 생성의 불확실성은 이 구간에 포함되지 않는다. AP·F1·정밀도는 원본 대조와 변형을 1대1로 구성한 조건에 해당한다.

고정값 유지의 미검출은 1개다. 경계에 가까운 비율에서는 백분위 부트스트랩의 한계를 고려해야 한다. 신뢰구간 상한 100%를 새 자료의 완전 검출 보장으로 해석하면 안 된다.

## 재현

Python 3.12와 기존 모델 비교 환경에서 실행했다. `numpy`, `scikit-learn`, `matplotlib`가 필요하다. 원본 입력 ZIP, `split_group_id`가 있는 전처리 CSV, 저장한 LOF·PCA Test 점수를 준비한다. 점수 NPZ는 `score` 배열을 포함하며, 공유 폴더에는 집계 결과와 코드만 담았다.

`model_comparison` 폴더에서 실행한다.

```sh
python confidence_intervals/compute_intervals.py --source-zip /path/to/smartbig-anomaly-detection-main.zip --preprocessed-csv /path/to/patient_model_dataset.csv --scores /path/to/private_scores
```

`--results` 기본값은 `model_comparison/results`, `--output` 기본값은 이 폴더다. 결과표는 [selected_model_confidence.csv](selected_model_confidence.csv), 그림은 [confidence_intervals.png](confidence_intervals.png)다.

환자 군집 자료의 부트스트랩 방법과 분위수 구간 설명을 참고했다. [환자 군집 부트스트랩 연구](https://pubmed.ncbi.nlm.nih.gov/10845400/), [SciPy 공식 문서](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
