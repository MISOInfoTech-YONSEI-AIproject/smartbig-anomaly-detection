# 움직임 이상 구간 탐지 모델 5종 비교

검증 AP가 가장 높은 모델은 **LOF**다. 동일한 원본 Train으로 학습하고 동일한 합성 변형 Validation에서 설정을 선택했다. 이 결과는 실제 환자 위험 탐지 성능이 아니다.

## 자료와 과제

- 입력: 공통 전처리의 Train 4,106개·Validation 865개·Test 877개, 구간당 30시점×13변수 및 관측 마스크.
- 과제: 원본 구간과 사전에 정의한 변형 구간을 이상 점수로 구별하는 기술 평가.
- 학습: 원본 Train만 사용. 원본을 확정 정상이라고 단정하지 않았고, 합성 변형을 Train에 넣지 않았다.
- 변형: 스파이크 1시점, 8~12시점의 값 이동, 8~12시점의 고정값 유지. 실제 위험을 재현했다는 근거는 없다.
- 위험 라벨: 원본의 미확정 상태 유지. 위험 정밀도·재현율·F1·오탐률·미탐률은 미평가다.
- 점수는 30시점 구간을 검토하는 용도다. 시점별 즉시 위험 판정이나 미래 예측으로 학습하지 않았다.

## 모델과 입력

| 모델 | 공개 구현과 이번 활용 | 결측 처리 |
|---|---|---|
| LOF | scikit-learn, `novelty=True`; 움직임 특징 6개 | 유효값·유효 인접 쌍으로 요약, Train 기준 변환 |
| Isolation Forest | scikit-learn; 동일한 특징 6개 | LOF와 같은 특징·변환 기준 |
| PCA | scikit-learn; 동일한 특징 6개의 복원 오차 | 같은 특징·변환 기준 |
| USAD | 저자 공개 Encoder·Decoder 구조 유지, 원래 두 목적식에 관측 마스크 적용 | Train 최소·최대 변환과 중앙값 대체, 원래 결측은 손실·점수에서 제외 |
| SAITS | PyPOTS 공개 구조, 관측값 가리기 복원 학습 | 마스크 직접 입력, 파생변수의 연결 위치도 가림 |

움직임 특징 6개는 평균·표준편차·최댓값·IQR·연속 절대 변화 평균·최대다. USAD는 완전한 수치 입력을 전제로 한 공개 구현을 결측 자료에 맞춰 연결한 실험이며, 원본 예제와 동일한 조건의 성능이라고 주장하지 않는다.

USAD 점수는 원래 관측된 움직임의 AE1 및 연쇄 복원 오차를 0.5씩 합친 값이다. SAITS 점수는 5시점 블록을 하나씩 가려 6회 복원한 관측 움직임 MSE다. 두 모델의 목적식·점수·입력 표현이 다르므로 모델과 입력 처리 방법을 함께 비교한 결과다. [후보별 선정 이유와 코드 검토](docs/model_review.md)

## 비교 조건

- LOF 이웃 수 20/50, IF 표본 수 128/256과 트리 300개, PCA 설명분산 0.8/0.95.
- USAD 잠재 차원 16/32, SAITS 내부 차원 16/32. 딥러닝 최대 20 epoch·patience 5·batch 128·학습률 0.001·CPU 4스레드.
- IF·USAD·SAITS는 초기값 20261110·20261111·20261112로 각각 학습. LOF·full-SVD PCA는 결정적 계산 1회.
- 딥러닝 저장 시점은 변형 없는 Validation 움직임 복원 오차로 선택. 설정과 모델은 평균 Validation AP로 선택.
- 경보 기준은 Validation에서 대조 구간 경보 비율과 변형 미검출 비율의 최대값을 최소화하도록 선택.
- 모든 모델의 설정·첫 초기값·경보 기준과 선택 모델를 고정한 뒤 Test 변형을 만들었다. Test 결과로 다시 선택하지 않았다.
- Validation은 이전 탐색에서도 사용한 개발 자료다. Test 역시 과거 사용 이력이 있어 독립 최종 평가로 제시하지 않는다.

## 개발 검증 결과

![개발 검증 비교](figures/validation_comparison.png)

| 후보 | 선택 설정 | 실행 수 | Validation AP | Validation F1 평균 | 대조 구간 경보 비율 평균 |
|---|---:|---:|---:|---:|---:|
| LOF | 50 | 1 | 0.8959 | 0.7970 | 20.23% |
| PCA | 0.95 | 1 | 0.8850 | 0.7630 | 23.70% |
| Isolation Forest | 256 | 3 | 0.8473 ± 0.0071 | 0.7545 | 24.62% |
| SAITS | 16 | 3 | 0.8458 ± 0.0008 | 0.7509 | 25.01% |
| USAD | 32 | 3 | 0.7908 ± 0.0026 | 0.7311 | 26.94% |

±는 초기값 간 표준편차(ddof=0)이며 신뢰구간이나 교차검증 변동이 아니다. AP가 클수록 이번 변형 구분 순위가 좋다. F1은 같은 Validation에서 정한 경보 기준의 개발 성능이다.

## 고정 설정의 Test 보조 확인

![Test 비교](figures/test_comparison.png)

| 모델 | AP | F1 | 변형 검출률 | 대조 구간 경보 비율 |
|---|---:|---:|---:|---:|
| LOF | 0.8909 | 0.7750 | 77.77% | 22.92% |
| PCA | 0.8771 | 0.7613 | 76.17% | 23.95% |
| Isolation Forest | 0.8463 | 0.7483 | 74.91% | 25.31% |
| SAITS | 0.8425 | 0.7436 | 74.91% | 26.57% |
| USAD | 0.8041 | 0.7226 | 72.63% | 28.39% |

Test 표는 각 모델의 고정된 첫 초기값 저장본에 대한 결과다. 위험 정답이 없으므로 대조 구간 경보 비율을 실제 환자 오탐률로 부르지 않는다.

![유형별 검출률](figures/type_recall.png)

원본 대조 구간과 변형 구간은 같은 출처에서 만들어졌고 결측 마스크가 동일하다. 유형별 검출률은 각 변형의 검출 비율이며 실제 사건 유형별 민감도가 아니다.

LOF의 이번 Test 스파이크 검출률은 52.22%, 값 이동은 81.51%, 고정값 유지는 99.66%였다. 전체 AP가 가장 높아도 짧은 스파이크는 상당수 놓쳤다. PCA의 값 이동 검출률은 92.81%였다.

## 결과 차이와 범위

선택 모델 LOF와 차순위 모델 PCA의 고정 초기값 저장본을 환자 단위로 짝지어 1,000회 재추출했다.

| 자료 | AP 차이 | 탐색적 95% 구간 |
|---|---:|---|
| Validation | +0.0109 | +0.0006 ~ +0.0221 |
| Test 보조 | +0.0138 | +0.0031 ~ +0.0247 |

위 구간은 반복 사용한 개발 자료의 설정 선택 편향이나 모든 초기값 불확실성을 제거하지 않는다. 0을 포함하면 해당 자료에서 두 저장본의 차이가 분명하다고 주장하지 않는다.

선정에 쓰지 않은 진동 변형도 같은 경보 기준으로 확인했다.

| 모델 | 진동 AP | 진동 검출률 |
|---|---:|---:|
| LOF | 0.8040 | 70.58% |
| PCA | 0.8074 | 75.60% |
| Isolation Forest | 0.7162 | 57.81% |
| SAITS | 0.6770 | 49.60% |
| USAD | 0.6423 | 49.71% |

진동에서는 PCA가 AP·검출률 모두 LOF보다 높았다. 따라서 LOF를 선택하고 PCA를 추가 비교 모델로 남겼다. 이 추가 점검으로 설정을 다시 선택하지 않았다. 정의한 변형·입력·제한된 탐색의 결과이며 보편적 최적 모델 또는 실제 위험 탐지 모델을 확정한 결과가 아니다.

## 학습 그래프

![학습 곡선](figures/learning_curves.png)

선택 설정의 초기값별 학습 기록이다. SAITS는 관측값을 가린 복원 MSE이고, USAD의 두 번째 목적식은 음수가 될 수 있는 적대적 목적식이다. 손실 크기를 모델 간 성능 순위로 비교하지 않는다. 통계 모델에는 epoch 학습 곡선이 없어 별도 학습 곡선을 만들지 않았다.

이번 USAD 설정에서는 초기 epoch 이후 원본 Validation 복원 오차가 나빠져 조기 종료됐고, 더 이른 저장본을 사용했다. 낮은 AP를 USAD 구조 전체의 한계로 단정하지 않으며, 이번 결측 처리·척도·학습 조건의 결과로 제한한다.

## 코드와 실행 검증

- 모델 5종 소량 학습·저장·재로드 검사 통과. 전체 설정·초기값 조합 22회 학습 완료.
- 모든 전체 학습 저장본에서 재로드 결과 일치, 마스크 0 위치를 큰 숫자·NaN으로 바꿔도 점수 불변 확인.
- 설치된 공개 구현 5개 소스 파일의 해시가 설치 패키지 RECORD와 일치. USAD는 공개 파일 스냅샷과 해시 보존.
- 원본 ZIP 및 Train 배열의 보존 확인. 실제 위험 지표는 `clinical_metrics.json`의 null 상태 유지.
- 결측·연결 파생값·손실 대상·공개 USAD 출력 형태에 대한 입력 검사 7개 통과. [검사](unit_test_results.json)

핵심 근거: [실험 조건](results/protocol.json), [공개 코드 검사](results/public_source_audit.json), [전체 실행 결과](results/validation_runs.csv), [검사 완료](results/completion.json), [짝지은 비교](results/paired_bootstrap.json).

저장된 검증 점수 22개·Test 점수 5개에서 지표를 재계산하고 5개 모델의 추론 명령도 확인했다. [최종 검사](results/final_verification.json). 관측량별 경보·검출률과 점수 관계는 [관측량별 결과](results/coverage_error_groups.csv), [관측량과 점수](results/coverage_score_associations.csv)에 별도 저장했으며 설정 변경에는 사용하지 않았다.

## 실행

Python 3.12의 검증된 환경에서 실행했다. Linux·Colab 환경의 실행 결과는 이번 검사에 포함하지 않았다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_comparison.py --source-zip /path/to/smartbig-anomaly-detection-main.zip --output results_new
python prepare_report.py --results results
python inference.py --source-zip /path/to/smartbig-anomaly-detection-main.zip --model lof --window-index 0
```

추론의 `pattern_flag`는 합성 변형 Validation에서 정한 기준이며 환자의 정상·위험 판정이 아니다. 임상 위험 출력은 null이다. 경보 기준은 `selection.json`에서 읽는다. CSV에서 기준을 재사용할 경우 부동소수점 왕복 정밀도를 보존해야 경계 점수의 비교가 달라지지 않는다.

## 공개 구현

- [LOF](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.LocalOutlierFactor.html), [Isolation Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.IsolationForest.html), [PCA](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html)
- [USAD 저자 공개 코드](https://github.com/manigalati/usad), [SAITS](https://github.com/WenjieDu/SAITS), [PyPOTS](https://github.com/WenjieDu/PyPOTS)

원본 관측 자료와 개별 점수는 공개 자료에 자동 포함하지 않는다. LOF 저장본은 Train 특징 벡터를 포함하므로 모델 파일·smoke 파일·개별 점수 폴더를 `.gitignore`에 지정했다. 기존 실험 결과는 보존했다.

## 혼동행렬·PR/ROC와 관측량 상관

![모델별 혼동행렬](evaluation_review/figures/confusion_matrices.png)

Test 원본 대조 877개와 합성 변형 877개의 저장 점수에서 다시 계산한 결과다. 각 칸의 비율은 행을 분모로 한다. 새로운 입력에 대한 재추론이나 위험 분류 평가는 아니다.

[지표 정의·모델별 수치·PR/ROC·스피어만 상관·검사 기록](evaluation_review/README.md)
