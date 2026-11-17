# 모델

## 선정

- 현재 실험 후보: **kNN + 개인 기준선**
- 비교 기준: **Isolation Forest**, 규칙 기반 점수, PCA
- 공동 검토 후보: **LOF**, One-Class SVM, 자기지도 복원 모델
- 선정 범위: 같은 자료의 통제된 움직임 변형 탐지
- 욕창·낙상 등 위험별 최우수 모델: **미선정**

## 구조

| 모델 | 쉬운 설명 | 이번 입력·점수 | 판단 |
|---|---|---|---|
| kNN | 비슷한 학습 구간이 가까이에 있는지 확인하는 방법 | 움직임 특징 20개, 10번째 이웃까지의 거리 | 검증 재현율 1위, 실험 후보 선정 |
| LOF | 주변 이웃에 비해 유독 드문 구간을 찾는 방법 | 움직임 특징 16개, 이웃 50개 대비 국소 밀도 | 재현율 차이의 불확실성 고려, 공동 후보 유지 |
| One-Class SVM | 자주 나타나는 구간의 경계를 학습하는 방법 | 움직임 특징 16개, 경계에서 벗어난 정도 | 검증 재현율 양호, 평가 자료에서 kNN 대비 낮은 결과 |
| Isolation Forest | 데이터를 나누는 과정에서 쉽게 분리되는 구간을 찾는 방법 | 개인 기준선 포함 20개, 300개 트리의 분리 점수 | 가벼운 비교 기준 유지, 이번 조건의 1위로 선정할 근거 부족 |
| Deep Isolation Forest | 신경망으로 변환한 여러 표현에서 Isolation Forest를 적용하는 방법 | 16개 특징, 표현 50개, 표현별 트리 6개 | 추가 복잡도에 비해 개선 미확인 |
| 자기지도 MLP | 일부 값을 가린 뒤 주변 관측으로 복원하는 완전연결 신경망 | 원본 움직임 30개와 마스크, 가린 값의 평균 제곱 오차 | 시간 순서 모델과 비교하는 복원 기준, 개선 미확인 |
| 자기지도 Conv1D | 인접한 시간 구간의 패턴으로 가린 값을 복원하는 신경망 | 원본 움직임 30개와 마스크, 합성곱 복원 오차 | 낮은 시간 상관과 이번 성능을 고려한 보류 |
| PCA | 여러 특징을 적은 수의 축으로 압축·복원하는 방법 | 16개 특징, 학습 분산 70% 보존, 복원 오차 | 통계적 비교 기준 |
| 기존 규칙 | 표준화한 값 중 가장 크게 벗어난 값으로 경보를 정하는 방법 | 원본·MA3·잔차·차분의 유효 절댓값 최댓값 | 기존 통합 평가 실험과 연결되는 기준 |

## 변경

- 기존 PatchTST 선정의 목적: 다음 1분 움직임 예측
- 현재 선정의 목적: 관측 구간의 특이성 탐지
- 기존 RMSE 순위를 이상탐지 성능 순위로 재사용하지 않은 비교
- kNN·LOF·Isolation Forest: 정답 위험 라벨 없이 분포·거리·밀도를 사용하는 비지도 방법
- MLP·Conv1D: 관측된 센서값 자체를 복원 목표로 사용하는 자기지도 방법
- 학습 자료의 의미: 원본 학습 분할, 정상임이 확정된 자료와 구분

## 누출

- 자기지도 입력에서 MA3·잔차·차분 제외
- 이유: `원본 = MA3 + 잔차` 등 파생변수를 통한 가린 정답 복원 가능성
- 자기지도 손실: 원래 유효했던 값 중 인위적으로 가린 위치만 계산
- 추론: 5회 마스킹으로 각 시점의 값을 가린 상태에서 복원 오차 계산
- 복원 평균 오차·상위 20% 오차의 검증 비교
- 테스트 자료의 라벨·점수에 따른 모델 재선정 없음

## 보완

- PyOD Deep Isolation Forest의 표현 표준화: 조회 배치마다 새로 계산하는 구현 확인
- 이 실험의 보완: 각 신경망의 표준화 기준을 학습 자료에서 저장한 뒤 조회 시 고정
- 모델 표기: `TrainScaledDIF`, 공식 DIF 구현을 상속한 프로젝트 보완본
- 동일 구간을 단독·배치 입력했을 때 점수 일치 검사 포함
- 네트워크 가중치: 무작위 표현 구성, 위험 판정으로 학습한 의료 신경망과 구분

## 이전후보

| 후보 | 현재 처리 | 이유 |
|---|---|---|
| PatchTST | 예측 실험 보존 | 현재 자료에서 평균 예측 기준 대비 개선 미확인, 예측 오차와 위험 탐지 목적의 차이 |
| PatchTSMixer | 예측 실험 보존 | 이전 예측 비교 결과를 현재 이상탐지 순위로 전환할 근거 부족 |
| Chronos-2 Small | 추가 평가 보류 | 사전학습 예측 모델의 도메인 적합성과 이상 점수 설계에 대한 별도 검증 필요 |
| MOMENT-1 Small | 후속 복원 후보 | 현재 30시점·항목별 결측과 입력 규격 차이, 추가 구현·비교 필요 |
| Time Series Transformer | 후속 후보 | 시간·지연 입력 설계와 짧은 관측 구간의 적합성 확인 필요 |

- Hugging Face 제공 여부만으로 후보를 제한하지 않은 선정
- 이전 후보에 대한 이번 이상탐지 전체 재학습 없음
- 실행하지 않은 모델의 낮은 성능이나 열등성 주장 없음

## 근거

- [scikit-learn 이상탐지 문서](https://scikit-learn.org/stable/modules/outlier_detection.html): Isolation Forest·LOF·One-Class SVM의 목적과 신규 자료 평가 방식
- [Isolation Forest 공식 구현](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html): 무작위 분할과 이상 점수
- [Deep Isolation Forest 공식 저장소](https://github.com/xuhongzuo/deep-iforest): 비선형 표현을 활용한 Isolation Forest 확장
- [PyOD DIF 구현](https://pyod.readthedocs.io/en/latest/_modules/pyod/models/dif.html): 기반 구현과 표준화 보완의 확인 위치
- [Keras 시계열 Autoencoder 예제](https://keras.io/examples/timeseries/timeseries_anomaly_detection/): 복원 오차 기반 탐지의 참고 구조, 이번 코드는 별도 PyTorch 구현
- [ADBench](https://arxiv.org/abs/2206.09426): 감독 수준·이상 유형·데이터 손상 조건을 함께 고려한 비교
- [TSB-AD](https://papers.nips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html): 통일된 평가 조건과 평가 자료 품질의 중요성
- [PatchTST 공식 문서](https://huggingface.co/docs/transformers/model_doc/patchtst), [MOMENT 모델 카드](https://huggingface.co/AutonLab/MOMENT-1-small): 기존 후보의 목적·입력 검토
