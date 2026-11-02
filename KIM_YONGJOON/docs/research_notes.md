# 신호처리 근거와 적용 범위

검토일: 2026-10-30. MA는 사용자 확인에 따라 Moving Average(이동평균)를 뜻한다.

## 현재 자료에서 할 수 있는 일

현재 정상 간격은 대부분 60초다. 1분 집계 수준의 로그이며 원시 ECG/PPG/호흡 파형으로 확인되지 않았다. 따라서 고속 파형용 대역통과 규격을 적용하지 않는다. 표본주파수는 1/60 Hz이고 Nyquist 한계는 1/120 Hz다. 이미 소실된 빠른 변화를 업샘플링으로 복원했다고 주장할 수 없다.

1분 축으로 재색인하고, 관측이 없는 시각은 결측으로 남긴다. 현재 자료에는 초 단위 어긋남이 없으며 향후 발생하면 다음 격자 시각으로 이동하고 지연을 기록한다. 같은 분 안에 서로 다른 관측이 들어오면 평균으로 섞지 않고 충돌로 표시한다. 다른 주기의 신규 센서가 들어오면 집계 방식과 anti-aliasing을 추가 검토해야 한다.

## 비교한 방법

| 방법 | 설정 | 용도와 한계 |
|---|---|---|
| MA | 현재와 과거 3/5/7개, 전체 개수 충족 시만 계산 | 추세 표현. 급변 감소와 지연이 생길 수 있음 |
| EMA | span=3, alpha=0.5, adjust=False, 최소 3개 | 최근 관측에 큰 가중치. 결측/문맥 경계에서 재시작 |
| Median | 과거 포함 3개 | 단발 변동에 강하지만 실제 단발 사건도 지울 수 있음 |
| Savitzky–Golay | 5개, 2차, 양끝 2개 출력 제외 | 국소 다항식 평활. 미래 값 사용하므로 오프라인 비교 |
| Butterworth | 2차, 6표본 주기 cutoff, SOS 양방향 | 임상 규격이 아닌 느린 추세 비교. 21개 이상 연속 구간만, 양끝 9개 제외 |
| Hampel 후보 | 과거 7개 중앙값/MAD, 3×1.4826×MAD | 후보 표시만. 자동 대체하지 않음 |

MA3는 1분 간격 관측 3개이며 첫 값부터 마지막 값까지는 2분이다. 기존 v2의 결측 보간 최대 양끝 간격 120초와 다른 설정이다. 이 v3는 신호 결측을 자동 보간하지 않는다.

원본·MA·잔차를 별도 열로 유지한다. 잔차는 원본−MA이며, 원본이 실제 이상일 가능성을 보존한다. 기본 상태 경계 비교에서는 상태/단위 변화와 결측이 필터 구간을 끊는다. 모션에 추가한 observed_run 비교에서는 상태 변경을 넘을 수 있으나 같은 환자·분할의 연속 관측만 사용하고 결측·충돌·시간 공백은 넘지 않는다. 상태 변화 표시와 두 방식의 잔차를 같이 제공한다. 게이트웨이 단위 경계는 완화하지 않는다.

게이트웨이는 c07이 ml/%/rpm 중 하나이고 c09가 비어 있지 않으며 INVALID가 아닐 때만 필터 입력으로 사용한다. 단위의 적용 대상과 품질 의미가 아직 미확인인 상태의 보수적 실험 조건이며 원본은 삭제하지 않는다. 부동시간은 누적/리셋형 변수 후보이므로 평활하지 않고 차분·리셋 후보로 검토한다. 장비 상태·자세·환자번호·판정은 연속 신호가 아니므로 필터하지 않는다.

## 논문과 공식 구현 근거

1. Savitzky, A. & Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*. Analytical Chemistry, 36(8), 1627–1639. DOI: [10.1021/ac60214a047](https://pubs.acs.org/doi/full/10.1021/ac60214a047). 출판사 서지와 [SciPy 공식 구현](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)을 확인. 출판사 원문 전문은 접근 제한으로 직접 검토하지 못함. 5개/2차 설정은 이 데이터의 비교 가정이며 논문에서 이 센서에 권장한 값이 아님.
2. Che, Z. et al. (2018). *Recurrent Neural Networks for Multivariate Time Series with Missing Values*. Scientific Reports 8, 6085. DOI: [10.1038/s41598-018-24271-9](https://doi.org/10.1038/s41598-018-24271-9), [저자 사전논문](https://arxiv.org/abs/1606.01865). 결측 여부와 관측 시간 간격을 모델에 함께 제공하는 설계를 참고. GRU-D를 구현하거나 해당 논문의 성능을 재현한 것은 아님.
3. Lin, S., Wu, X., Martinez, G. & Chawla, N. V. (2020). *Filling Missing Values on Wearable-Sensory Time Series Data*. SDM, 46–54. DOI: [10.1137/1.9781611976236.6](https://epubs.siam.org/doi/10.1137/1.9781611976236.6), [저자 공개 원문](https://sites.nd.edu/gonzalo-martinez/files/2020/03/HeartImp_SDM20201.pdf). 사람과 장비에 따라 결측 원인이 다를 수 있다는 점을 반영. 이 연구의 심박수 전용 학습 기법을 미확인 게이트웨이 센서에 그대로 적용하지 않음.
4. [SciPy sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html): 양방향 필터·경계 길이 확인. [SciPy resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html): 다운샘플링 전 저역 필터의 필요성 참고. 현재 실행에서 resample_poly는 사용하지 않음.
5. [scikit-learn 데이터 누수 설명](https://scikit-learn.org/stable/common_pitfalls): 정규화 통계는 학습 구간에서만 추정. 전체 경과시간 기준 70/15/15 분리와 30분 간격을 적용한 것은 본 분석의 가정이며 검증 목적에 맞춰 변경해야 함.

## 판단 기준

실제 잡음 없는 정답 신호가 없으므로 원본 대비 MAE를 잡음 제거 정확도로 해석하지 않는다. 실제 데이터는 출력 가능 비율·변경량·0 변화·분포 변화를 비교한다. 별도 합성 실험은 알려진 정답에 잡음을 추가하여 오차와 실제 급변 보존을 검사한다. 합성 성능을 실제 환자 데이터 성능으로 일반화하지 않는다.

모델 입력은 30개 관측 위치로 길이를 맞추고, 끝부분이 짧으면 오른쪽 padding과 time_mask로 구분한다. 결측은 학습 구간 중앙값 기준 표준화 후 저장값 0과 feature_mask=False로 표현한다. 이는 실제 센서값 0을 만들어 넣는 것이 아니다. y=-1과 label_mask=False는 아직 연결되지 않은 정답을 의미하며 정상 라벨 0으로 사용하면 안 된다.

확인된 정답과 센서 규격을 확보하기 전에는 '완벽한 잡음 제거'나 지도학습용 데이터 완성이라고 표현하지 않는다. 모델링 일정은 데이터 확보·정의 확인 후로 변경했으며, 사용자 전달 회의 기준으로 11/13 논문 투고 형태의 중간보고를 준비한다.
