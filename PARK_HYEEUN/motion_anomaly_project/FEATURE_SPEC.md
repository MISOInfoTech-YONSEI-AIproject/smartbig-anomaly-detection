# 파생변수 명세

모든 특징은 선택된 30시점 내부에서 계산합니다. 마스크=1이며 유한한 수치만 유효합니다. 결측 보간은 하지 않습니다. 물리 단위가 확인되지 않은 움직임지수·부동시간을 SI 단위나 임상 기준으로 해석하지 않습니다.

## 통계 연산 17개

아래 연산을 `motion_`(움직임지수), `delta_`(1차 차이), `accel_`(2차 차이), `motion_residual_ma3_`(기존 잔차), `immobility_raw_`(부동시간)에 각각 적용합니다. 선택 열이 모두 있으면 85개입니다.

| 접미어 | 정의 | 최소 유효값 수 |
|---|---|---|
| mean | 산술 평균 | 1 |
| std | 표준편차, ddof=0 | 2 |
| min, max | 최솟값·최댓값 | 1 |
| median | 중앙값 | 1 |
| q10, q25, q75, q90 | 선형 보간 분위수 | 1 |
| iqr | q75−q25 | 1 |
| range | max−min | 1 |
| rms | sqrt(mean(x²)) | 1 |
| mean_abs | mean(abs(x)) | 1 |
| sum | 유효값 합 | 1 |
| energy | 유효값 제곱합 | 1 |
| skew | mean(((x−mean)/std)³) | 3, std>0 |
| kurtosis | mean(((x−mean)/std)⁴)−3 | 4, std>0 |

차이는 1분 간격으로 이어진 유효값 사이에서만 계산합니다. 2차 차이는 연속 3개 유효값이 필요합니다. 결측을 제거한 배열에 차분하지 않습니다. `accel`은 분 단위 샘플의 2차 차이이며 물리적 가속도가 아닙니다. 합·에너지는 유효 관측 수에 영향을 받으므로 평균·품질 정보와 함께 해석합니다.

## 추가 움직임 특징 16개

| 이름 | 정의 |
|---|---|
| zero_fraction / low_fraction / high_fraction | 유효 관측 중 값=0 / 값≤low / 값≥high의 비율 |
| zero_max_run / low_max_run / high_max_run | 해당 상태가 연속된 최대 시점 수. 결측에서 끊음 |
| increase_fraction / decrease_fraction | 유효한 1차 차이 중 양수/음수 비율. 차이가 없으면 결측 |
| low_transition_count / high_transition_count | 연속 유효 두 시점의 low/high 상태 전환 횟수 |
| high_peak_count | 연속 유효 3개 중 중앙이 양쪽보다 크고 high 이상인 횟수. 평탄한 봉우리는 제외 |
| high_peak_mean | 위 피크 높이 평균. 피크 없으면 결측 |
| trend_slope | 유효 시점 인덱스에 대한 OLS 직선 기울기. 유효값 최소 3개 |
| last_first_mean_difference | 마지막 10시점 평균−처음 10시점 평균. 각 영역 유효값 최소 3개 |
| immobility_decrease_count | 연속 유효 부동시간이 감소한 횟수. 초기화로 확정하지 않음 |
| immobility_last | 마지막 시점의 부동시간. 그 시점 무효이면 결측 |

통계 85개와 합쳐 모델 후보 101개이며, 선택 열이 없으면 감소합니다. low=선택된 Train 움직임값의 25백분위수, high=90백분위수입니다. 동일한 Train 기준을 Validation/Test에 적용합니다. low와 high가 같은 데이터에서는 두 범주가 겹칠 수 있으며 생리적 활동 기준을 뜻하지 않습니다.

## 품질 정보 3개 — 기본 모델 입력 제외

- quality_motion_valid_fraction: 유효 움직임 수/30
- quality_motion_missing_max_run: 무효 움직임의 최대 연속 시점 수
- quality_motion_conflict_fraction: motion_conflict=1 시점 비율. 열 없으면 결측

## 특징 정리 및 결측 대체

Train에서 관측률 50% 미만이거나 유효 고유값 수가 1 이하인 특징을 제외합니다. 나머지는 Train 중앙값으로 대체하고 Train 평균·표준편차로 표준화합니다. 같은 변환을 Validation/Test에 적용합니다. 품질 정보는 전처리에도 포함하지 않습니다. 높은 상관관계의 특징은 이 기본 실험에서 자동 삭제하지 않으므로 상관 특징이 거리에 중복 영향을 줄 수 있습니다. 실제 결과를 확인한 뒤 별도 실험 폴더에서 줄인 특징 집합과 비교하세요.
