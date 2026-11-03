# 엄태경 — sensor 데이터 분석과 전처리 결과

## 11월 2일 추가: 시계열 신호처리

기존 정제 결과에 60초 시간축 정렬, 현재·과거 값만 쓰는 MA3·MA5·median3 비교와 15개 시점 입력 생성을 추가했습니다. 원래 신호를 덮어쓰지 않고 처리 전후를 같은 구간·같은 축으로 비교했습니다. 모델 학습은 아직 하지 않았습니다.

- [신호처리 결과와 선택 이유](docs/signal_processing_report.md)
- [신호처리 실행 notebook](02_time_series_signal_processing.ipynb)
- [AI 모델 적용 계획](docs/model_plan.md)
- [팀에서 정할 공통 기준과 기업 확인 항목](docs/team_decisions.md)

|motion 입력|배열 형태|
|---|---|
|train|8,146 × 15 × 6|
|validation|2,767 × 15 × 6|
|test|2,655 × 15 × 6|

여섯 특징은 원래 관측값·MA3의 scaling 값, 각각의 결측 표시, 관측 경과 시간, 관측 이력 표시입니다. 결측 자리에 넣은 scaling 후 숫자 0은 추정 관측값이 아니라 자리 표시이며 missing 채널로 구분합니다. 원래 관측값과 NaN 사본은 별도로 보관했습니다.

MA가 신호를 부드럽게 만들면서 실제 변화도 약하게 만들 수 있어 원래 값과 MA3를 함께 입력 후보로 남겼습니다. gateway는 단위 대응이 미확정이므로 같은 c07 표기 구간 안에서만 비교하고 주 모델 입력에서는 제외했습니다. 60초·MA3·15개 시점·80% 관측률은 개인 비교안이며 팀 공통 확정 기준이 아닙니다.

**새 최종본 `02_time_series_signal_processing.ipynb`의 Colab 전체 실행·로컬 결과 대조는 사용자가 직접 확인할 예정입니다.** 사용자 요청으로 진행 중이던 추가 실행은 중단했습니다. 아래 2026-10-30 Colab 기록은 이전 `01_sensor_eda_and_comparison.ipynb`에만 해당합니다. 새 notebook은 로컬 IPython에서 코드 셀 7개를 순서대로 실행한 기록을 별도로 보관했습니다.

### 신호처리 실행

기존 `run_analysis.py` 실행 후 다음 순서로 실행합니다.

```bash
python signal_processing.py --learning-dir results_private/learning/private --output-dir signal_results_private
python write_signal_report.py --result-dir signal_results_private --doc-dir signal_results_private/docs
python verify_signal_results.py --result-dir signal_results_private
python -m unittest discover -s . -p test_signal_processing.py -v
```

Colab에서는 새 notebook과 `signal_code_bundle.zip`, 원본 5개를 준비합니다. GitHub 파일만 받은 경우 `analyze.py`, `clean_inputs.py`, `prepare_learning.py`, `compare_methods.py`, `run_analysis.py`, `signal_processing.py`, `write_signal_report.py`, `verify_signal_results.py`, `test_signal_processing.py`, `signal_config.json`을 ZIP의 최상위에 넣어 같은 이름의 code bundle을 만들 수 있습니다. 원본과 개인 결과 ZIP은 공유 저장소에 올리지 않습니다.

![motion 처리 전후](sample_results/signal/figures/before_after_motion_motion_index_change.png)

최대 30개 시점을 확대해 MA3·MA5·이동 중앙값을 각각 한 행에서 비교합니다. 왼쪽은 원래 관측값, 오른쪽은 같은 구간의 처리값이며 모든 패널의 시간축과 세로축 범위가 같습니다. 붉은 배경은 관측이 없는 시점입니다. 제목·축·범례는 한글로 정리했고 항목명과 MA3·MA5 표기는 유지했습니다. 매끄러워졌다는 것만으로 실제 기기 노이즈가 정확히 제거됐거나 모델 정확도가 높아졌다고 판단하지 않았습니다.

Colab 첫 설치 셀은 한글 표시를 위한 NanumGothic 글꼴을 준비합니다. 이번 변경은 표시 방식만 바꿨으며 저장된 신호·모델 입력과 수치 집계는 변경하지 않았습니다. 최종 Colab 실행은 사용자가 확인할 예정입니다.

---

## 이전 작업: EDA와 관측표 정제

기업에서 받은 CSV 3개와 Excel 2개를 읽고, 데이터에 어떤 문제가 있는지 확인했습니다. 이후 삭제·보존·빈칸 채우기를 비교하고, 움직임지수부터 사용할 수 있도록 정리했습니다.

**현재 선택은 빈칸과 실제 0, 큰 값을 유지하는 것입니다.** 같은 값이 반복된 기록은 하나만 남겼고, 서로 다른 값이 충돌한 기록은 따로 보관했습니다. 원본 파일은 수정하지 않았습니다.

## 어떤 작업을 했나

|작업|확인하거나 처리한 내용|
|---|---|
|데이터 구성|5개 파일의 9개 표, 69개 원본 항목 확인|
|형식 정리|파일 구분자·header·숫자·날짜 표현을 읽고 원문과 구분|
|데이터 탐색|결측·중복·큰 값·시간 간격·sensor 연결 가능성 확인|
|방법 비교|그대로 보존, 빈칸 있는 행 삭제, 짧은 빈칸 채우기 비교|
|실제 정제|모호한 날짜 보류, 같은 값의 반복 정리, 값 충돌 분리|
|학습 준비|한국 시간 적용, 시간순 학습·검증·평가 분리와 입력 네 열 생성|

gateway는 header가 없어 c01~c11로 위치를 구분했습니다. c05/c06/c08의 뜻과 단위, c07이 어느 값의 단위인지는 아직 확인이 필요합니다. 심박수·호흡수라고 임의로 확정하지 않았습니다.

## 결측값을 삭제하거나 채우면 어떻게 달라지나

motion 데이터 182,000행 중 움직임지수가 비어 있거나 수치로 변환되지 않은 기록은 14,970행이었습니다. 모든 항목에 값이 있는 행만 남기면, 선택적으로 작성하는 메모 등의 빈칸 때문에 모든 행이 삭제됐습니다. 반면 환자번호·측정 시각·움직임지수를 확인할 수 있는 행만 남기면 167,030행이 유지됐습니다. 삭제 후 결측값이 없어져도 원래 값을 복원한 것은 아니므로, 결측값이 있다는 이유만으로 행을 삭제하지 않았습니다.

![항목별로 값이 없거나 수치로 변환되지 않은 비율](sample_results/figures/02_sensor_missingness.png)

위 그래프는 빈칸과 NULL·미상 등 숫자로 바꿀 수 없는 표기를 함께 센 결과입니다. 이 비율 전체가 sensor 오류를 뜻하지는 않습니다. gateway c05·c06·c08은 공식 항목명이 확인되지 않아 원본 열 위치로 표시했습니다.

![방법별로 남은 행](sample_results/figures/11_method_retention.png)

결측값을 추정해 채우는 방법도 비교했습니다. 짧은 구간에서 앞뒤 관측값을 연결하는 선형 보간은 71행, 직전 관측값을 유지하는 방법은 560행을 채웠습니다. 원래 값을 잠시 숨겨 추정하는 시험에서 선형 보간의 평균 오차는 더 작았지만 실제 0을 양수로 바꾸는 문제가 있었습니다. 그래서 빈칸을 남기고, 값이 없다는 표시를 입력에 추가했습니다. 선형 보간은 뒤에 측정된 값도 사용하므로 실시간 처리에는 그대로 쓰지 않습니다.

![숨긴 값을 다시 추정했을 때의 오차](sample_results/figures/14_mask_reconstruction_error.png)

세로축의 평균 절대 오차(MAE)는 추정값과 원래 값이 얼마나 다른지를 나타냅니다. 낮을수록 원래 값에 가깝습니다. 마지막 항목은 앞뒤 관측값보다 모두 크거나 모두 작은 값입니다. 막대는 관측값 1개 또는 연속 2개를 숨겨 각각 세 번 반복한 실험의 MAE를 평균한 결과이며, 실제 위험 감지 성능은 아닙니다.

## 최종 정제와 시간순 분리

motion은 날짜가 불분명한 30,111행을 먼저 보류했습니다. 나머지에서 같은 환자·시각의 움직임지수가 같은 반복 기록은 1,004행을 줄였고, 서로 다른 값이 있는 790행은 따로 보관했습니다. 이후 분할 경계 앞뒤 3분에 해당하는 162행을 추가로 제외했습니다. 원본에는 모두 남아 있습니다.

|자료|학습|검증|평가|
|---|---:|---:|---:|
|motion 입력|89,177|31,571|29,185|
|gateway 참고 표|88,589|31,298|28,992|

![시간순으로 나눈 관측 수](sample_results/figures/16_temporal_split.png)

사용 가능한 시각을 정렬해 앞 60%·다음 20%·마지막 20%로 나눴습니다. 행 수의 비율은 이 비율과 다릅니다. 시간대 없는 기록은 요청에 따라 한국 시간으로 해석하고, 원문 표기와 이번에 둔 가정을 구분했습니다. 원래 시계 값에 9시간을 더하지 않았습니다.

입력은 **움직임지수·결측 여부·마지막 관측 이후 경과 시간·관측 이력 유무**의 네 열입니다. 큰 값은 학습 데이터에서 계산한 통계 기준으로 표시만 했습니다. 표시된 값이 sensor 오류나 실제 위험이라는 뜻은 아닙니다.

## 자료와 실행 방법

|자료|위치|
|---|---|
|항목별 의미·단위·확인 상태|[데이터 명세서](docs/data_dictionary.md)|
|처리 이유·입력 정의·미확인 사항|[전처리 보고서](docs/preprocessing_report.md)|
|Colab 실행|[노트북](01_sensor_eda_and_comparison.ipynb)|
|집계 수치|[방법 비교](sample_results/summary/method_comparison.csv), [시간순 분리](sample_results/summary/split_counts.csv)|

Colab에서는 노트북을 열고 안내에 따라 Python 파일 5개와 원본 5개를 올립니다. 로컬에서는 이 폴더 안에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python run_analysis.py --data-dir data/raw --output-dir results_private
```

이전 EDA·정제 단계는 로컬 Python 3.12에서 확인했습니다. 원본은 `data/raw/`에 넣습니다. **2026-10-30 Colab 실행 기록은 이전 `01_sensor_eda_and_comparison.ipynb`의 코드 셀 7개에 한정됩니다.** 당시 원본 분석·정제·한국 시간 적용·시간순 분리·보간 비교·결과 보고서 표시를 확인했습니다. 새 신호처리 notebook의 최종 Colab 검증을 완료했다는 의미가 아닙니다.

이전 EDA·정제 단계의 로컬 검사에서는 테스트 36개와 저장 결과 검사 10개를 통과했습니다. 2026-10-30의 이전 notebook Colab 실행에서는 원본 5개·코드 5개와 집계표 8개를 대조하고 독립 검사 10개를 확인했습니다. 이 기록을 새 신호처리 notebook의 검증 수치로 사용하지 않습니다. 자세한 이전 기록과 상세 결과는 개인 환경에 보관합니다.

이전 단계에서는 scaling을 하지 않았고, 이번 추가 단계에서는 train 중앙값/IQR scaling을 적용했습니다. 모델 학습·실제 위험 정답 연결·성능 평가는 아직 하지 않았습니다. 원본과 환자·장비별 상세 표, 개인 결과 ZIP과 접속 정보는 GitHub에 올리지 않습니다. 이전 실행 결과는 `results_private/`, 추가 신호처리 결과는 `signal_results_private/`에 생성됩니다.



