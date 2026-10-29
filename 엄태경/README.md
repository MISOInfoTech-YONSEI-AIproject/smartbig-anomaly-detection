# 엄태경 — 센서 데이터 분석 및 전처리 결과 정리

제공받은 원본 5개 파일을 읽어 구조와 항목을 정리하고, 게이트웨이 로그와 모션 데이터를 중심으로 빈칸·중복·분포·기록 간격을 분석했습니다. 2주차 과제인 데이터 명세서·분석 결과·DB 입력 코드·전처리 계획을 작성한 뒤 보존·삭제·보간 방법을 비교했습니다.

**기본 처리 방식은 원문과 측정값을 보존하고, 문제가 있거나 뜻을 확인해야 하는 부분을 표시하는 것입니다.** 삭제와 보간은 비교용 사본에 적용했습니다. 일부 빈칸이 줄더라도 실제 0이나 큰 변화를 정확히 복원하지 못할 수 있어 보간을 기본 처리로 넣지 않았습니다.

## 지금까지 진행한 내용

|작업|수행 내용|결과|
|---|---|---|
|데이터 명세|파일 구조와 69개 원본 항목 정리|자료형·단위·뜻과 확인할 내용 구분|
|파일 형식 정리|CSV 구분자·헤더, Excel 시트·안내문 확인|9개 표를 읽고 원본 행 위치 기록|
|데이터 분석|빈칸·중복·분포·시간 간격·연결·라벨 확인|379,549행 보존, 기본 그래프 10개|
|처리 방법 비교|보존·두 가지 삭제 기준·선형 보간·직전 값 유지|방법별 행 수와 값 변화, 그래프 5개 추가|
|보간 확인|실제 값 1개·연속 2개를 숨기고 각각 3회 복원|전체·0·국소 극값 오차 확인|
|DB 코드와 실행 확인|MariaDB 입력·조회 코드, 저장 형식과 경계 조건 검사|Colab 기본 분석 확인, 코드 검사 14개 통과|

## 주요 결과와 판단

- 게이트웨이는 **181,631행**, 모션은 **182,000행**입니다. 전체 9개 표의 **379,549행**을 보존했습니다.
- 게이트웨이는 원본 헤더가 없어 `c01~c11`로 위치를 구분했습니다. c05/c06/c08의 공식 측정량·단위와 c07의 대응 관계는 기업 확인이 필요합니다.
- 모션에서 모든 원본 항목의 빈칸을 기준으로 행을 지우면 **0행**이 남습니다. 메모 같은 항목 때문에 센서 기록도 사라질 수 있어 기본으로 사용하지 않았습니다.
- 필요한 값이 없는 행만 삭제하면 모션은 **167,030행**이 남습니다. 이때 결측이 없어지는 것은 복원이 아니라 기록을 제외한 결과입니다.
- 제한된 선형 보간은 **71행**, 직전 값 유지는 **560행**을 채웠습니다. 원래 실측값과 0은 바꾸지 않았습니다.
- 실제 값을 일부 숨긴 시험에서 전체 MAE는 선형 보간 **0.1288~0.1462**, 직전 값 유지 **0.1458~0.1662**였습니다. 선형 보간은 전체 오차가 작았지만 실제 0을 양수로 추정하는 문제가 있어 자동 채택하지 않았습니다.

선형 보간은 앞뒤 관측 간 최대 180초, 직전 값 유지는 최대 120초를 비교 조건으로 정했습니다. 기업의 공식 기준은 아닙니다. 선형 보간은 미래 값을 사용하므로 실시간 처리에 그대로 적용하지 않습니다.

## 자료 구성

|자료|위치|
|---|---|
|데이터 명세서|[설명](docs/data_dictionary.md), [CSV](docs/data_dictionary.csv)|
|기본 분석과 그래프 해설|[분석 결과](docs/analysis_report.md)|
|전처리 기준과 선택 이유|[처리 기준](docs/preprocessing_plan.md), [방법 비교](docs/comparison_report.md)|
|항목·시간·위험 자료의 확인 사항|[항목과 시간](docs/interpretation_status.md), [라벨 확인](docs/target_and_label_review.md), [가정 목록](docs/assumption_register.csv)|
|실행 노트북|[01_sensor_eda_and_comparison.ipynb](01_sensor_eda_and_comparison.ipynb)|
|분석·비교·실행 코드|[analyze.py](analyze.py), [compare_methods.py](compare_methods.py), [run_analysis.py](run_analysis.py)|
|MariaDB 입력·조회|[사용 방법](database/README.md), [입력](database/import_data.py), [스키마](database/schema.sql), [조회](database/query_examples.sql)|
|집계표·그래프·검사 결과|[집계표](sample_results/summary), [그래프](sample_results/figures), [실행 확인](docs/validation.md)|

## 주요 그래프

![방법별 행 보존율](sample_results/figures/11_method_retention.png)

삭제 기준에 따라 얼마나 남는지 비교했습니다. 보간은 행을 지우는 대신 일부 빈칸에 추정값을 넣는 방법입니다.

![보간 복원 오차](sample_results/figures/14_mask_reconstruction_error.png)

전체 평균과 실제 0·국소 극값의 오차를 따로 확인했습니다. [비교 보고서](docs/comparison_report.md)와 [반복별 수치](sample_results/summary/mask_validation_metrics.csv)를 함께 읽습니다.

## Colab에서 실행

1. 노트북을 내려받아 Colab에서 엽니다. CPU 런타임을 연결합니다.
2. 첫 업로드 셀에서 같은 버전의 `analyze.py`, `compare_methods.py`, `run_analysis.py`를 선택합니다.
3. 다음 셀에서 원본 CSV 3개와 Excel 2개를 올립니다. 파일명은 아래와 같이 유지합니다.
4. 업로드가 끝나면 나머지 셀을 순서대로 실행합니다. 결과는 `/content/results_private/`에 생성됩니다.
5. 마지막 셀의 `DOWNLOAD_PRIVATE_RESULTS=True`로 개인용 결과 ZIP을 내려받습니다.

```text
raw_gateway_log_20260601_20260613.csv
raw_motion_20260613.csv
raw_equipment_log_2026q2.csv
raw_patient_device_list_20260613.xlsx
raw_legacy_risk_assessment.xlsx
```

기본 EDA는 정리 전 노트북으로 실제 Colab 실행을 확인했습니다. 추가 비교는 로컬에서 실행했습니다. **정리한 새 노트북의 Colab 전체 실행은 아직 확인하지 않았습니다.** Colab에서는 실제 MariaDB 서버에 연결하지 않고 입력 자료 검사만 수행했습니다.

## 로컬에서 실행

Python 3.12 환경에서 실행했습니다. 원본을 개인 환경의 `data/raw/`에 넣고 이 폴더에서 실행합니다. 다른 버전의 데이터는 원본 구조·행 수 검사 기준부터 확인해야 합니다.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_analysis.py --data-dir data/raw --output-dir results_private
```

기본 분석만 실행하려면 마지막 명령에 `--eda-only`를 추가합니다. 상세 결과의 위치는 [실행 확인](docs/validation.md)에 정리했습니다.

## 공유 범위와 다음 계획

코드·출력 제거 노트북·문서·집계표·식별자를 표시하지 않은 그래프를 공유했습니다. 원본, 환자·장비별 상세 표, 행별 변경 기록, 개인 실행 ZIP과 비밀번호는 제외했습니다.

다음에는 공식 항목·단위·오류 코드, 시간과 상태 코드의 뜻, 장비 배정 이력, 실제 위험 사건과 판정 시점을 기업에 확인할 예정입니다. 이후 과거 정보만으로 처리하는 방법과 위험 신호가 유지되는지 확인한 뒤 모델 학습으로 진행합니다.
