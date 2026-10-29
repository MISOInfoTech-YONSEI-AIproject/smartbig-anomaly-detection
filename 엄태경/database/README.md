# 분석한 데이터를 MariaDB에 저장하고 조회하는 방법

분석한 데이터를 표에 저장하고 SQL로 필요한 기록을 조회하는 코드입니다. 파일 분석 자체에 MariaDB가 필수인 것은 아니지만 2주차 커리큘럼에 입력·조회 실습이 포함되어 있어 준비했습니다.

## DB 코드가 하는 일

|작업|구현한 방식|선택한 이유|
|---|---|---|
|테이블 생성|9개 표를 저장할 스키마 생성|표별 역할을 나눠 보관하기 위해|
|원문·수치 저장|원문과 숫자로 읽은 값, 상태를 따로 저장|해석한 값과 원문을 비교할 수 있도록 하기 위해|
|시간 저장|시간대 없는 시각과 명시된 시간대의 UTC 변환을 분리|시간대를 임의로 정하지 않기 위해|
|같은 파일 재입력|원본 파일·시트·행으로 만든 키 사용|같은 원본을 반복 입력할 때 행이 늘지 않도록 하기 위해|
|입력 확인|행 수·0·NULL·일부 원문·재입력 결과 검사|입력 과정에서 값이 바뀌지 않았는지 확인하기 위해|

다른 원본 버전의 중복까지 자동 해결한다는 뜻은 아닙니다. 입력 성공이 항목의 의미를 확인했다는 뜻도 아닙니다. 기본 실행은 외부 DB에 자동 연결하지 않습니다.

## 먼저 입력할 파일을 검사한다

원본 분석을 실행하면 `results_private/cleaned/`와 입력할 파일·열을 적은 `results_private/database/import_manifest.json`이 만들어집니다. 이 실행용 목록은 저장소에 넣지 않았습니다.

```bash
python run_analysis.py --data-dir data/raw --output-dir results_private
python database/import_data.py --data-dir results_private/cleaned --manifest results_private/database/import_manifest.json --dry-run --report results_private/database/dry_run_validation.json
```

## 실제 서버가 준비되면 입력·조회한다

개인 MariaDB 서버와 필요한 권한을 준비하고 `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD` 환경변수를 설정합니다. 비밀번호는 코드에 적지 않습니다.

```bash
python database/import_data.py --data-dir results_private/cleaned --manifest results_private/database/import_manifest.json --database sensor_eda_review --report results_private/database/db_validation.json
```

[테이블 구조](schema.sql) · [조회 예시](query_examples.sql). 스키마 파일의 DB 이름은 예시이며 입력 스크립트가 지정한 이름으로 생성합니다.

## 이번에 실제로 실행한 범위

Colab에서는 입력 자료 검사만 수행했습니다. Colab의 localhost는 개인 컴퓨터가 아니므로 로컬 DB에 연결한 것으로 해석하면 안 됩니다. 앞선 로컬 DB 실습과 이번 Colab 실행은 구분하며 접속 정보와 실제 개별 기록은 공유하지 않습니다.

[전체 실행 방법](../README.md) · [검사 내용](../docs/validation.md) · [입력 코드](import_data.py)

현재의 한국 시간·분할 표는 [별도 단계](../docs/time_split_report.md)에서 생성합니다. 기존 DB 예제는 초기 원문 보존 표를 입력으로 하며 새 `timestamp_kst` 열을 DB에 입력·조회한 실습까지 수행한 것은 아닙니다.
