# MariaDB 입력·조회

기본 노트북과 분석 스크립트는 외부 DB에 자동으로 접속하지 않습니다. 원문·숫자 후보·문제 표시·가정·확인 상태를 구분해서 저장하도록 구현했습니다. `time_local_candidate`는 시간대가 없는 해석 후보이며, 원문에 시간대가 명시된 경우의 시간대 표기에 따른 UTC 변환과 별도입니다. 입력 성공이 센서 의미의 검증은 아닙니다.

먼저 원본으로 분석을 실행하면 `results_private/database/import_manifest.json`과 `results_private/cleaned`가 생성됩니다. 저장소에는 원본 해시·개별 기록을 포함하는 실행용 manifest를 올리지 않았습니다.

```bash
python run_analysis.py --data-dir data/raw --output-dir results_private
python database/import_data.py --data-dir results_private/cleaned --manifest results_private/database/import_manifest.json --dry-run --report results_private/database/dry_run_validation.json
```

실제 DB 실행은 개인 MariaDB 서버와 DB 생성·입력 권한을 준비한 뒤 `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD` 환경변수를 설정합니다. 비밀번호를 코드에 기록하지 않습니다.

```bash
python database/import_data.py --data-dir results_private/cleaned --manifest results_private/database/import_manifest.json --database sensor_eda_review --report results_private/database/db_validation.json
```

[스키마](schema.sql) · [조회 예시](query_examples.sql). `schema.sql`의 DB 이름은 예시이며 입력 스크립트가 지정 DB 이름으로 생성합니다. 파일·시트·원본 행으로 만든 키를 사용하여 같은 원본 재입력의 행 증가를 막습니다. 다른 원본 버전의 중복 제거를 보장하는 의미는 아닙니다.

Colab의 localhost는 개인 컴퓨터가 아닙니다. Colab에서는 입력 자료 사전 검증만 수행했습니다. 기존 로컬 DB 실습과 이번 Colab 실행을 구분하며, 실제 DB 증거·접속 정보는 공유하지 않습니다.
