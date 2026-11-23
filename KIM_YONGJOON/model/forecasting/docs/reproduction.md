# 재현

## 환경

- Python 3.12·macOS ARM64에서 실행 확인
- 모델 패키지: `requirements.txt`
- 그림 생성 패키지: `requirements-figures.txt`
- Linux 서버·클라우드에서의 실행 미확인

## 자료

- 기본 입력 위치: 저장소의 `KIM_JUYEON/sensor_preprocessing`
- 다른 위치의 `MODEL_SOURCE_DIR` 지정 가능
- 출력 기본 위치: 현재 모델 폴더의 `results`
- 다른 출력 위치의 `MODEL_OUTPUT_DIR` 지정 가능
- 출처 고정 기록: `results/source_manifest.json`
- 현재 공개된 저장본과 재학습 결과의 구분을 위한 기존 결과 보관 필요

## 순서

모델 폴더 기준 실행

```sh
.venv/bin/python src/prepare_data.py
.venv/bin/python src/benchmark.py
.venv/bin/python src/evaluate_chronos.py
.venv/bin/python src/summarize_results.py
.venv/bin/python src/evaluate_available.py
```

- `prepare_data`: 배열 대조·학습 기준 재검산·다음 시점 연결
- `benchmark`: 기준 7종·PatchTST 3회·PatchTSMixer 3회 학습 및 비교
- `evaluate_chronos`: 고정 리비전의 Chronos 추가 학습 없는 비교
- `summarize_results`: 검증 기준 선택·환자 단위 차이 재추출
- `evaluate_available`: 조건별 예측 오차·위험 지표 미평가 상태 저장
- Chronos 첫 실행의 공식 가중치 다운로드 필요
- 이미 받은 가중치의 `CHRONOS_MODEL_DIR` 지정 가능
- 재실행 결과의 같은 이름 파일 덮어쓰기
- 개별 자료·예측 배열의 `.gitignore` 제외

## 그림

```sh
.venv/bin/python -m pip install -r requirements-figures.txt
.venv/bin/python src/build_figures.py
```

- 한글 글꼴 Nanum Gothic 필요
- 다른 설치 위치의 `MODEL_KOREAN_FONT` 지정 가능
- 그래프 수치의 JSON·CSV 결과 참조
- 발표용 그림과 임상 성능 지표의 구분
