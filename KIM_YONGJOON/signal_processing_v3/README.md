# 김용준 — MA 및 시계열 신호처리 v3

기존 형식 정리·EDA에 **시간축 정렬, 신호처리 전후 비교, 고정 길이 모델 입력**을 추가했습니다. 회의 피드백에 따라 모델링은 데이터 확보·정의 확인 후 진행하며, 11/13 논문 투고 형태의 중간보고를 준비합니다.

먼저 [쉬운 결과 보고서](REPORT.md)와 [발표 대본](MEETING_SCRIPT.md)을 읽으세요. [HTML 보고서](report.html)는 저장소를 내려받은 뒤 브라우저에서 열면 그림과 설명을 함께 볼 수 있습니다. 모델 입력 구조는 [MODEL_INPUT.md](MODEL_INPUT.md), 실행 검증은 [VALIDATION.md](VALIDATION.md), 논문은 [RESEARCH_NOTES.md](RESEARCH_NOTES.md)에 있습니다.

## Colab 실행

1. [03_signal_processing_colab_v3.ipynb](03_signal_processing_colab_v3.ipynb)를 다운로드해 Google Colab의 **노트 업로드**로 엽니다.
2. CPU에서 위부터 실행하고 제공된 원본 CSV 3개·Excel 2개 또는 ZIP을 업로드합니다. 구현이 노트북에 포함되어 GitHub 인증이 필요 없습니다.
3. 처리 전후 그래프와 입력 검사 결과를 읽고 `MY_DECISIONS`에 판단을 기록합니다.
4. 마지막 셀에서 생성한 `signal_results_private_v3.zip`을 Colab 파일 패널에서 내려받습니다. 상세 결과는 GitHub에 올리지 않습니다.

## 로컬 실행

저장소의 `KIM_YONGJOON/` 폴더에서:

```bash
python -m pip install -r signal_processing_v3/requirements.txt
python -m unittest discover -s signal_processing_v3/tests -v
python signal_processing_v3/pipeline.py --data-dir data/raw --output-dir signal_processing_v3/results_private
python signal_processing_v3/verify_outputs.py signal_processing_v3/results_private
```

원본 파일명은 기존 README의 5개 이름을 유지합니다. 원본을 수정하지 않고 별도 결과 폴더를 사용합니다.

## 파일 역할

| 파일 | 역할 |
|---|---|
| pipeline.py | 1분 정렬·중복·분할·정규화·30시점 입력 생성 |
| filters.py | MA3/5/7·EMA·중앙값·SG·Butterworth·Hampel 후보 |
| review.py | 처리 전후 그림 9개·합성 신호 검증·비교표 |
| load_inputs.py | 값과 마스크를 모델 입력으로 읽기 |
| verify_outputs.py | 저장한 파일을 다시 읽는 독립 검사 |
| config.json | 길이·관측률·시간 분할 등 검증용 설정 |
| sample_results/ | 식별자를 표시하지 않은 그림과 집계표 |

기본 모델 입력에는 모션 원본·과거 필터·잔차·상태·결측 표시를 함께 사용합니다. `offline`이 붙은 필터는 미래 관측을 사용하는 비교용이며 기본 입력에 넣지 않습니다. 원본·개인별 처리 데이터·NPZ·전체 실행 노트북은 이 공유 폴더에 포함하지 않습니다.
