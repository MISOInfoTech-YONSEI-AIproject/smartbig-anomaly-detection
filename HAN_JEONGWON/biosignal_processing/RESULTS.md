# v2 코드 검증과 결과 확인

이번 GitHub 갱신은 v2 코드, 처리 기준, 가상 데이터 회귀 테스트를 포함합니다. 새 실제 환자 데이터 기반 집계와 그래프는 로컬에 유지하고 이 페이지에 게시하지 않았습니다. 기존 examples/signal_processing.png 및 quality/summary.json, channel_summary.csv는 이전 v1 실행 자료입니다.

## 보완한 동작

- 원본·엄격 필터·준비 표본 부족을 표시하는 초기 추정 추세 분리
- 결측·품질·단위·시간·환자·장비·학습 분할 경계에서 필터 상태 초기화
- 결측 비보간과 원본 보존, 유효 관측을 분모로 한 비율 계산
- 모델 입력 허용 목록 및 train 전용 중앙값/IQR 계산
- 라벨의 출처·확정·시점 감사와 자동 학습 승인 금지

가상 데이터 회귀 테스트 18개가 통과했습니다. [test_results.txt](quality/test_results.txt)와 [test_signals.py](test_signals.py)에서 검증 내용을 확인할 수 있습니다. 테스트 수는 임상 사례나 성능 점수가 아닙니다.

## 실행 후 확인

개인 환경에서 [README](README.md)의 명령을 실행하면 signals/, features/, model_inputs/, quality/label_audit.csv, examples/ 결과가 지정한 출력 폴더에 생성됩니다. 원본값과 엄격/초기 추정 값을 구별하고, 임상 판정으로 해석하지 않습니다. 채널 의미·단위·예측 라벨 정의를 확인한 뒤 사건 기반 성능 평가가 필요합니다.
