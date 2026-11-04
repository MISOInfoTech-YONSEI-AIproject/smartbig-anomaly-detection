# 신호처리 보완 그래프 안내

기존 신호처리 그래프를 유지하면서 상세·초기·전체 가용 상태를 추가했습니다. 처리 알고리즘이나 설정은 변경하지 않았습니다.

| 그래프 | 확인할 내용 |
|---|---|
| [상세 비교](01_signal_detail.svg) | 원본·엄격 필터·초기 추정 포함 추세·과거 기준선, 그리고 원본-추세 잔차 |
| [시작 구간 확대](03_startup_zoom.svg) | 동일 예시의 첫 12개 표본과 초기 출력 부재·준비 표본 부족 구분 |
| [출력 상태](02_output_availability.svg) | 채널별 전체 180,000행의 엄격/초기 추정만/미출력 구분 |

## 읽을 때의 기준

- 채널의 심박·호흡 대응 및 단위는 미확정입니다. 수치를 임상 기준과 직접 비교하지 않습니다.
- 상세·확대 그래프는 기존 examples/signal_examples.csv의 채널1·3 연속 구간을 사용합니다. 환자·장비 식별자와 실제 시각은 그림과 그래프 근거에 포함하지 않습니다.
- 상세 그래프의 채널별 세로축은 독립적입니다. 큰 원본 값을 숨기거나 임의 절삭하지 않았습니다. 확대 그래프는 동일 예시의 앞부분을 자른 것으로 다른 환자 구간으로 바꾼 것이 아닙니다.
- 각 채널 예시가 같은 환자·시간을 뜻하지 않으므로 채널 간 동시 상관을 추론하지 않습니다.
- 잔차는 원본과 추세의 차이이며 오류 크기나 임상 위험 점수가 아닙니다.
- 엄격 출력과 초기 추정만 있는 출력을 구분합니다. 두 범주와 미출력을 합하면 해당 채널 전체 행 수입니다.
- 이 예시에는 결측·단절이 없습니다. 결측 비보간과 경계 초기화는 별도 저장 결과 검증 기록을 확인합니다.

## 근거·재생성

[graph_data.json](graph_data.json)에 출처 파일 해시, 표시 범위, 출력 상태 건수, 계산 검사 범위를 남겼습니다. 상세 환자 CSV는 공유하지 않습니다.

개인 실행 환경에 생성된 v2 결과와 한국어 TrueType 글꼴이 필요합니다. 시각화 패키지는 pandas, numpy, reportlab입니다. HAN_JEONGWON 폴더에서 다음 명령을 실행합니다.

```bash
python -m pip install pandas numpy reportlab
python biosignal_processing/render_diagnostics.py --source-dir biosignal_processing/results_private --output-dir biosignal_processing/results_private/examples/diagnostics
```

Windows 기본 글꼴은 C:/Windows/Fonts/malgun.ttf입니다. 다른 환경에서는 --font-path로 한국어 글꼴 파일을 지정합니다. SVG와 동일한 구성의 PDF가 생성됩니다. 원본 필터값은 재계산하지 않고 저장된 예시와 집계를 시각화합니다.

