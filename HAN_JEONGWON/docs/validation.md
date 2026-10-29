# 검증 범위와 재실행

## 수행한 검사

원본 5개 SHA-256 불변, 키 유일성, 구간 종료보다 미래인 측정 미사용, 관측률 상한, 모델 입력에서 기존 위험도·판정 제외, 분할 경계 제외, 시간순 순서, 숫자 입력 유한값을 파이프라인에서 검사했습니다. 총 15개가 통과했습니다.

저장된 CSV를 다시 읽어 행 수 대사, 충돌값의 분석 제외, 전체 구간의 움직임 평균·유효수 재계산, train 중앙값/IQR 재계산, 각 분할의 변환값·결측 표시, 분할 ID 중복 여부, 혼합 날짜 파싱을 확인했습니다. 총 69개가 통과했습니다. 실행코드는 [verify_outputs.py](../verify_outputs.py), 기록은 [independent_validation.json](../quality/independent_validation.json)에 있습니다.

이는 코드·데이터 처리의 일관성 검증입니다. 서로 독립적인 임상 사례 69개 또는 모델 성능 평가를 의미하지 않습니다.

## 재실행

Python 3.12.14, pandas 3.0.1, numpy 2.3.5 환경에서 실행했습니다. `requirements.txt`는 pandas 버전을 고정하고 numpy·openpyxl 허용 범위를 지정합니다. 원본은 개인 환경에 준비합니다.

```bash
cd HAN_JEONGWON
python -m pip install -r requirements.txt
python preprocess.py --input-dir data/raw --output-dir results_private
python verify_outputs.py --output-dir results_private
```

`verify_outputs.py`의 구간 재계산은 이번 기본 설정인 15분과 제공 데이터에 대한 검사입니다. 창 길이·입력 스키마를 바꿀 때는 검증 기준도 함께 조정해야 합니다. 입력 스키마가 달라지면 코드를 검토한 뒤 사용합니다.

## 그래프 재생성

3개 그래프의 입력 수치와 단위는 [chart_data.json](../visualization/chart_data.json)에 저장했습니다. Windows PowerShell의 System.Drawing을 사용하는 [render_results.ps1](../visualization/render_results.ps1)로 다시 생성합니다. 시각화 도구는 전처리·모델 입력을 수정하지 않습니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File visualization/render_results.ps1
```

## 검증하지 않은 것

실제 SmartBIG 실행, 클라우드 배포, 알림 발송, Colab 전체 실행, 임상 위험도 정확도는 이번 결과에 포함되지 않습니다. 수신시각이 없어 실제 온라인 도착 순서·지연도 검증하지 않았습니다. 원본의 미확정 코드·단위·환자 입원 이력은 기업 확인이 필요합니다.
