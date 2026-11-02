# 시계열 신호처리 코드

기존 전처리의 환자·시각 통합표에 적용할 수 있는 신호처리 구현입니다. 이 폴더에는 코드와 일반 실행 방법만 공유합니다. 실제 환자 데이터, 데이터 기반 집계·품질 결과, 실제 구간 그래프는 포함하지 않았습니다.

## 구현된 처리

- 원본을 덮어쓰지 않고 후향 중앙값·EWMA 결과를 별도 생성
- 결측·품질 부적합·환자/장비/단위 변경·시간 단절 시 연속 구간 분리
- 원본 변화량·필터 잔차·급변/평탄 후보 표시
- 설정한 시간창 단위로 통계 및 품질 특징 집계
- 미래 값 변경 시 과거 결과 불변 등 가상 데이터 기반 회귀 테스트

필터 길이·평활 계수·기대 간격·품질 기준은 [config.json](config.json)의 실험 설정입니다. 임상 위험 임계값이 아닙니다. 채널 의미와 단위는 기업 명세에 맞춰 확인해야 합니다. 파형을 복원하거나 HRV를 계산하는 구현은 포함하지 않습니다.

## 실행

저장소의 HAN_JEONGWON 폴더에서 기존 전처리로 입력을 준비한 후 실행합니다. 원본과 상세 결과는 개인 환경에 보관합니다.

```bash
python -m pip install -r biosignal_processing/requirements.txt
python biosignal_processing/process_signals.py --input-dir results_private --output-dir biosignal_processing/results_private
python -m unittest discover -s biosignal_processing -p test_signals.py -v
```

입력은 `results_private/features/patient_sensor_1min.csv`입니다. 실행 시 `signals/`, `features/`, `quality/`, `examples/` 결과가 지정한 개인 출력 폴더에 생성됩니다. 입력 원본을 덮어쓰지 않습니다.

그래프 생성도 개인 환경에서 수행합니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File biosignal_processing/plot_examples.ps1 -Root biosignal_processing/results_private
```

## 코드

[처리 구현](process_signals.py), [가상 입력 테스트](test_signals.py), [그래프 생성 코드](plot_examples.ps1), [패키지](requirements.txt), [코드 체크섬](code_manifest.json)을 확인할 수 있습니다. 실제 데이터 처리 결과의 공개 여부는 별도로 결정합니다.
