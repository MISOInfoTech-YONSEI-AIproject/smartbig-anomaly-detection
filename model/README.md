# Causal-MTAD

환자의 최근 움직임·자세·게이트웨이 기록을 매분 읽고 평소 패턴에서 벗어난 정도를 점수로 반환하는 팀 공통 모델. 태경님의 MT-SelfSup-AD v2 가중치와 최종 실시간 추론 코드(Step 14)를 사용한다.

| 공통 합성 테스트 · 150명 × 180분 | 기본 기준 | F1 기준 |
|---|---:|---:|
| 배포된 테스트 CSV 그대로 입력 | 0.6838 | 0.7574 |
| 움직임 파생변수 3개 재계산 | 0.5789 | 0.6636 |

표의 값은 분 단위 F1이다. 정답은 인위적으로 센서 이상을 넣은 시각이다. 실제 낙상·욕창 등 임상 사건의 성능은 미평가다. [모델 카드](MODEL_CARD.md) · [평가 및 재현](docs/verification.md)

## 실행

Python 3.12, CPU 기준. 비공개 저장소에서 `model/` 폴더를 받아 해당 폴더에서 실행한다. 파일 하나만 열 때보다 폴더 구조를 유지하는 것이 중요하다.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m inference.cli
python -m unittest discover -s tests -v
```

Windows PowerShell에서 환경 활성화 명령은 `.venv\Scripts\Activate.ps1`이다. 인터넷이 차단된 환경에서는 미리 받은 설치 패키지 폴더를 사용한다(`python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt`). 설치 후 모델 실행에는 네트워크가 필요하지 않다.

별도 전달 ZIP의 경우 [가중치 설치](weights/README.md)를 먼저 진행한다. 실행 예제는 가상 센서 4분을 한 줄씩 출력한다. 세 번째 줄은 전체 결측에 따른 판정 보류다.

```sh
python -m inference.cli --csv "/path/to/patient_model_dataset.csv" --policy Val-p98
```

## 파이썬

```python
import csv
from inference import CausalMTAD

model = CausalMTAD()
with open("examples/minutes.csv", encoding="utf-8-sig", newline="") as f:
    minutes = csv.DictReader(f)
    first = model.step(next(minutes))
    for result in model.sequence(minutes):
        print(result["timestamp"], result["status"], result["score"])
```

분마다 같은 객체를 사용한다. 관측 구간이 끝나면 `model.close_segment(patient_id, device_id, sequence_id)`로 해당 구간의 메모리를 해제할 수 있다. 저장소 루트에서 이용할 때는 `from model.inference import CausalMTAD`로 가져온다. [입력·출력과 구간 연결](docs/interface.md)

## 구성

| 경로 | 용도 |
|---|---|
| `weights/`, `configs/` | 원본 가중치와 고정 임계값 |
| `src/`, `inference/` | 신경망·점수 계산, 1분 추론과 CSV 실행 |
| `examples/`, `tests/` | 가상 입력, 자동화 검사와 재현 도구 |
| `results/`, `docs/` | 집계된 실측 결과, 사용 규격과 검증 절차 |
| `manifest.json`, `CHANGELOG.md` | 출처, 파일 SHA-256과 변경 이력 |
