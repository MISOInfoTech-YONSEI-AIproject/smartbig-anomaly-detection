# 모델 입력 읽기 및 검증 기록

07은 시간표 행 위치, 시각 배열, 특성 순서, 메타데이터를 입력 배열과 함께 저장합니다. 아래 결과는 프로젝트 ZIP에 포함된 07 Colab 노트북의 실행 출력과 요약표를 기준으로 작성했습니다.

| 검증 항목 | 방법 | 기록된 결과 |
|---|---|---|
| 입력 개수·형태 | 연속 구간별 예상 개수와 배열 크기 대조 | 움직임 (5515, 5, 2), 게이트웨이 (5320, 5, 6) 일치 |
| 시간·대상 | 각 묶음의 인접 시각 차이, 환자·장비·연속 구간번호 확인 | 모두 1분 간격, 대상 경계 유지 |
| 값·중복 | 배열의 유한값 여부와 입력 간 시간표 행 위치 중복 검사 | 통과 |
| 사용 가능 시점 보존 | 묶음에 포함된 시점과 나머지를 합산 | 움직임 27,575 + 16,587 = 44,162. 게이트웨이 26,600 + 16,378 = 42,978 |
| 저장 후 재읽기 | 임시 PKL을 읽어 배열·표·메타데이터를 저장 전과 대조한 뒤 최종 이름으로 변경 | 07 출력에 저장 및 재읽기 검증 완료 기록 |

[입력 생성 요약](../reports/tables/입력생성_요약.csv) · [검증 코드](../07_sequence_input.ipynb)

## Colab에서 입력 하나 읽기

Drive 연결 후 다음 셀로 배열의 첫 묶음, 특성 순서, 시간 범위를 확인할 수 있습니다.

```python
from pathlib import Path
import numpy as np
import pandas as pd

path = Path("/content/drive/MyDrive/risk_project/results/07_모델입력/latest/07_고정길이입력_전체묶음.pkl")
bundle = pd.read_pickle(path)

for name, source, shape in [
    ("움직임_입력후보", "참조_움직임조사표", (5515, 5, 2)),
    ("게이트웨이_입력후보_탐색용", "참조_게이트웨이조사표", (5320, 5, 6)),
]:
    item = bundle[name]
    x = item["입력배열"]
    assert x.shape == shape
    rows = item["시간표행위치"][0]
    cols = item["특성목록"]
    reference = bundle[source].iloc[rows]
    np.testing.assert_allclose(x[0], reference[cols].to_numpy(dtype=float))
    print(name, x.shape, cols)
    print(item["메타데이터"].iloc[0])
```

이 검증 범위는 입력 구성과 파일 보존까지입니다. 정답 연결, 학습·평가 분리, 위험 감지 성능은 후속 검증 항목입니다.
