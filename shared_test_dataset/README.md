# 팀 공통 테스트 데이터셋

11월 18일 모델 비교에 사용한 [테스트 배열](test_evaluation.npz)과 [구간별 설명표](test_metadata.csv). 두 파일의 행 순서는 동일. 각자 학습한 모델과 검증에서 정한 임계값을 그대로 적용.

| 구분 | 원본 | 변형 | 합계 |
|---|---:|---:|---:|
| 단일 급증 | 146 | 146 | 292 |
| 수준 변화 | 139 | 139 | 278 |
| **주 평가 합계** | **285** | **285** | **570** |
| 보조 평가 · 변동 폭 증가 | 30 | 30 | 60 |

**비교 기준** · `evaluation_role == "primary"`인 570개에서 정밀도·재현율·F1, 변형 탐지 수와 원본 알림 수 집계. 각 쌍은 같은 30분의 원본과 변형본으로 구성. `y_experiment`의 0은 미변형, 1은 인위적 변형을 의미. 평가 대상은 움직임 변화 탐지이며 실제 낙상·욕창 판정은 포함하지 않음.

```python
import numpy as np
import pandas as pd

# shared_test_dataset 폴더에서 실행
meta = pd.read_csv("test_metadata.csv", float_precision="round_trip")
with np.load("test_evaluation.npz", allow_pickle=False) as z:
    assert np.array_equal(meta["sample_id"], z["sample_ids"])
    primary = meta["evaluation_role"].eq("primary").to_numpy()
    motion = z["X_raw"][primary, :, 0]       # 570개 구간 × 30분
    mask = z["feature_mask"][primary, :, 0]  # True인 위치만 관측값
    y_test = z["y_experiment"][primary]      # 결과 집계용
```

4채널 모델에는 `X_raw`(원래 단위) 또는 `X`(Train 기준 표준화)와 `feature_mask` 사용. 채널 순서는 움직임지수, 3분 이동평균, 이동평균 잔차, 1분 차분. 개인 기준선을 쓰는 모델은 설명표의 `past60_mean`, `past60_std`, `past60_count` 사용 가능. 구간 시작 전 같은 환자·장비의 60분 기록에서 계산한 값. 표본 번호·쌍 번호·평가 유형·라벨은 모델 입력에서 제외.

테스트 배열 SHA-256 · `6a15f9a3c5b4528d46de299c09dbca62ff6ac3d622c68ecc92da9399773856f3`. [기존 실험 기록](../KIM_YONGJOON/model/lof_refinement/results/protocol.json) · [기존 테스트 결과](../KIM_YONGJOON/model/lof_refinement/results/test_metrics.csv)
