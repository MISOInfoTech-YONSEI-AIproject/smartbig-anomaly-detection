# 최종 모델 · 움직임 이상탐지 LOF

30분 움직임 구간이 학습 자료에서 관찰한 주변 구간들과 얼마나 다른지 점수로 계산합니다. **이웃 45개, 맨해튼 거리, 움직임 특징 28개, 증강 없음**을 최종 설정으로 사용합니다.

| 파일 | 용도 |
|---|---|
| [final_lof.joblib](final_lof.joblib) | 학습된 모델, 특징 변환 설정, 검증에서 정한 알림 임계값 |
| [team_test.csv](evaluation/team_test.csv) | 기존 모델과 최종 모델의 공통 테스트 결과. `model=candidate`가 최종 모델, `type=primary`가 주 평가 |
| [team_thresholds.json](evaluation/team_thresholds.json) | 모델별 점수를 알림으로 바꾸는 기준. 최종 모델 값은 `candidate` 항목 |

## 결과

같은 30분 구간의 원본 285개와 변형본 285개를 비교했습니다. 아래 5%·10%는 검증 원본에서 설정한 알림 상한입니다.

| 기준 | 변형 탐지 · 기존 → 최종 | 원본 알림 · 기존 → 최종 | F1 · 기존 → 최종 |
|---|---:|---:|---:|
| 5% | 47 → 52 | 16 → 17 | 0.2701 → **0.2938** |
| 10% | 71 → 73 | 30 → 25 | 0.3698 → **0.3812** |

1%·20%·균형 기준에서는 기존 모델의 F1이 더 높았습니다. 평가 대상은 급증·수준 변화 등 인위적으로 넣은 센서 변화입니다. 실제 낙상·욕창 위험에 대한 성능은 미평가 상태입니다. [전체 성능표](evaluation/team_test.csv) · [모델 선정 실험](../seed_optuna/)

## 실행

저장소를 내려받은 뒤 `KIM_YONGJOON/model/final_model` 폴더에서 실행합니다. Python 3.12 기준입니다.

```bash
python -m pip install -r ../lof_refinement/requirements.txt
python ../lof_refinement/src/inference.py --model final_lof.joblib --input ../lof_refinement/example_input.json --policy alarm_05
```

입력은 1분 간격의 움직임 30개, 시각, 관측 여부입니다. 과거 60분 기록이 있으면 개인 기준선에 활용합니다. 출력에서 `anomaly_score`는 이상 점수, `review_required`는 선택한 기준에서의 알림 여부입니다. 관측이 부족하면 `insufficient_data`를 반환합니다.

아래 명령은 저장된 모델을 공통 테스트에 적용하고 기존·최종 모델의 성능표 40행을 대조합니다.

```bash
python ../seed_optuna/team_test.py --verify-only
```

[팀 공통 테스트 데이터셋](../../../shared_test_dataset/) · [학습·검증 전체 재현](../seed_optuna/README.md) · [모델 목록](../README.md)
