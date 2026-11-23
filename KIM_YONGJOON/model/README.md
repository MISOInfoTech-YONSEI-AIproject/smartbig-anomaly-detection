# 모델

**최종 모델은 [final_model](final_model/)에서 확인할 수 있습니다.** 30분 동안의 움직임과 이전 60분 기록을 바탕으로 이상 점수를 계산하는 LOF입니다.

| 찾는 내용 | 위치 |
|---|---|
| 최종 모델 파일, 한 구간 추론, 공통 테스트 결과 재현 | **[최종 LOF](final_model/)** |
| 팀 모델의 정밀도·재현율·F1 비교 | [공통 테스트 성능표](final_model/evaluation/team_test.csv) · [팀 공통 데이터](../../shared_test_dataset/) |
| 최종 설정을 선택한 이유 | [시드·Optuna·데이터 증강 실험](seed_optuna/) |

## 실험 기록

| 단계 | 폴더 | 확인할 내용 |
|---|---|---|
| 1 · 움직임 예측 | [forecasting](forecasting/) | 다음 1분 예측, PatchTST와 평균 기준 모델의 오차 |
| 2 · 이상탐지 | [anomaly_detection](anomaly_detection/) | 규칙 기반·비지도·자기지도 모델의 변형 탐지 성능 |
| 3 · 입력 비교 | [feature_comparison](feature_comparison/) | 움직임 파생변수, 개인 기준선, 알림 기준별 비교 |
| 4 · LOF 보완 | [lof_refinement](lof_refinement/) | 이웃 75개 기준 모델과 이전 설정 간 비교 |
| 5 · 최종 선정 | [seed_optuna](seed_optuna/) | 시드 3종, 하이퍼파라미터 52개 조합, 보수적 증강 실험 |

각 실험의 README에서 해당 코드·결과·실행 방법을 확인할 수 있습니다.
