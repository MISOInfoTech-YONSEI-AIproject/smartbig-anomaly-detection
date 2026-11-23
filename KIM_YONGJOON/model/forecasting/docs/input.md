# 입력

## 변수

| 구분 | 변수 |
|---|---|
| 움직임 | `motion_index`, `motion_ma3`, `motion_residual_ma3`, `motion_delta1` |
| 부동 | `immobility_raw` |
| 상태 | `presence`, `exit_flag` |
| 자세 | `posture_supine`, `posture_left_lateral`, `posture_right_lateral`, `posture_prone`, `posture_sitting`, `posture_standing` |

- 위 표 순서의 13개 변수 고정
- 한 환자·한 연속 구간의 30시점
- 정확한 1분 간격·시간순 정렬
- 환자·장비 변경·구간 경계를 넘는 연결 제외
- 입력값과 같은 크기의 `feature_mask` 필수
- 실제 0과 결측 대체 0의 구분
- 게이트웨이 미확정 수치의 기본 입력 제외
- 부동시간 단위·일부 자세 코드 의미의 추가 확인 필요

## 정규화

- 움직임 4개·부동 1개의 학습 기준 표준화
- 재실·이탈·자세 8개의 유효 0·1 유지
- 기준 파일: `results/normalization_config.json`
- 통합 전처리 `X` 배열의 정규화 완료 상태
- `standardized=True`를 통한 재정규화 방지
- 원시값 입력의 `standardized=False` 사용

## 결측

- 유효 표시 1의 관측값만 입력 관측으로 해석
- 무효 자리의 모델 호출 전 정리
- 관측 여부의 별도 채널 전달
- 유효 움직임 24개 미만 또는 연속 무효 3개 이상의 판정 보류
- 다음 관측 부재 시 예측 오차 계산 보류
- 점수 부재의 `null` 유지
