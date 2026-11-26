# 입력과 출력

## 1분 입력

한 행에 동일 시점의 16개 값, 각 값의 `<열이름>_mask` 16개, `patient_id`, `device_id`, `sequence_id`, `timestamp`가 필요하다. 통합 CSV의 다른 열은 모델 입력에서 제외한다. `gateway_quality_raw`가 있으면 원본 품질 처리를 적용한다. 품질 열을 생략하면 POOR 여부를 확인할 수 없으므로 통합 CSV를 사용할 때는 함께 전달한다.

| 채널 | 변수 순서 |
|---|---|
| 움직임·무동 | motion_index, motion_ma3, motion_residual_ma3, motion_delta1, immobility_raw |
| 재실·이탈 | presence, exit_flag |
| 자세 | posture_supine, posture_left_lateral, posture_right_lateral, posture_prone, posture_sitting, posture_standing |
| 게이트웨이 | gateway_c05, gateway_c06, gateway_c08 |

마스크 1은 유효 관측, 0은 결측이다. 1일 때 값은 유한한 수이고, 재실·이탈·자세는 0 또는 1이어야 한다. 실제 0도 관측값으로 처리한다. 마스크 0의 값은 무시한다. POOR이면서 음수인 게이트웨이 값은 마스크가 1이어도 결측 처리한다. 입력 규격 위반은 오류로 반환하며 해당 분의 상태에 반영하지 않는다.

시각은 시간대가 있는 ISO 8601 분 경계다(예: `2026-01-01T09:00:00+09:00`). 환자·장비·구간의 조합으로 상태를 분리한다. 같은 구간은 직전 입력보다 정확히 1분 뒤여야 한다. 중복·역순·건너뛴 시각은 오류다. 연속으로 관측만 빠진 분은 마스크 0인 행으로 전달하고, 실제 관측 구간이 끊어졌다면 새 구간 ID로 시작한다. 시간순 입력 책임은 호출자에게 있다. 서로 다른 구간을 번갈아 입력할 수 있다. 한 객체를 여러 스레드에서 동시에 갱신하는 방식은 검증 범위 밖이다.

## 판정 결과

| 키 | 의미 |
|---|---|
| model, model_version | Causal-MTAD, 1.0.0 |
| timestamp | 시간대를 유지한 입력 시각 |
| status | scored(점수 산출) 또는 insufficient_data(판정 보류) |
| score | 시간 평활을 적용한 이상 점수. 확률과 단위가 다르며 전체 결측 시 null |
| threshold, threshold_policy | 비교에 사용한 반올림 전 임계값과 검증 기준 이름 |
| alert | score ≥ threshold이면 true. 전체 결측은 null |
| history_minutes | 현재 분을 포함한 입력 창 길이, 최대 60분. 결측 분도 경과시간에 포함 |
| observed_channels, missing_rate | 품질 처리 후 관측 채널 수, 결측 비율(1 − 관측 수/16) |
| warming_up | 시작 후 1~59번째 분은 true. 관측이 있으면 이 기간에도 점수 산출 |
| channel_scores | 16개 채널의 상대적 이상 기여 점수. 미관측 채널은 null |
| top_channels | 관측 채널 중 점수가 높은 최대 3개의 이름·점수. 동점은 입력 순서 |
| fall_status | unverified. 임상 사건이 시간대별로 확인되지 않음 |

1분 입력과 여러 행 입력은 같은 `step`을 사용한다. 전체 결측 분도 Step 14 방식으로 경과시간·내부 버퍼·평활 상태를 전진시킨다. 외부 출력은 보류하며 최상위 채널 목록은 빈 목록이다. 채널 점수는 분류 헤드와 복원 오차를 섞은 상대 지표다. 환자 위험 확률, 질환 원인 또는 합이 100%인 기여율로 해석할 수 없다.

## 연계 인계

차후 서비스에서는 환자·장비·구간 키와 관측 마스크를 보존하고 동일 인스턴스에 분 순서대로 전달한다. 이후 결정할 사항은 결측·초기 관측 표시, 실제 사건 기록과의 대조, 알림 전달 기준, 동시 처리 및 상태 수명이다. 이번 공통 모델의 실행과 자동화 검사는 로컬 Python만 사용한다.
