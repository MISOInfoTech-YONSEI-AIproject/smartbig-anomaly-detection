# 선정

## 기준

- 현재 입력: 과거 30시점·13개 변수·변수별 유효 표시
- 목표: 다음 1분 움직임 예측
- 지표: 검증 RMSE 중심·MAE 보조
- 학습 조건: 초기값 7·17·37, 최대 20회, 조기 종료 4회, 학습률 0.001
- 모델 선정: 검증 결과 기반
- 평가 결과: 선정 이후 확인
- 임상 위험 성능의 판단 제외

## PatchTST

- **개발 후보 선정**
- 실행한 AI 후보 중 가장 작은 평균 검증 RMSE **0.16284**
- 평균 기준의 검증 RMSE **0.16265** 대비 개선 근거 미확인
- 30시점의 5시점 패치 6개 구성
- 값 13개·유효 표시 13개의 26채널 입력
- 은닉 크기 32·층 2개·채널 attention 적용
- 맞춤 구성의 파라미터 **17,633개**
- HF 구현을 활용한 새 학습, 공개 IBM 가중치 전이와 구분
- [공식 문서](https://huggingface.co/docs/transformers/model_doc/patchtst)

## PatchTSMixer

- 비교 후보 유지
- 평균 검증 RMSE **0.16409**
- 이번 설정에서 PatchTST보다 큰 오차
- 채널 혼합 구성·마스크 연결·저장·재실행 확인
- 맞춤 구성의 파라미터 **18,641개**
- 모델 계열 명칭만으로 경량 우위 판단 불가
- [공식 문서](https://huggingface.co/docs/transformers/model_doc/patchtsmixer)

## Chronos

- 사전학습 비교 후보 유지
- 검증 RMSE **0.17042**
- 공식 사전학습 가중치의 로컬 실행
- 파라미터 **27,934,624개**
- 움직임 대상·과거 보조변수 12개 사용
- 미래 재실·자세값의 입력 없음
- 환자 간 정보 공유 옵션 비활성화
- 추가 학습 없는 결과, 미세조정 효과의 판단 제외
- [모델 카드](https://huggingface.co/autogluon/chronos-2-small)

## MOMENT

- 입력 처리 보완으로 보류
- 변수별 마스크와 시점 단위 마스크의 차이
- 13개 변수 모두 유효한 시점만 선택하는 단순 변환의 정보 손실
- 해당 변환의 8시점 완전 유효 패치 비율 **0.207%**
- 30시점·패치 길이 8의 불일치, 패딩·채널별 처리 필요
- 공식 마스크 함수 실행 검사, 전체 모델 학습·예측 미실행
- 복원 입력에 MA·잔차를 남기는 경우 정답 역산 누출 검토 필요
- [모델 카드](https://huggingface.co/AutonLab/MOMENT-1-small)·[공식 마스크](https://github.com/moment-timeseries-foundation-model/moment/blob/main/momentfm/utils/masking.py)

## Transformer

- 시간 특징·지연값 설계 보완으로 보류
- 과거 입력 길이: 문맥 길이 + 최대 지연
- 문맥 30·지연 1·실제 입력 30의 길이 오류 확인
- 문맥 29·지연 1의 실행 확인
- 미학습 단변량 구조의 입출력 검사, 전체 학습 비교 미실행
- [공식 문서](https://huggingface.co/docs/transformers/model_doc/time_series_transformer)

## 출처

- 라이선스: PatchTST·PatchTSMixer·Chronos의 Apache-2.0, MOMENT의 MIT
- Time Series Transformer: HF 구현 Apache-2.0·관광 예제 가중치 MIT
- 공개 IBM 설정: 과거 512시점·7채널·미래 96시점
- 현재 30시점·13개 변수와의 차이, 맞지 않는 가중치의 무조건 적용 제외
- 모델 리비전: [기록](../results/hf_model_revisions.json)
