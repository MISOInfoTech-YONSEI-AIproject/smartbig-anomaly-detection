# 실행 확인

2026-11-02 원본 5개를 읽는 기존 pipeline과 새 신호처리를 실행했습니다. 기존 최종 행 수는 motion 149,933, gateway 148,879로 일치했습니다.

- 새 notebook의 코드 셀 7개를 로컬 IPython에서 순서대로 실행했고 오류 없이 완료했습니다. 그림 출력도 실행했습니다.
- 별도 저장 결과 검사 11개 통과: 원본 수치·0 보존, train 전용 scaler, mask, 고정 길이, 시간·환자·split·단위 구분 등을 확인했습니다.
- 가상 자료의 동작 검사 10개 통과: 미래 값 수정, 공백 삽입, 긴 공백·단위 전환, 실제 0, train 전용 scaling 등을 확인했습니다.
- 외부 로컬 Jupyter kernel 시작은 이 실행 환경에서 완료되지 않아 로컬 IPython 순차 실행으로 검증했습니다. 새 최종본의 Colab 전체 실행·결과 대조는 사용자가 직접 확인할 예정입니다. 사용자 요청으로 추가 실행은 중단했습니다. 이전 01 notebook의 Colab 확인과 구분합니다.
- 모델 학습·임상 위험 평가·실제 장비 노이즈 제거 정확도는 검증하지 않았습니다.

자세한 상태는 `sample_results/signal/summary/notebook_execution.json`, `independent_validation.json`, `validation.json`에 있습니다. 개인 실행 notebook과 상세 배열은 공유본에 포함하지 않습니다.
