# 가중치

비공개 팀 저장소에서 사용이 승인된 원본 `mt_selfsup_ad_v2_final.pt`. 외부 공유용 ZIP에는 가중치를 포함하지 않는다. 팀원은 비공개 저장소의 `model/weights/`에서 파일을 받아 ZIP을 푼 모델 폴더에서 아래 명령을 실행한다.

```sh
python -m inference.install_weights "/path/to/mt_selfsup_ad_v2_final.pt"
```

원본 SHA-256은 `configs/inference.json`에 기록되어 있다. 설치와 추론 시작 시 파일을 확인한다.
