# MT-SelfSup-AD v2 · 자기지도 멀티센서 시계열 이상탐지

첨부 `mga_ensemble_colab.zip`에 포함된 **Proposed (MT-SelfSup-AD v2)**의 코드·설정·집계 결과·그림·학습 번들입니다. ZIP 이름과 달리 **[이전 MGA(PCA+GRU-D)](../mga_ensemble/README.md)와 다른 모델**입니다.

**원본 위험 라벨은 `risk_label=-1`입니다. 아래 성능은 4종 합성 In-Dist 이상과 별도 합성 OOD 벤치마크 기준이며, 실제 낙상·욕창·환자 악화 탐지 성능이 아닙니다.**

## 바로 보기

- [실험 보고서: CV·Test·LOFO·Ablation](outputs/selfsup_v2/SELFSUP_V2_REPORT.md)
- [최종 모델 설정](outputs/selfsup_v2/best_selfsup_v2_config.json)
- **[지표·일반화·원인 추적 해석 범위](docs/INTERPRETATION.md)**
- [실행 노트북](colab_run_all.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/MISOInfoTech-YONSEI-AIproject/smartbig-anomaly-detection/blob/main/EOM_TEAKYOUNG/motion_anomaly_detection/mt_selfsup_ad_v2/colab_run_all.ipynb)
- [최종 학습 번들](outputs/selfsup_v2/mt_selfsup_ad_v2_final.pt)

## 모델 흐름과 학습 방식

```mermaid
flowchart TD
    A[비라벨 원본·관측 마스크] --> B[Train 기준 척도·환자별 보정]
    B --> C[60시점 윈도우·값·마스크·결측 경과시간]
    C --> D[멀티스케일 Conv·Transformer]
    D --> E[시점 이상 분류·채널 분류·가림 복원]
    E --> F[Train 기준 점수 보정·결합·EMA]
    F --> G[Validation에서 기준 고정]
    G --> H[합성 In-Dist·OOD·LOFO 평가]
```

Train 원본을 바탕으로 합성 증강과 시점·채널 의사 정답을 만들고 가림 복원도 함께 학습합니다. **MGA처럼 합성 이상을 평가에만 쓰는 설정과 구분되는 자기지도 모델**입니다. 확정 임상 위험 라벨을 사용했다는 의미는 아닙니다.

| 구성 | 첨부 설정 |
|---|---|
| 입력 | 핵심13개 + 게이트웨이3개, 총16개 변수 |
| 문맥 | window_size=60, train/eval_stride=15, 결측 경과시간 입력 |
| 네트워크 | 멀티스케일 stem, Transformer 3층, d_model=96, n_heads=4, d_ff=192 |
| 작업 | 시점 분류 Focal-BCE·채널 분류·MIT 가림 복원 |
| 결합 | channel_pool_weight=0.25, recon_fusion_weight=0.30, EMA=0.85 |
| 학습 설정 | epochs=20, batch_size=128, lr=0.0012 |

## 저장된 Test 결과

아래는 첨부 `table2_heldout_test_comparison.csv`와 `test_confusion_matrices.csv`의 수치입니다. 업로드 과정에서 재학습하거나 새로운 실험 수치를 생성하지 않았습니다.

| 합성 평가 | VUS-PR | AP | AUROC | Test Best-F1 참고값 | 검증 P95 고정 F1 |
|---|---:|---:|---:|---:|---:|
| In-Dist | 0.9987 | 0.9954 | 0.9996 | 0.9808 | **0.5182** |
| OOD | 0.9938 | 0.9821 | 0.9983 | 0.9486 | **0.5738** |

**Best-F1은 Test 정답으로 고른 최적점이며, 사전에 고정한 경보 기준의 성능으로 제시하지 않습니다.**

| 임계값 정책 | 평가 | 정밀도 | 재현율 | 미변형 시점 경보 비율 | TP / FP / FN |
|---|---|---:|---:|---:|---|
| Validation P95 | In-Dist | 0.3500 | 0.9979 | 0.0685 | 960 / 1,783 / 2 |
| Validation P98 | In-Dist | 0.5128 | 0.9979 | 0.0350 | 960 / 912 / 2 |
| Validation P95 | OOD | 0.4033 | 0.9943 | 0.0810 | 1,401 / 2,073 / 8 |

원인 센서 점수 역시 합성 주입 채널과의 대응을 채점한 값입니다. 실제 질환의 원인이나 인과관계를 검증한 결과가 아닙니다. 팀 공유 구간 평가나 LOF 대비 우월성을 입증한 결과로 합치지 않습니다.

## 그림 5장

![CV In-Dist·OOD](outputs/selfsup_v2/figures/fig1_cv_indist_and_ood.png)

![Test PR·ROC](outputs/selfsup_v2/figures/fig2_pr_roc_indist_and_ood.png)

![합성 시나리오·LOFO](outputs/selfsup_v2/figures/fig3_scenario_heatmap_and_lofo.png)

![Ablation·주입 채널 대응](outputs/selfsup_v2/figures/fig4_ablation_and_attribution.png)

![Best-F1 참고값과 Validation P95 혼동행렬](outputs/selfsup_v2/figures/fig5_confusion_matrices_v2.png)

## 재현과 번들 사용

원본 환자 CSV·환자별 합성 테스트 CSV·이벤트/분 단위 상세 정답표·전체 ZIP은 포함하지 않습니다. 학습 번들은 모델 가중치, 변수 순서, 정규화 통계와 임계값을 담습니다. 집계 PR/ROC 곡선 NPZ도 포함해 결과 그림 재생성이 가능합니다.

PyTorch가 설치된 환경에서 이 폴더를 작업 디렉터리로 사용합니다. 별도 원본 CSV 경로는 `PATIENT_CSV_PATH` 환경변수로 지정합니다.

```bash
python -m pip install -r requirements_colab.txt
python -m pytest -v tests/test_pipeline.py
python -u scripts/10_upgrade_and_benchmark_selfsup_v2.py
# 재학습 없이 저장 결과로 그림만 다시 생성
python -u scripts/10_upgrade_and_benchmark_selfsup_v2.py --replot_only
```

```python
import torch
from src.models import MTSelfSupAD
det, scaler, meta = MTSelfSupAD.load_bundle(
    'outputs/selfsup_v2/mt_selfsup_ad_v2_final.pt', device=torch.device('cpu')
)
# 입력 CSV에는 원래 변수·관측 마스크·분할·시계열 메타데이터가 필요합니다.
# 전처리 및 추론의 전체 예시는 실행 노트북과 보고서를 참조하세요.
```

GitHub용 노트북 준비 셀은 ZIP 해제 대신 이 저장소의 폴더를 사용하도록 바꿨고, CSV 기본 경로와 보고서의 로컬 링크를 이식했습니다. 모델·증강·지표 구현 및 첨부 수치는 변경하지 않았습니다. CUDA/CPU·패키지 차이에 따른 재실행 수치의 완전 일치는 보장하지 않습니다.
