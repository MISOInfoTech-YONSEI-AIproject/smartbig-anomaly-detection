# MT-SelfSup-AD v2: 고도화 아키텍처 및 전체 벤치마크 결과 보고서

본 보고서는 기존 최고 성능 모델 `SelfSup-AD v1`을 **실무 적용성(센서 단위 원인 추적 + 단일 배포 번들)**과 **학술적 일반화 검증(미학습 OOD · 4-Way LOFO Zero-Shot)**까지 모두 충족하는 1위 플래그십 모델 **`Proposed (MT-SelfSup-AD v2)`**로 업그레이드하고, 기존 비교 모델 10종과 함께 검증한 최종 실험 결과를 정리한 문서입니다.

---

## 1. 핵심 업그레이드 요약 (`SelfSup-AD v1` → `MT-SelfSup-AD v2`)

| 개선 항목 | `SelfSup-AD v1` (기존) | `MT-SelfSup-AD v2` (고도화) |
| :--- | :--- | :--- |
| **문맥 길이 & 결측 시간 인식** | `30분` 윈도우, 값/마스크(`2F`)만 입력 | **`60분` 윈도우 + 결측 경과 시간 `log1p(delta)` (`3F`) 입력** |
| **시계열 인코더 백본** | 단일 `Conv1d(k=3)` + `2-Layer Transformer (d=64)` | **멀티스케일 Dilated Conv1d (`d=1,2,4`) + `3-Layer Transformer (d=96)`** |
| **다중 작업(Multi-Task) 헤드** | 시점 스칼라(`step_head`) 1개만 학습 | ① **시점 이상 탐지(Focal-BCE)**<br>② **센서별 원인 추적(`channel_head`, 16채널)**<br>③ **비지도 마스킹 복원(`MIT recon_head`)** |
| **추론 및 점수 결합** | 시점 확률 단순 평균 | **블록 교차 MIT 복원(5분 블록)** + **Train-Only Tail-Z 퓨전(`cpw=0.25, rfw=0.30`)** + **인과 EMA(`α=0.85`)** |
| **원인 센서 설명 가능성** | 불가 (`has_channel_attribution = False`) | **가능 (`Top-1 적중률 97.9%`, `OOD Top-3 재현율 79.3%`)** |
| **배포 번들** | 미추출 | **`outputs/selfsup_v2/mt_selfsup_ad_v2_final.pt` (`1.27 MB`)** |

---

## 2. Table 1: 5-Fold `GroupKFold` 교차검증 결과 (`850 Non-Test Patients`)

그룹 누수 방지를 위해 `split_group_id` 기준 5-Fold 교차검증(각 Fold 학습 `680명` / 검증 `170명`)을 **분포 내 벤치마크(In-Dist)**와 **완전 미학습 OOD 벤치마크(Strict Unseen OOD)** 양쪽에 동시 적용한 **Mean ± SD** 결과입니다([table1_5fold_cv_summary.csv](table1_5fold_cv_summary.csv)).

| Method | Norm | In-Dist VUS-PR | In-Dist PR-AUC | In-Dist AUROC | In-Dist Best-F1 | Unseen OOD VUS-PR | Unseen OOD PR-AUC | Unseen OOD AUROC | Unseen OOD Best-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stat Z-Score | `global` | 0.5565±0.0234 | 0.4199±0.0155 | 0.9075±0.0073 | 0.4537±0.0123 | 0.3655±0.0282 | 0.2785±0.0138 | 0.8634±0.0051 | 0.3786±0.0199 |
| Isolation Forest | `global` | 0.4068±0.0423 | 0.2946±0.0311 | 0.8539±0.0131 | 0.3557±0.0369 | 0.3095±0.0132 | 0.2150±0.0142 | 0.8023±0.0122 | 0.2968±0.0180 |
| One-Class SVM (RBF) | `global` | 0.6048±0.0294 | 0.4848±0.0138 | 0.8889±0.0089 | 0.5907±0.0178 | 0.5657±0.0314 | 0.4839±0.0190 | 0.8987±0.0040 | 0.5875±0.0176 |
| Vanilla PCA | `global` | 0.6804±0.0334 | 0.5431±0.0355 | 0.8868±0.0121 | 0.5507±0.0328 | 0.8133±0.0265 | 0.6396±0.0334 | 0.9081±0.0087 | 0.6179±0.0336 |
| LSTM-AE | `global` | 0.7381±0.0373 | 0.5964±0.0452 | 0.9483±0.0067 | 0.6019±0.0402 | 0.9234±0.0145 | 0.8066±0.0174 | 0.9637±0.0014 | 0.7532±0.0193 |
| Transformer-AE | `global` | 0.8312±0.0229 | 0.7100±0.0229 | 0.9627±0.0036 | 0.6907±0.0152 | 0.9083±0.0131 | 0.7469±0.0171 | 0.9515±0.0035 | 0.6966±0.0184 |
| Masked PCA | `hybrid` | 0.9267±0.0173 | 0.8158±0.0230 | 0.9562±0.0109 | 0.7743±0.0301 | 0.9538±0.0068 | 0.8690±0.0087 | 0.9673±0.0053 | 0.8116±0.0119 |
| SAITS-AD | `hybrid` | 0.7197±0.0244 | 0.5959±0.0255 | 0.9553±0.0024 | 0.6425±0.0162 | 0.7014±0.0653 | 0.5925±0.0570 | 0.9503±0.0052 | 0.6154±0.0369 |
| GRU-D Hybrid | `hybrid` | 0.5772±0.0182 | 0.5241±0.0128 | 0.9406±0.0028 | 0.6374±0.0132 | 0.6462±0.0319 | 0.5778±0.0241 | 0.9399±0.0039 | 0.6417±0.0221 |
| `SelfSup-AD v1` | `hybrid` | 0.9963±0.0011 | 0.9840±0.0033 | 0.9965±0.0017 | 0.9597±0.0041 | 0.9844±0.0047 | 0.9309±0.0148 | 0.9829±0.0055 | 0.8841±0.0146 |
| **`Proposed (MT-SelfSup-AD v2)`** | `hybrid` | **0.9982±0.0022** | **0.9954±0.0023** | **0.9997±0.0002** | **0.9808±0.0027** | **0.9954±0.0013** | **0.9855±0.0025** | **0.9989±0.0006** | **0.9490±0.0067** |

- **전 구간 1위 + Unseen OOD 압도적 개선**: `MT-SelfSup-AD v2`는 5-Fold 평균 **Unseen OOD PR-AUC `0.9309 → 0.9855`(+5.46%p)**, **Unseen OOD Best-F1 `0.8841 → 0.9490`(+6.49%p)**, **In-Dist PR-AUC `0.9840 → 0.9954`**을 달성했으며 Fold 간 표준편차도 극히 낮습니다.

---

## 3. Table 2: 잠금 Held-Out Test 1회 최종 평가 (`150 Unseen Patients`)

튜닝에 단 한 번도 노출되지 않은 Test 150명(`seed=9999` In-Dist + `seed=8888` Unseen OOD) 최종 평가 결과입니다([table2_heldout_test_comparison.csv](table2_heldout_test_comparison.csv), [test_confusion_matrices.csv](test_confusion_matrices.csv)).

| Method | In-Dist VUS-PR | In-Dist PR-AUC | In-Dist AUROC | In-Dist Best-F1 | OOD VUS-PR | OOD PR-AUC | OOD AUROC | OOD Best-F1 | In-Dist Top-1 Hit | OOD Top-3 Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer-AE | 0.8024 | 0.6777 | 0.9606 | 0.6703 | 0.8746 | 0.6981 | 0.9463 | 0.6536 | N/A | N/A |
| Masked PCA | 0.9359 | 0.8201 | 0.9564 | 0.7879 | 0.9326 | 0.8350 | 0.9538 | 0.7905 | 33.7% | 65.8% |
| SAITS-AD | 0.6694 | 0.5455 | 0.9517 | 0.6055 | 0.7021 | 0.5790 | 0.9429 | 0.6018 | 94.7% | 85.5% |
| GRU-D Hybrid | 0.5302 | 0.4928 | 0.9331 | 0.6314 | 0.6305 | 0.5649 | 0.9335 | 0.6353 | 92.8% | 84.0% |
| `SelfSup-AD v1` | 0.9960 | 0.9832 | 0.9966 | 0.9578 | 0.9847 | 0.9259 | 0.9822 | 0.8784 | 0.0% (불가) | 0.0% (불가) |
| **`Proposed (MT-SelfSup-AD v2)`** | **0.9987** | **0.9954** | **0.9996** | **0.9808** | **0.9938** | **0.9821** | **0.9983** | **0.9486** | **97.9%** | **79.3%** |

### Held-Out Test 혼동 행렬 비교 (`In-Dist` 27,000타임스텝 / `Unseen OOD` 27,000타임스텝)

- **In-Dist (`Best-F1` 기준)**:
  - `SelfSup-AD v1`: `TP=907, FN=55, FP=25` (`Precision 97.32%`, `Recall 94.28%`, `F1 0.9578`)
  - **`MT-SelfSup-AD v2`**: **`TP=943, FN=19, FP=18`** (**`Precision 98.13%`, `Recall 98.02%`, `F1 0.9808`**, 미탐 `FN` 65% 감소)
- **Unseen OOD (`Best-F1` 기준)**:
  - `SelfSup-AD v1`: `TP=1,156, FN=253, FP=67` (`Precision 94.52%`, `Recall 82.04%`, `F1 0.8784`)
  - **`MT-SelfSup-AD v2`**: **`TP=1,338, FN=71, FP=74`** (**`Precision 94.76%`, `Recall 94.96%`, `F1 0.9486`**, 미탐 `FN` 72% 감소)
- **무라벨 운영 임계치 (`Val-p95` 기준, Test 미열람 캘리브레이션)**:
  - `MT-SelfSup-AD v2` In-Dist **`Recall 99.79%` (`FN=2`)**, Unseen OOD **`Recall 99.43%` (`FN=8`)**

---

## 4. Table 3: 4-Way Leave-One-Family-Out (LOFO) Zero-Shot 검증

특정 이상 계열을 **학습 증강에서 100% 제거한 뒤**, 해당 미학습 이상을 Zero-Shot으로 탐지하는 스트레스 테스트 결과입니다([table3_lofo_zero_shot_ood.csv](table3_lofo_zero_shot_ood.csv)).

| 학습에서 완전히 제외한 이상 유형 | `SelfSup-AD v1` Zero-Shot VUS-PR (PR-AUC) | `MT-SelfSup-AD v2` Zero-Shot VUS-PR (PR-AUC) | 개선폭 |
| :--- | :---: | :---: | :--- |
| **`contextual_drift`** (문맥 이탈·드리프트 계열 전부 제외) | 0.9175 (`0.7797`) | **0.9527 (`0.8588`)** | **PR-AUC +7.91%p** (`AUROC 0.8393→0.9428`) |
| **`channel_contradiction`** (이진 반전·모순 계열 전부 제외) | 0.9356 (`0.8023`) | **0.9852 (`0.9471`)** | **PR-AUC +14.48%p** (`Best-F1 0.7276→0.8826`) |
| **`prolonged_freeze`** (정지·부동 계열 전부 제외) | 0.9986 (`0.9920`) | **0.9996 (`0.9985`)** | `Best-F1 0.9762→0.9869` |
| **`spike_burst`** (급격한 스파이크 계열 전부 제외) | **0.9998 (`0.9997`)** | 0.9992 (`0.9956`) | 양 모델 모두 ~1.00 포화 |

---

## 5. 6단계 점진적 Ablation & 산출물 목록

### Validation Ablation 요약 (`ablation_v1_to_v2.csv`)
1. `Step 1 (v1 Base)`: In-Dist VUS `0.9960` / OOD VUS `0.9854` / Top-1 Hit `N/A`
2. `Step 2 (+ 60m Win & Delta)`: `0.9677` / `0.9631` *(긴 윈도우·BCE 단독으로 일시적 희소 양성 희석)*
3. `Step 3 (+ MultiScale 3L-96d)`: `0.9619` / `0.9516`
4. `Step 4 (+ Ch-Head & Focal Loss)`: **`0.9917` / `0.9793`** / Top-1 Hit **`82.0%`** *(Focal + 채널 헤드가 희소 양성 불균형 해소)*
5. `Step 5 (+ MIT Recon Branch)`: **`0.9989` / `0.9950`** / Top-1 Hit **`97.0%`**, OOD Top-3 **`75.5%`** *(비지도 MIT 복원이 OOD·원인 추적 극대화)*
6. `Step 6 (+ Tuned Dual-Fusion, cpw=0.25, rfw=0.30, α=0.85)`: **`0.9991` / `0.9952`** / Top-1 Hit **`97.5%`**, OOD Top-3 **`79.6%`**

### 생성된 Figure 5종 (`outputs/selfsup_v2/figures/`, 300 DPI)
1. [fig1_cv_indist_and_ood.png](figures/fig1_cv_indist_and_ood.png) — 5-Fold CV In-Dist vs Unseen OOD 비교 및 2D 일반화 분포
2. [fig2_pr_roc_indist_and_ood.png](figures/fig2_pr_roc_indist_and_ood.png) — Held-Out Test In-Dist / Unseen OOD PR & ROC 곡선
3. [fig3_scenario_heatmap_and_lofo.png](figures/fig3_scenario_heatmap_and_lofo.png) — 7대 시나리오 히트맵 및 4-Way LOFO Zero-Shot OOD 비교
4. [fig4_ablation_and_attribution.png](figures/fig4_ablation_and_attribution.png) — 6단계 Ablation 및 센서 채널 원인 추적 정확도 비교
5. [fig5_confusion_matrices_v2.png](figures/fig5_confusion_matrices_v2.png) — Held-Out Test 2×4 혼동 행렬 비교

### 단일 배포 번들 추론 사용 예시
```python
import torch
from src.data.model_input import load_patient_sequences, load_table
from src.models import MTSelfSupAD

det, scaler, meta = MTSelfSupAD.load_bundle(
    "outputs/selfsup_v2/mt_selfsup_ad_v2_final.pt",
    device=torch.device("cpu"),
)
tbl = load_table("patient_test_synthetic_anomalies.csv", track=meta["track"])
te_batch = load_patient_sequences(tbl, scaler, split="test", norm_mode=meta["norm_mode"])
scores, channel_z = det.score_sequences(te_batch.X, te_batch.mask, te_batch.deltas)
alerts = scores >= meta["val_p98_threshold"]
```
