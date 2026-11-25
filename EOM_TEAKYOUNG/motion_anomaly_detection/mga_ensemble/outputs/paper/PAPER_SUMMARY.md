# MGA-Ensemble: 환자 모니터링 다변량 시계열 이상탐지 논문 비교 실험 요약

본 문서는 비라벨(`risk_label = -1`, `label_mask = 0`) 다변량 환자 모니터링 시계열 데이터(`patient_model_dataset.csv`, 1,000명 × 180분 = 180,000행 × 145열)에서 **합성 이상(Synthetic Prior) 학습 누수 없는 순수 비지도 1위 모델 `Proposed (MGA-Ensemble)`**의 리팩토링·하이퍼파라미터 튜닝 결과, **5-Fold `GroupKFold` 교차검증**, **잠금 Held-Out Test 1회 최종 평가**, **6단계 Component Ablation**, 그리고 **기존 고전/딥러닝 베이스라인 6종 + Phase-1 베이스라인 대비 논문 비교 결과**를 정리한 보고서입니다.

---

## 1. 제안 모델 구조 및 핵심 리팩토링 (Phase-1 → Phase-2)

`Proposed (MGA-Ensemble)`는 **이질적 두 비지도 탐지기(`MaskedPCADetector` + `GRUDHybridAD`)**를 **Train-Only Tail-Preserving Z-Fusion + Causal EMA**로 결합한 인덕티브(Inductive) 프레임워크입니다.

1. **누수 없는 인덕티브 파이프라인 (`zero synthetic leakage`, `zero eval-batch rank leakage`)**
   - `SelfSupAD`(합성 이상 사전 기반 자기지도 모델)는 평가 벤치마크와의 순환성(circularity)을 배제하기 위해 앙상블에서 완전히 제외하고 순수 비지도 모델만 결합했습니다.
   - 평가 배치 전체에 의존하던 `rankdata`·`ECDF` 대신, 학습 분할(`train`) 정상 점수 분포의 중앙값과 상단 꼬리 스케일(`scale = max(q95 - med, std, 1e-4)`)을 고정 저장하여 단일 환자·단일 시퀀스 추론 시에도 **완전 동일한 점수를 보장(Inductive Guarantee)**합니다.
2. **Rare-Binary 폭주 및 결측 편향 해소 (`PerChannelRobustScorer`)**
   - `scale_quantile = 0.99`, `min_binary_scale = 0.4`, `max_weight = 0.15`, `max_z = 8.0`, `binary_scale_weight = 0.5` 교정을 적용했습니다.
   - Phase-1 스코어러에서 `posture_sitting` 희소 이진 변수가 정상 상위 5% 오경보의 **29.1%**를 독점하던 문제를 **11.2%**로 완화했고, 결측률 편향 `|Pearson r|`을 **0.0792 → 0.0179**(`-77%`)로 억제했습니다.
3. **GRU-D 벡터화 및 Tail-Preserving Z-Fusion + Causal EMA**
   - GRU-D 입력·감쇠율 준비 연산을 `T=180` 전 구간 벡터화하고(`11~15s/run`), 1-step 인과 예측(`forecast_weight=0.6`) + 전체 시퀀스 복원(`recon_weight=0.4`)을 결합한 `g1_1step_base`가 Stage 2 최적(`objective=0.5626`, `val_train_gap=-9.40%`, 과적합 없음)으로 선정되었습니다.
   - 상한 `[0, 1]` ECDF 포화 및 균일 박스 스무딩이 3분 스파이크 이상을 뭉개던 한계를 **비포화 Tail-Preserving Z-Fusion (`w_pca=0.8`) + Causal EMA (`alpha=0.8`)**로 해결했습니다.

### 최종 선정 하이퍼파라미터 (`outputs/paper/best_proposed_config.json`)

| 구성 요소 | 핵심 설정값 |
|---|---|
| 입력 트랙 / 정규화 | `track_b_gw16` (16개 피처), `hybrid_instance` (`min_obs=10` 폴백) |
| 결측 게이트웨이 정책 | `mask_poor_negative_gateway = True` (품질 `POOR` 구간의 음수 센티넬만 마스킹) |
| `MaskedPCAConfig` | `patch_len = 5`, `n_components = 0.85`, `max_components = 32`, `binary_scale_weight = 0.5` |
| `GRUDHybridConfig` (`g1_1step_base`) | `hidden_size = 64`, `cnn_channels = 32`, `dropout = 0.2`, `forecast_weight = 0.6`, `forecast5_weight = 0.0`, `recon_weight = 0.4`, `binary_weight = 0.4`, `epochs = 18`, `lr = 0.001` |
| `ProposedEnsembleConfig` | `w_pca = 0.8`, `ema_alpha = 0.8`, `scale_quantile = 0.99`, `min_binary_scale = 0.4`, `max_weight = 0.15`, `max_z = 8.0`, `use_semantic_groups = False` |

> 참고: Stage 2 다중 지평(`g2_multi_bal`, `fw=0.35, fw5=0.35, rw=0.30`)은 `min_scenario_vus_pr = 0.2647`로 모순 이상 단독 방어력은 높았으나, 복합 목적함수(`objective=0.5626` vs `0.5599`)와 `MaskedPCA`와의 Tail-Z 상호보완성에서 `g1_1step_base`가 근소 우위를 차지해 최종 채택되었습니다.

---

## 2. Table 1: 5-Fold `GroupKFold` 교차검증 비교 (`850 Non-Test Patients`)

비테스트 850명(`train + validation`)에 대해 환자·그룹 단위가 절대 분할을 넘나들지 않도록 `groups = split_group_id`로 5-Fold `GroupKFold`를 수행하고, 각 Fold의 학습 분할(`680명`)만으로 스케일러·모델·캘리브레이터를 적합해 검증 분할(`170명`)을 평가한 **Mean ± SD** 결과입니다.

| Method | Norm | Time (s) | Combined VUS-PR | PR-AUC (AP) | AUROC | Best-F1 | Val-p95 Recall | Val-p95 F1 | Missingness `r` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stat Z-Score | `global` | 0.02±0.00 | 0.5565±0.0234 | 0.4199±0.0155 | 0.9075±0.0073 | 0.4537±0.0123 | 0.6370 | 0.4323±0.0134 | +0.0660±0.0132 |
| Isolation Forest | `global` | 0.60±0.01 | 0.4068±0.0423 | 0.2946±0.0311 | 0.8539±0.0131 | 0.3557±0.0369 | 0.4854 | 0.3472±0.0313 | -0.5356±0.0108 |
| One-Class SVM (RBF) | `global` | 0.62±0.02 | 0.6048±0.0294 | 0.4848±0.0138 | 0.8889±0.0089 | 0.5907±0.0178 | 0.7554 | 0.4930±0.0129 | -0.5540±0.0168 |
| Vanilla PCA | `global` | 0.03±0.00 | 0.6804±0.0334 | 0.5431±0.0355 | 0.8868±0.0121 | 0.5507±0.0328 | 0.6843 | 0.4550±0.0045 | +0.1028±0.0172 |
| LSTM-AE | `global` | 4.93±1.45 | 0.7381±0.0373 | 0.5964±0.0452 | 0.9483±0.0067 | 0.6019±0.0402 | 0.8230 | 0.5044±0.0147 | -0.1762±0.0274 |
| Transformer-AE | `global` | 5.54±0.43 | 0.8312±0.0229 | 0.7100±0.0229 | 0.9627±0.0036 | 0.6907±0.0152 | 0.8374 | 0.5109±0.0066 | -0.0487±0.0085 |
| Tuned Masked PCA | `hybrid` | 0.25±0.01 | 0.9278±0.0164 | 0.8177±0.0224 | 0.9563±0.0109 | 0.7760±0.0314 | 0.9094 | 0.5330±0.0119 | -0.0172±0.0095 |
| Tuned GRU-D Hybrid | `hybrid` | 11.56±0.31 | 0.6244±0.0190 | 0.5488±0.0112 | 0.9435±0.0029 | 0.6395±0.0112 | 0.8324 | 0.5168±0.0055 | -0.1384±0.0116 |
| **Proposed (MGA-Ensemble)** | `hybrid` | 12.10±0.39 | **0.9316±0.0126** | **0.8369±0.0165** | **0.9814±0.0054** | **0.7828±0.0252** | **0.9455** | **0.5397±0.0091** | -0.0244±0.0089 |

- **최고 성능·최저 분산 동시 달성**: `Proposed (MGA-Ensemble)`는 6종의 기존 고전/딥러닝 베이스라인뿐 아니라 단독 `Tuned Masked PCA` 대비해서도 5-Fold 평균 **Combined VUS-PR (+0.0038), PR-AUC (+0.0192), AUROC (+0.0251), Val-p95 Recall (+3.61%p), Val-p95 F1 (+0.0067)**에서 일관되게 앞섰으며 Fold 간 표준편차도 가장 작습니다(`±0.0126`).

---

## 3. Table 2: 잠금 Held-Out Test Set 1회 최종 평가 (`150 Unseen Patients`, `seed=9999`)

튜닝 단계에서 단 한 번도 열람하지 않은 `split == "test"`(150명, 27,000 타임스텝)에 대해, **clean `validation` 95번째 백분위수 임계치(`Val-p95`)**를 테스트 누수 없이 그대로 적용한 최종 벤치마크입니다.

| Method | Combined VUS-PR | PR-AUC | AUROC | Best-F1 | Val-p95 Recall | Val-p95 FPR | Val-p95 F1 | `miss_r` | Spike | Freeze | Contradict | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stat Z-Score | 0.5344 | 0.4031 | 0.9083 | 0.4411 | 0.6611 | 0.0518 | 0.4316 | +0.0467 | 0.9299 | 0.4104 | 0.6910 | 0.2099 |
| Isolation Forest | 0.3315 | 0.2445 | 0.8513 | 0.3317 | 0.4563 | 0.0494 | 0.3268 | -0.5362 | 0.8631 | 0.3430 | 0.1036 | 0.1525 |
| One-Class SVM (RBF) | 0.4674 | 0.4069 | 0.8936 | 0.5621 | 0.7557 | 0.0490 | 0.4904 | -0.5323 | 0.7044 | 0.4621 | 0.4976 | 0.3063 |
| Vanilla PCA | 0.7068 | 0.5690 | 0.8857 | 0.5826 | 0.6757 | 0.0430 | 0.4760 | +0.1016 | 0.9109 | 0.8586 | 0.0829 | 0.6502 |
| LSTM-AE | 0.7689 | 0.6416 | 0.9582 | 0.6404 | 0.8669 | 0.0553 | 0.5153 | -0.1996 | **0.9996** | 0.7142 | 0.3229 | 0.8419 |
| Transformer-AE | 0.8024 | 0.6777 | 0.9606 | 0.6703 | 0.8399 | 0.0600 | 0.4851 | -0.0499 | 0.9980 | 0.7806 | 0.6561 | 0.7168 |
| Phase-1 Baseline | 0.9332 | 0.8210 | 0.9711 | 0.7704 | 0.8909 | 0.0570 | 0.5189 | -0.1153 | **0.9999** | **0.9877** | 0.7971 | 0.8234 |
| Tuned Masked PCA | **0.9364** | 0.8211 | 0.9564 | **0.7892** | 0.9272 | 0.0609 | 0.5186 | -0.0155 | 0.9976 | 0.9680 | 0.7983 | **0.8750** |
| Tuned GRU-D Hybrid | 0.5905 | 0.5165 | 0.9427 | 0.6396 | 0.8389 | 0.0565 | 0.4983 | -0.1669 | 0.8269 | 0.7117 | 0.1694 | 0.4780 |
| **Proposed (MGA-Ensemble)** | **0.9364** | **0.8367** | **0.9835** | 0.7791 | **0.9719** | 0.0641 | **0.5245** | -0.0310 | 0.9962 | 0.9760 | **0.8200** | 0.8733 |

### Held-Out Test 혼동 행렬 요약 (`27,000` 타임스텝 = 정상 `26,038` / 이상 `962`)

| Model | Policy | TN | FP | FN | TP | Precision | Recall | FPR | F1 | Balanced Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | `val_p95` | 24,752 | 1,286 | 523 | 439 | 0.2545 | 0.4563 | 0.0494 | 0.3268 | 0.7035 |
| LSTM-AE | `val_p95` | 24,597 | 1,441 | 128 | 834 | 0.3666 | 0.8669 | 0.0553 | 0.5153 | 0.9058 |
| Transformer-AE | `val_p95` | 24,477 | 1,561 | 154 | 808 | 0.3411 | 0.8399 | 0.0600 | 0.4851 | 0.8900 |
| Phase-1 Baseline | `val_p95` | 24,554 | 1,484 | 105 | 857 | 0.3661 | 0.8909 | 0.0570 | 0.5189 | 0.9169 |
| Tuned Masked PCA | `val_p95` | 24,452 | 1,586 | 70 | 892 | 0.3600 | 0.9272 | 0.0609 | 0.5186 | 0.9332 |
| **Proposed (MGA-Ensemble)** | `val_p95` | 24,370 | 1,668 | **27** | **935** | 0.3592 | **0.9719** | 0.0641 | **0.5245** | **0.9539** |
| **Proposed (MGA-Ensemble)** | `best_f1` | 25,914 | **124** | 269 | 693 | **0.8482** | 0.7204 | **0.0048** | 0.7791 | 0.8578 |

- 임상 무라벨 운영 임계치(`val_p95`)에서 `Proposed (MGA-Ensemble)`는 **962개 이상 시점 중 935개(97.19%)를 포착하고 미탐(FN)을 27건**으로 억제했습니다(`Phase-1` 105건, `Transformer-AE` 154건, `LSTM-AE` 128건 대비 대폭 감소). `best_f1` 기준에서는 **정밀도 84.82%, 오경보율(FPR) 0.48%(124/26,038)**를 달성합니다.

---

## 4. 6-Step Component Ablation 요약 (`Track B Validation`)

| Step | Variant | VUS-PR | Min-Scenario VUS-PR | PR-AUC | AUROC | Val-p95 F1 | Val-p95 Recall | Max Binary Share | `miss_r` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `Vanilla PCA (Global)` | 0.6404 | 0.0892 | 0.5060 | 0.8756 | 0.4441 | 0.6583 | 0.0% | +0.0842 |
| 2 | `+ Hybrid Patient Norm` | 0.7879 | 0.1051 | 0.6811 | 0.8916 | 0.4613 | 0.6933 | 0.0% | +0.0993 |
| 3 | `+ Masked Context Patch` | 0.9237 | 0.8048 | 0.7968 | 0.9514 | 0.5288 | 0.8851 | 29.1% (`posture_sitting`) | -0.0792 |
| 4 | `+ Group-Calibrated Scorer`* | 0.9301 | 0.8688 | 0.8104 | 0.9519 | 0.5296 | 0.9021 | 10.2% (`immobility_raw`) | -0.0089 |
| 5 | `+ Multi-Horizon GRU-D`** | **0.9363** | 0.8470 | 0.8210 | 0.9735 | 0.5364 | 0.9171 | 12.1% (`gateway_c05`) | -0.0467 |
| 6 | `+ Causal EMA (alpha=0.8)` | 0.9359 | **0.8729** | **0.8330** | **0.9834** | **0.5454** | **0.9600** | 11.2% (`gateway_c05`) | -0.0179 |

> \* Step 4 차트 라벨은 `+ Group-Calibrated Scorer`로 표기되었으며, 실제 Stage 1 탐색에서는 `use_semantic_groups=False`와 함께 `scale_quantile=0.99`, `min_binary_scale=0.4`, `max_weight=0.15` 조합이 선택되어 채널별 상위 분위 교정 + 희소 이진 하한 + 단일 피처 가중치 상한이 성능 향상을 주도했습니다.
> \** Step 5에는 Stage 2 우승 모델인 `g1_1step_base`(1-step causal forecast `0.6` + full-sequence reconstruction `0.4`)가 사용되었습니다.

---

## 5. 논문용 Figure 및 산출물 목록

모든 Figure는 `outputs/paper/figures/`에 **300 DPI**로 저장되었습니다.

1. `fig1_overall_benchmark_comparison.png` — (a) 5-Fold GroupKFold 평균±표준편차 막대 비교(VUS-PR / PR-AUC / AUROC), (b) Held-Out Test VUS-PR 대 학습 시간 Pareto 트레이드오프.
2. `fig2_pr_roc_curves.png` — Held-Out Test Precision-Recall Curve 및 ROC Curve (10개 모델 전체 비교).
3. `fig3_scenario_and_operating_point.png` — (a) 4대 이상 시나리오(Spike / Freeze / Contradiction / Drift) VUS-PR 히트맵, (b) 무라벨 `Val-p95` 운영 임계치 기준 FPR(%) vs Recall(%) 트레이드오프.
4. `fig4_ablation_and_calibration.png` — (a) 6단계 Component Ablation (VUS-PR / PR-AUC / AUROC), (b) Phase-1 스코어러 대비 희소 이진 FP 지배율(29.1% → 11.2%)·결측 편향(7.9% → 1.8%)·최소 시나리오 VUS-PR(80.5% → 87.3%) 개선 감사.
5. `fig5_confusion_matrices_paper.png` — Held-Out Test 2×4 혼동 행렬(`Best-F1` vs `Val-p95 Threshold`: `Isolation Forest`, `LSTM-AE`, `Transformer-AE`, `Proposed (MGA-Ensemble)`).

---

## 6. 한계점 및 해석 유의사항

1. **실제 임상 라벨 부재 (`risk_label = -1` 미라벨 데이터셋)**: 본 데이터셋의 `risk_label`과 `label_mask`가 전 행에서 미라벨(`-1` / `0`)이므로, 본 보고서의 모든 정량 성능(VUS-PR, PR-AUC, AUROC, F1, Recall, FPR)은 실제 EHR 악화/사망 이벤트가 아닌 **마스크 보존 4종 합성 이상 벤치마크**에 대한 탐지 능력입니다. 향후 실제 임상 라벨 확보 시 `Val-p95` 운영점 검증이 추가로 필요합니다.
2. **Track A vs Track B 격차**: 13개 핵심 바이탈만 사용하는 Track A 검증에서는 `Proposed (MGA-Ensemble)`가 `combined_vus_pr = 0.7414`, `channel_contradiction_vus_pr = 0.4347`를 기록해, 환경·게이트웨이 채널을 포함한 Track B(`combined_vus_pr = 0.9359`)의 다중 센서 문맥 신호가 모순 이상 탐지에 중요함을 시사합니다.
3. **정책 민감도**: `mask_all_poor_gateway = True`로 `POOR` 품질 구간의 정상 값까지 모두 마스킹하면 검증 `combined_vus_pr`가 `0.9359 → 0.8445`로 하락하므로, 음수 센티넬만 마스킹하는 기본 정책(`mask_poor_negative_gateway = True`) 유지가 권장됩니다.
