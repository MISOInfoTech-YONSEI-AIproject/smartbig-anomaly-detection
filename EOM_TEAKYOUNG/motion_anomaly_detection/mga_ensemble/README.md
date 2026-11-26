# MGA-Ensemble · 비라벨 환자 모니터링 시계열 이상탐지

Masked PCA와 GRU-D를 결합한 별도 대안 모델 실험입니다. **원본은 `risk_label=-1`, `label_mask=0`이며, 아래 수치는 4종 합성 이상 벤치마크 결과입니다. 실제 낙상·욕창 등 임상 위험 탐지 성능으로 해석하지 않습니다.**

이 결과는 기존 LOF 실험 및 팀 공유 구간 평가와 평가 단위·변형 방식이 다릅니다. 팀 공통 평가나 LOF 대비 우월성을 입증한 결과로 합치지 않습니다.

## 먼저 볼 자료

- [실험 요약: Table 1·Table 2·혼동행렬·Ablation·한계](outputs/paper/PAPER_SUMMARY.md)
- [전체 파이프라인 설명](EASY_FLOW_GUIDE.md)
- [최종 하이퍼파라미터](outputs/paper/best_proposed_config.json)
- **[문서 해석·코드 검토 유의사항](docs/INTERPRETATION.md)**
- [원본 공유 Colab](https://colab.research.google.com/drive/1RQSOy5WIyvDQ_9y-DU7tWESUE_FPQdtH?usp=sharing)
- [GitHub 실행 노트북](colab_run_all.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/MISOInfoTech-YONSEI-AIproject/smartbig-anomaly-detection/blob/main/EOM_TEAKYOUNG/motion_anomaly_detection/mga_ensemble/colab_run_all.ipynb)

## 데이터·모델·평가

| 항목 | 문서의 조건 |
|---|---|
| 통합 데이터 | 환자 1,000명 × 180시점, 180,000행 × 145열 |
| 입력 | 핵심 13개 + 게이트웨이 3개, 총 16개 변수와 관측 마스크 |
| 학습·검증·Test | 환자 700명·150명·150명 |
| CV | 비테스트 850명의 5-Fold GroupKFold |
| Test 채점 단위 | 27,000개 시점 |
| 합성 이상 | spike burst, prolonged freeze, channel contradiction, contextual drift |
| 최종 결합 | PCA 0.8 + GRU-D 0.2, EMA alpha 0.8 |
| GRU-D 손실 | 1-step 예측 0.6 + 재구성 0.4, 5-step 예측 가중치 0 |

모델 파라미터는 원본 Train으로 학습합니다. 검증 합성 정답은 설정 선택에 사용하므로, 합성 정답을 전체 과정에서 전혀 사용하지 않았다는 의미는 아닙니다. Train 원본도 임상적으로 정상이라고 확인된 자료는 아닙니다.

## 저장된 핵심 결과

아래 수치는 함께 올린 원본 문서·CSV의 실행본을 기준으로 합니다. 다른 실행 ZIP이나 이후 공유 표본 재평가 수치와 섞지 않습니다.

| 평가 | VUS-PR | AP | AUROC | F1 |
|---|---:|---:|---:|---:|
| 5-Fold CV (평균±SD) | 0.9316±0.0126 | 0.8369±0.0165 | 0.9814±0.0054 | P95 기준 0.5397±0.0091 |
| Held-Out Test | 0.9364 | 0.8367 | 0.9835 | **검증 P95 기준 0.5245** |

Test의 P95 기준 혼동행렬은 TN 24,370 / FP 1,668 / FN 27 / TP 935입니다. 정밀도 0.3592, 재현율 0.9719, 미변형 시점 경보 비율 0.0641입니다.

**Best-F1 0.7791은 Test 정답으로 임계값을 탐색한 참고 최적점**입니다. 검증에서 고정한 임계값의 Test F1과 구분합니다. ±SD는 신뢰구간이 아닙니다.

## 그림

![5-Fold 성능과 학습시간 비교](outputs/paper/figures/fig1_overall_benchmark_comparison.png)

![Held-Out Test PR·ROC](outputs/paper/figures/fig2_pr_roc_curves.png)

![합성 유형별 성능과 P95 경보 기준](outputs/paper/figures/fig3_scenario_and_operating_point.png)

![Validation 6단계 Ablation과 점수 보정](outputs/paper/figures/fig4_ablation_and_calibration.png)

![Test Best-F1 참고점과 Validation P95 혼동행렬](outputs/paper/figures/fig5_confusion_matrices_paper.png)

## 재실행

Colab에서는 위 노트북을 열고 별도로 보관한 CSV를 `/content/patient_model_dataset.csv`에 준비합니다. 저장소에는 원본 환자 CSV·개별 점수·모델 가중치·전체 결과 ZIP을 포함하지 않습니다.

로컬에서는 이 폴더에서 실행하며 PyTorch가 설치된 Python 환경이 필요합니다.

```bash
python -m pip install -r requirements_colab.txt
# PATIENT_CSV_PATH 환경변수를 별도로 보관한 CSV 경로로 지정
python -m pytest -v tests/test_pipeline.py
python -u scripts/05_tune_proposed.py
python -u scripts/06_paper_benchmark_and_plots.py
```

`configs/default.py`는 `PATIENT_CSV_PATH` 또는 프로젝트의 `data/patient_model_dataset.csv`를 읽습니다. GitHub용 노트북은 원본의 ZIP 해제 준비 셀만 변경했고, 데이터·모델·평가 알고리즘은 유지했습니다. 공개 코드의 CSV 경로 기본값에서 개인 PC 절대경로를 제거했습니다. 실행 환경 차이로 숫자가 완전히 동일해진다고 보장하지 않습니다.

원래 단계별 사용법은 [원본 프로젝트 설명](docs/ORIGINAL_PROJECT_README.md)을 참조하세요. `outputs/paper/test_curves.npz`는 공개 패키지에서 제외했으므로 저장 곡선만 다시 그리는 `--replot_only`에는 별도 로컬 실행 산출물이 필요합니다.

## MT-SelfSup-AD v2 추가 실험

[MT v2 코드·Colab·보고서·그림·학습 번들](../mt_selfsup_ad_v2/README.md)을 별도 폴더에 정리했습니다. 합성 증강과 가림 복원을 사용하는 자기지도 Transformer 모델이며, 기존 MGA(PCA+GRU-D) 및 LOF 실험과 구분합니다. 성능은 합성 In-Dist·OOD 벤치마크 기준으로 실제 임상 위험 성능이 아닙니다.
