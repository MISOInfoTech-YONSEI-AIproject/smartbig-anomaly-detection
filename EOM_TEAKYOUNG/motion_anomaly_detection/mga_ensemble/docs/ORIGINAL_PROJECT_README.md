# 환자 모니터링 시계열 이상탐지 베이스라인 파이프라인

`모델 입력용 통합 CSV v3` 명세(`patient_model_dataset.csv`, 180,000행 × 145열, 1,000명 × 180분, `risk_label=-1` 미라벨 상태)를 입력부터 검증·전처리·모델 학습·무라벨 대리 평가·임상 검토 후보 추출까지 그대로 재현하는 PyTorch + scikit-learn 파이프라인입니다.

## 디렉터리 구조

```text
산학final/
├── configs/
│   └── default.py                 # 트랙/정규화/모델 하이퍼파라미터 Dataclass 설정
├── src/
│   ├── utils.py                   # 시드 고정, 디바이스 선택, 한글 폰트 설정, JSON I/O
│   ├── data/
│   │   ├── model_input.py         # v3 로더, train 전용 스케일러, [N,30,F] 윈도 & 스티칭
│   │   └── synthetic_anomalies.py # 마스크 보존 4종 합성 이상 벤치마크 & 자기지도 증강
│   ├── models/
│   │   ├── losses.py              # 혼합형(Huber+BCE) 마스크드 손실 & Robust 채널 점수화
│   │   ├── masked_pca.py          # Baseline 1: Masked Context-Patch PCA
│   │   ├── saits_ad.py            # Candidate 2: SAITS DMSA Masked Transformer
│   │   ├── grud_hybrid.py         # Candidate 3: GRU-D + Causal CNN 예측/복원 하이브리드
│   │   ├── selfsup_ad.py          # Candidate 4: CutAddPaste/AnomalyBERT 자기지도 탐지기
│   │   ├── basic_baselines.py     # 논문 비교용 기본 모델 6종 (Z-Score, IF, OCSVM, PCA, LSTM/Trans-AE)
│   │   └── proposed_ensemble.py   # 제안 1위 모델: Tuned MGA-Ensemble (Tail-Z Fusion + Causal EMA)
│   └── eval/
│       ├── metrics.py             # 비보정 AUROC/PR-AUC/F1, TSB-AD VUS-PR, 혼동 행렬 요약
│       └── diagnostics.py         # 참고 신호 Lift 감사, 시각화 4종, 임상 검토 후보 시트 추출
├── scripts/
│   ├── 01_verify_and_eda.py       # 1단계: 데이터 무결성 검증 & EDA
│   ├── 02_run_experiments.py      # 2단계: 2트랙 × 2정규화 × 4모델 학습 및 검증 평가
│   ├── 03_report_and_candidates.py# 3단계: 비교 리포트·타임라인 차트 & Top-50 검토 후보 생성
│   ├── 04_confusion_matrices.py   # 4단계: 저장된 체크포인트 기반 혼동 행렬 계산 & 시각화
│   ├── 05_tune_proposed.py        # 5단계: Proposed(MGA-Ensemble) 3단계 튜닝 & 6단계 Ablation
│   └── 06_paper_benchmark_and_plots.py # 6단계: 5-Fold GroupKFold CV + Locked Test + 논문 Figure 5종 생성
├── tests/
│   └── test_pipeline.py           # 누수 방지·마스크 그래디언트·모델 단위/통합 테스트
├── outputs/                       # 생성 결과물 (CSV, JSON, PNG, 체크포인트, paper/)
├── colab_run_all.ipynb            # Google Colab 통합 실행 노트북 (단계별 맥락 설명 포함)
├── requirements_colab.txt         # Google Colab용 패키지 의존성 목록
└── EASY_FLOW_GUIDE.md             # 초보자용 전체 데이터·모델·평가 흐름 가이드
```

## Google Colab 실행

* [colab_run_all.ipynb](../colab_run_all.ipynb)를 Colab에서 열고 `mga_ensemble_colab.zip`을 업로드한 뒤 셀을 순서대로 실행하면 전체 실험과 논문 Figure 5종이 자동 재현됩니다.
* 전체 구조가 처음이라면 [EASY_FLOW_GUIDE.md](../EASY_FLOW_GUIDE.md)부터 읽어보세요.

## 재현 실행 순서

```powershell
# 0. 테스트 실행 (단위 + 실제 CSV 불변조건 검증)
.venv\Scripts\pytest.exe -v tests\test_pipeline.py

# 1. 데이터 무결성 검증 및 EDA 차트 생성
.venv\Scripts\python.exe scripts\01_verify_and_eda.py

# 2. 전체 실험 실행 (Track A/B × global/hybrid_instance × 4종 모델, test 분할 미접촉)
.venv\Scripts\python.exe scripts\02_run_experiments.py

# 3. 비교 차트·참고신호 교차검증·임상 검토 후보 50건 추출
.venv\Scripts\python.exe scripts\03_report_and_candidates.py

# 4. 저장된 체크포인트 기반 혼동 행렬 계산 & 시각화
.venv\Scripts\python.exe scripts\04_confusion_matrices.py

# 5. Proposed (MGA-Ensemble) 3단계 하이퍼파라미터 튜닝 & 6단계 Ablation (outputs/paper/)
.venv\Scripts\python.exe -u scripts\05_tune_proposed.py

# 6. 5-Fold GroupKFold CV + 잠금 Held-Out Test 1회 평가 + 300-DPI 논문 Figure 5종 생성
.venv\Scripts\python.exe -u scripts\06_paper_benchmark_and_plots.py
# (저장된 CSV/NPZ 기반 Figure만 1~2초 내 재생성할 경우)
.venv\Scripts\python.exe -u scripts\06_paper_benchmark_and_plots.py --replot_only
```

## 다음 단계(하이퍼파라미터 튜닝) 진입점

* `configs/default.py`의 `SAITSConfig`, `GRUDHybridConfig`, `SelfSupConfig`, `MaskedPCAConfig` 값을 조정하거나,
* `scripts/02_run_experiments.py --tracks track_b_gw16 --norm_modes hybrid_instance --models saits_ad grud_hybrid --epochs 30` 형태로 특정 조합만 빠르게 반복 실험할 수 있습니다.
* `split == 'test'`(150명)는 모든 튜닝과 임상 라벨 검증이 끝난 최종 평가 단계까지 손대지 않도록 분리되어 있습니다.
