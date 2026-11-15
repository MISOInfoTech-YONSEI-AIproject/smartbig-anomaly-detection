"""Render completed numeric results without retraining or choosing settings on Test."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
NAMES={"lof":"LOF","isolation_forest":"Isolation Forest","pca":"PCA","usad":"USAD","saits":"SAITS"}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--results",type=Path,default=ROOT/"results")
    args=parser.parse_args();r=args.results
    completion=json.loads((r/"completion.json").read_text(encoding="utf-8"))
    if not completion["completed"]:raise ValueError("Comparison is not complete")
    selection=json.loads((r/"selection.json").read_text(encoding="utf-8"))
    protocol=json.loads((r/"protocol.json").read_text(encoding="utf-8"))
    bootstrap=json.loads((r/"paired_bootstrap.json").read_text(encoding="utf-8"))
    summary=pd.read_csv(r/"validation_summary.csv");test=pd.read_csv(r/"test_results.csv").set_index("model")
    types=pd.read_csv(r/"test_types.csv");unseen=pd.read_csv(r/"unseen_oscillation_results.csv").set_index("model")
    lof_types=types[types.model.eq("lof")].set_index("type")
    pca_types=types[types.model.eq("pca")].set_index("type")
    figures=ROOT/"figures";figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    pos=np.arange(5);labels=[NAMES[m] for m in summary.model]
    axes[0].bar(pos,summary.average_precision_mean,yerr=summary.average_precision_std,capsize=4)
    axes[0].set_xticks(pos,labels,rotation=20,ha="right");axes[0].set_ylim(0,1)
    axes[0].set_ylabel("Validation AP (higher is better)")
    axes[0].set_title("Configuration selection on development Validation")
    axes[1].bar(pos,summary.f1_mean,color="#ff7f0e")
    axes[1].set_xticks(pos,labels,rotation=20,ha="right");axes[1].set_ylim(0,1)
    axes[1].set_ylabel("Validation F1 at per-run threshold")
    axes[1].set_title("Threshold fitted on the same Validation")
    fig.suptitle("865 reference + 865 injected windows | SD across seeds; LOF/PCA deterministic single fit")
    fig.tight_layout();fig.savefig(figures/"validation_comparison.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    ordered=test.loc[summary.model]
    axes[0].bar(pos,ordered.average_precision,color="#2ca02c")
    axes[0].set_ylabel("Secondary Test AP");axes[0].set_title("Settings and seed locked before scoring")
    axes[1].bar(pos-.18,ordered.reference_alert_rate,width=.36,label="Reference alert rate")
    axes[1].bar(pos+.18,ordered.injected_recall,width=.36,label="Injected recall");axes[1].legend()
    axes[1].set_ylabel("Fraction");axes[1].set_title("Thresholds retained from Validation")
    for ax in axes:ax.set_xticks(pos,labels,rotation=20,ha="right");ax.set_ylim(0,1)
    fig.suptitle("877 reference + 877 injected windows | reused source Test; no Test-based reselection")
    fig.tight_layout();fig.savefig(figures/"test_comparison.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5))
    kinds=["spike","level_shift","stuck"]
    for j,kind in enumerate(kinds):
        values=types[types.type.eq(kind)].set_index("model").loc[summary.model,"injected_recall"]
        ax.bar(pos+(j-1)*.25,values,width=.25,label=kind)
    ax.set_xticks(pos,labels,rotation=20,ha="right");ax.set_ylim(0,1);ax.set_ylabel("Injected recall")
    ax.set_title("Secondary Test type recall at frozen thresholds");ax.legend(loc="upper left",bbox_to_anchor=(1.01,1.0))
    fig.tight_layout();fig.savefig(figures/"type_recall.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for row in selection["fixed_seed_rows"]:
        if row["model"] not in ["saits","usad"]:continue
        for seed in protocol["seeds"]:
            tag=f"{row['model']}_{str(row['setting']).replace('.','p')}_{seed}"
            history_path=r/"models"/tag/"history.csv"
            if not history_path.exists(): history_path=r/"learning_history"/(tag+".csv")
            h=pd.read_csv(history_path)
            if row["model"]=="saits":
                axes[0].plot(h.epoch,h.train_masked_mse,label=str(seed))
                axes[1].plot(h.epoch,h.original_validation_motion_mse,label=str(seed))
            else:
                axes[2].plot(h.epoch,h.train_objective1,label=f"AE1 {seed}")
                axes[2].plot(h.epoch,h.train_objective2,linestyle="--",label=f"AE2 {seed}")
    axes[0].set_title("SAITS observed masked training MSE")
    axes[1].set_title("SAITS original Validation motion MSE")
    axes[2].set_title("USAD training objectives (can be negative)")
    for ax in axes:ax.set_xlabel("Epoch");ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle("Selected configuration, all three seeds | loss scales differ; not a performance ranking")
    fig.tight_layout();fig.savefig(figures/"learning_curves.png",dpi=170);plt.close(fig)
    winner=selection["development_winner"]
    lines=["# 움직임 이상 구간 탐지 모델 5종 비교","",
           f"검증 AP가 가장 높은 모델은 **{NAMES[winner]}**다. 동일한 원본 Train으로 학습하고 동일한 합성 변형 Validation에서 설정을 선택했다. 이 결과는 실제 환자 위험 탐지 성능이 아니다.","",
           "## 자료와 과제","",
           "- 입력: 공통 전처리의 Train 4,106개·Validation 865개·Test 877개, 구간당 30시점×13변수 및 관측 마스크.",
           "- 과제: 원본 구간과 사전에 정의한 변형 구간을 이상 점수로 구별하는 기술 평가.",
           "- 학습: 원본 Train만 사용. 원본을 확정 정상이라고 단정하지 않았고, 합성 변형을 Train에 넣지 않았다.",
           "- 변형: 스파이크 1시점, 8~12시점의 값 이동, 8~12시점의 고정값 유지. 실제 위험을 재현했다는 근거는 없다.",
           "- 위험 라벨: 원본의 미확정 상태 유지. 위험 정밀도·재현율·F1·오탐률·미탐률은 미평가다.",
           "- 점수는 30시점 구간을 검토하는 용도다. 시점별 즉시 위험 판정이나 미래 예측으로 학습하지 않았다.","",
           "## 모델과 입력","",
           "| 모델 | 공개 구현과 이번 활용 | 결측 처리 |","|---|---|---|",
           "| LOF | scikit-learn, `novelty=True`; 움직임 특징 6개 | 유효값·유효 인접 쌍으로 요약, Train 기준 변환 |",
           "| Isolation Forest | scikit-learn; 동일한 특징 6개 | LOF와 같은 특징·변환 기준 |",
           "| PCA | scikit-learn; 동일한 특징 6개의 복원 오차 | 같은 특징·변환 기준 |",
           "| USAD | 저자 공개 Encoder·Decoder 구조 유지, 원래 두 목적식에 관측 마스크 적용 | Train 최소·최대 변환과 중앙값 대체, 원래 결측은 손실·점수에서 제외 |",
           "| SAITS | PyPOTS 공개 구조, 관측값 가리기 복원 학습 | 마스크 직접 입력, 파생변수의 연결 위치도 가림 |","",
           "움직임 특징 6개는 평균·표준편차·최댓값·IQR·연속 절대 변화 평균·최대다. USAD는 완전한 수치 입력을 전제로 한 공개 구현을 결측 자료에 맞춰 연결한 실험이며, 원본 예제와 동일한 조건의 성능이라고 주장하지 않는다.","",
           "USAD 점수는 원래 관측된 움직임의 AE1 및 연쇄 복원 오차를 0.5씩 합친 값이다. SAITS 점수는 5시점 블록을 하나씩 가려 6회 복원한 관측 움직임 MSE다. 두 모델의 목적식·점수·입력 표현이 다르므로 모델과 입력 처리 방법을 함께 비교한 결과다. [후보별 선정 이유와 코드 검토](docs/model_review.md)","",
           "## 비교 조건","",
           "- LOF 이웃 수 20/50, IF 표본 수 128/256과 트리 300개, PCA 설명분산 0.8/0.95.",
           "- USAD 잠재 차원 16/32, SAITS 내부 차원 16/32. 딥러닝 최대 20 epoch·patience 5·batch 128·학습률 0.001·CPU 4스레드.",
           "- IF·USAD·SAITS는 초기값 20261110·20261111·20261112로 각각 학습. LOF·full-SVD PCA는 결정적 계산 1회.",
           "- 딥러닝 저장 시점은 변형 없는 Validation 움직임 복원 오차로 선택. 설정과 모델은 평균 Validation AP로 선택.",
           "- 경보 기준은 Validation에서 대조 구간 경보 비율과 변형 미검출 비율의 최대값을 최소화하도록 선택.",
           "- 모든 모델의 설정·첫 초기값·경보 기준과 선택 모델를 고정한 뒤 Test 변형을 만들었다. Test 결과로 다시 선택하지 않았다.",
           "- Validation은 이전 탐색에서도 사용한 개발 자료다. Test 역시 과거 사용 이력이 있어 독립 최종 평가로 제시하지 않는다.","",
           "## 개발 검증 결과","",
           "![개발 검증 비교](figures/validation_comparison.png)","",
           "| 후보 | 선택 설정 | 실행 수 | Validation AP | Validation F1 평균 | 대조 구간 경보 비율 평균 |",
           "|---|---:|---:|---:|---:|---:|"]
    for _,row in summary.iterrows():
        ap=f"{row.average_precision_mean:.4f}"+(f" ± {row.average_precision_std:.4f}" if row.runs>1 else "")
        lines.append(f"| {NAMES[row.model]} | {row.setting:g} | {int(row.runs)} | {ap} | {row.f1_mean:.4f} | {row.reference_alert_rate_mean:.2%} |")
    lines += ["","±는 초기값 간 표준편차(ddof=0)이며 신뢰구간이나 교차검증 변동이 아니다. AP가 클수록 이번 변형 구분 순위가 좋다. F1은 같은 Validation에서 정한 경보 기준의 개발 성능이다.","",
              "## 고정 설정의 Test 보조 확인","","![Test 비교](figures/test_comparison.png)","",
              "| 모델 | AP | F1 | 변형 검출률 | 대조 구간 경보 비율 |","|---|---:|---:|---:|---:|"]
    for model in summary.model:
        row=test.loc[model]
        lines.append(f"| {NAMES[model]} | {row.average_precision:.4f} | {row.f1:.4f} | {row.injected_recall:.2%} | {row.reference_alert_rate:.2%} |")
    lines += ["","Test 표는 각 모델의 고정된 첫 초기값 저장본에 대한 결과다. 위험 정답이 없으므로 대조 구간 경보 비율을 실제 환자 오탐률로 부르지 않는다.","",
              "![유형별 검출률](figures/type_recall.png)","",
              "원본 대조 구간과 변형 구간은 같은 출처에서 만들어졌고 결측 마스크가 동일하다. 유형별 검출률은 각 변형의 검출 비율이며 실제 사건 유형별 민감도가 아니다.","",
              f"LOF의 이번 Test 스파이크 검출률은 {lof_types.loc['spike','injected_recall']:.2%}, 값 이동은 {lof_types.loc['level_shift','injected_recall']:.2%}, 고정값 유지는 {lof_types.loc['stuck','injected_recall']:.2%}였다. 전체 AP가 가장 높아도 짧은 스파이크는 상당수 놓쳤다. PCA의 값 이동 검출률은 {pca_types.loc['level_shift','injected_recall']:.2%}였다.","",
              "## 결과 차이와 범위","",
              f"선택 모델 {NAMES[bootstrap['winner']]}와 차순위 모델 {NAMES[bootstrap['runner_up']]}의 고정 초기값 저장본을 환자 단위로 짝지어 1,000회 재추출했다.","",
              "| 자료 | AP 차이 | 탐색적 95% 구간 |","|---|---:|---|" ]
    for key,label in [("validation","Validation"),("test_secondary","Test 보조")]:
        b=bootstrap[key];lo,hi=b["exploratory_95_interval"]
        lines.append(f"| {label} | {b['ap_difference']:+.4f} | {lo:+.4f} ~ {hi:+.4f} |")
    lines += ["","위 구간은 반복 사용한 개발 자료의 설정 선택 편향이나 모든 초기값 불확실성을 제거하지 않는다. 0을 포함하면 해당 자료에서 두 저장본의 차이가 분명하다고 주장하지 않는다.","",
              "선정에 쓰지 않은 진동 변형도 같은 경보 기준으로 확인했다.","",
              "| 모델 | 진동 AP | 진동 검출률 |","|---|---:|---:|"]
    for model in summary.model:
        row=unseen.loc[model];lines.append(f"| {NAMES[model]} | {row.average_precision:.4f} | {row.injected_recall:.2%} |")
    lines += ["","진동에서는 PCA가 AP·검출률 모두 LOF보다 높았다. 따라서 LOF를 선택하고 PCA를 추가 비교 모델로 남겼다. 이 추가 점검으로 설정을 다시 선택하지 않았다. 정의한 변형·입력·제한된 탐색의 결과이며 보편적 최적 모델 또는 실제 위험 탐지 모델을 확정한 결과가 아니다.","",
              "## 학습 그래프","","![학습 곡선](figures/learning_curves.png)","",
              "선택 설정의 초기값별 학습 기록이다. SAITS는 관측값을 가린 복원 MSE이고, USAD의 두 번째 목적식은 음수가 될 수 있는 적대적 목적식이다. 손실 크기를 모델 간 성능 순위로 비교하지 않는다. 통계 모델에는 epoch 학습 곡선이 없어 별도 학습 곡선을 만들지 않았다.","",
              "이번 USAD 설정에서는 초기 epoch 이후 원본 Validation 복원 오차가 나빠져 조기 종료됐고, 더 이른 저장본을 사용했다. 낮은 AP를 USAD 구조 전체의 한계로 단정하지 않으며, 이번 결측 처리·척도·학습 조건의 결과로 제한한다.","",
              "## 코드와 실행 검증","",
              f"- 모델 5종 소량 학습·저장·재로드 검사 통과. 전체 설정·초기값 조합 {completion['full_fit_count']}회 학습 완료.",
              "- 모든 전체 학습 저장본에서 재로드 결과 일치, 마스크 0 위치를 큰 숫자·NaN으로 바꿔도 점수 불변 확인.",
              "- 설치된 공개 구현 5개 소스 파일의 해시가 설치 패키지 RECORD와 일치. USAD는 공개 파일 스냅샷과 해시 보존.",
              "- 원본 ZIP 및 Train 배열의 보존 확인. 실제 위험 지표는 `clinical_metrics.json`의 null 상태 유지.",
              "- 결측·연결 파생값·손실 대상·공개 USAD 출력 형태에 대한 입력 검사 7개 통과. [검사](unit_test_results.json)","",
              "핵심 근거: [실험 조건](results/protocol.json), [공개 코드 검사](results/public_source_audit.json), [전체 실행 결과](results/validation_runs.csv), [검사 완료](results/completion.json), [짝지은 비교](results/paired_bootstrap.json).","",
              "저장된 검증 점수 22개·Test 점수 5개에서 지표를 재계산하고 5개 모델의 추론 명령도 확인했다. [최종 검사](results/final_verification.json). 관측량별 경보·검출률과 점수 관계는 [관측량별 결과](results/coverage_error_groups.csv), [관측량과 점수](results/coverage_score_associations.csv)에 별도 저장했으며 설정 변경에는 사용하지 않았다.","",
              "## 실행","",
              "Python 3.12의 검증된 환경에서 실행했다. Linux·Colab 환경의 실행 결과는 이번 검사에 포함하지 않았다.","",
              "```sh","python -m pip install -r requirements.txt",
              "python -m unittest discover -s tests -v",
              "python run_comparison.py --source-zip /path/to/smartbig-anomaly-detection-main.zip --output results_new",
              "python prepare_report.py --results results",
              "python inference.py --source-zip /path/to/smartbig-anomaly-detection-main.zip --model "+winner+" --window-index 0","```","",
              "추론의 `pattern_flag`는 합성 변형 Validation에서 정한 기준이며 환자의 정상·위험 판정이 아니다. 임상 위험 출력은 null이다. 경보 기준은 `selection.json`에서 읽는다. CSV에서 기준을 재사용할 경우 부동소수점 왕복 정밀도를 보존해야 경계 점수의 비교가 달라지지 않는다.","",
              "## 공개 구현","",
              "- [LOF](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.LocalOutlierFactor.html), [Isolation Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.IsolationForest.html), [PCA](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html)",
              "- [USAD 저자 공개 코드](https://github.com/manigalati/usad), [SAITS](https://github.com/WenjieDu/SAITS), [PyPOTS](https://github.com/WenjieDu/PyPOTS)","",
              "원본 관측 자료와 개별 점수는 공개 자료에 자동 포함하지 않는다. LOF 저장본은 Train 특징 벡터를 포함하므로 모델 파일·smoke 파일·개별 점수 폴더를 `.gitignore`에 지정했다. 기존 실험 결과는 보존했다.",""]
    relative_results=os.path.relpath(r.resolve(),ROOT).replace("\\","/")
    report="\n".join(lines).replace("](results/",f"]({relative_results}/")
    (ROOT/"README.md").write_text(report,encoding="utf-8")
    print("Saved README and four figures from completed results.")


if __name__=="__main__":main()
