import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


NAMES = {"knn":"kNN + 개인 기준선", "lof":"LOF", "ocsvm":"One-Class SVM", "pca":"PCA",
         "iforest":"Isolation Forest + 개인 기준선", "dif":"Deep Isolation Forest",
         "masked_mlp":"자기지도 MLP", "masked_conv":"자기지도 Conv1D", "rule":"기존 규칙"}
BLUE, ORANGE, GRAY = "#2563a6", "#d46b36", "#7b8794"


def run(analysis, output):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((x for x in ["AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"] if x in fonts), None)
    if font is None:
        raise RuntimeError("Korean font required for readable figures")
    plt.rcParams.update({"font.family":font, "axes.unicode_minus":False, "font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.dpi":160})
    output.mkdir(parents=True,exist_ok=True)
    bench = analysis / "benchmark_v2"
    def save(fig, name):
        fig.savefig(output / f"{name}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    audit = json.loads((analysis / "data_audit.json").read_text())
    fig, axes = plt.subplots(1,3,figsize=(14,3.4),layout="constrained")
    for ax, value, title, text in zip(axes,["1,000명", "5,848구간", "위험 정답 미연결"],
                                    ["관측", "입력", "목표"],
                                    ["환자별 1분 간격 180시점\n실제 경과 시간 179분", "학습 4,106 · 검증 865 · 평가 877\n환자·장비 그룹 분리", "기존 모델 입력의 라벨 -1\n위험별 성능과 변형 탐지 성능 구분"]):
        ax.axis("off")
        ax.text(.04,.85,title,color=GRAY,fontsize=13,transform=ax.transAxes)
        ax.text(.04,.52,value,color=BLUE,fontsize=25,fontweight="bold",transform=ax.transAxes)
        ax.text(.04,.14,text,color="#263645",fontsize=12,linespacing=1.8,transform=ax.transAxes)
    save(fig,"01_scope")
    temporal = pd.read_csv(analysis / "temporal_dependence_private.csv")
    fig, axes = plt.subplots(1,2,figsize=(12,4.1),layout="constrained")
    axes[0].hist(temporal.lag1,bins=np.linspace(-.35,.35,24),color=BLUE,alpha=.75,label="원래 순서")
    axes[0].hist(temporal.shuffled_lag1,bins=np.linspace(-.35,.35,24),color=ORANGE,alpha=.45,label="환자 내 순서 섞기")
    axes[0].axvline(0,color=GRAY,ls="--",lw=1)
    axes[0].set(xlabel="1분 간격 상관계수",ylabel="학습 환자 수",title="원래 순서와 섞은 순서")
    axes[0].legend(frameon=False)
    axes[1].boxplot([temporal.lag1,temporal.lag5,temporal.lag10],tick_labels=["1분","5분","10분"],showfliers=False)
    axes[1].axhline(0,color=GRAY,ls="--",lw=1)
    axes[1].set(ylabel="환자별 상관계수",title="시간 간격별 관계")
    fig.suptitle("시간 특성 | 학습 환자 700명 · 선형 상관의 탐색 결과",fontsize=15)
    save(fig,"02_temporal")
    channels = pd.read_csv(analysis / "channel_summary.csv")
    names=["움직임","MA3","잔차","차분","부동값","재실","이탈","자세","c05","c06","c08"]
    fig,ax=plt.subplots(figsize=(11,4),layout="constrained")
    y=channels.invalid_fraction.to_numpy()*100
    ax.bar(names,y,color=[BLUE]*8+[GRAY]*3)
    for i,val in enumerate(y):ax.text(i,val+.7,f"{val:.1f}%",ha="center",fontsize=10)
    ax.set(ylim=(0,45),ylabel="무효 비율 (%)",title="관측 품질 | 게이트웨이 수치의 의미·단위 미확정")
    save(fig,"03_quality")
    features=pd.read_csv(analysis / "train_feature_values_private.csv")
    columns=["motion_mean","motion_std","zero_fraction","zero_run_fraction","delta_abs_mean","half_mean_change"]
    titles=["평균 움직임지수","움직임 변동","0값 비율","최장 0값 구간 비율","인접 값 변화","전·후반 평균 차이"]
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for ax,col,title in zip(axes.ravel(),columns,titles):
        ax.hist(features[col].dropna(),bins=35,color=BLUE,alpha=.8)
        ax.set(title=title,ylabel="학습 구간 수")
    fig.suptitle("움직임 특징 | 물리적 이동 거리·속도와 구분",fontsize=15)
    save(fig,"04_features")
    corr=pd.read_csv(analysis / "feature_correlations.csv",index_col=0).loc[columns,columns]
    fig,ax=plt.subplots(figsize=(8,6),layout="constrained")
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(6),titles,rotation=25,ha="right")
    ax.set_yticks(range(6),titles)
    for i in range(6):
        for j in range(6):ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",color="white" if abs(corr.iloc[i,j])>.65 else "#222")
    ax.set_title("특징 관계 | 학습 자료의 Spearman 상관")
    fig.colorbar(im,ax=ax,shrink=.75)
    save(fig,"05_correlations")
    frozen=json.loads((bench / "selection_frozen.json").read_text())
    winners=pd.DataFrame(frozen["family_winners"])
    fig,ax=plt.subplots(figsize=(11,5.6),layout="constrained")
    positions=np.arange(len(winners))
    values=winners.macro_recall_05.to_numpy()*100
    ax.barh(positions,values,color=[BLUE]+[GRAY]*(len(values)-1))
    ax.set_yticks(positions,[NAMES[m] for m in winners.model]);ax.invert_yaxis()
    for y,val in enumerate(values):ax.text(val+.25,y,f"{val:.1f}%",va="center")
    ax.set(xlim=(0,19),xlabel="주 변형 2종 평균 재현율 (%)",title="검증 비교 | 미변형 경보율 5% 이하 조건 · 위험 분류 성능 아님")
    save(fig,"06_validation")
    allmetrics=pd.read_csv(bench / "test_metrics.csv")
    m=allmetrics[(allmetrics.configuration==frozen['chosen']['configuration']) & (allmetrics.type=="primary")]
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    for ax,policy,title in zip(axes,["background_05","balanced"],["경보 제한 기준","오류 균형 기준"]):
        r=m[m.policy==policy].iloc[0]
        matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=285)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=23,color="white" if matrix[i,j]>150 else "#182a3a")
        ax.set_xticks([0,1],["경보 없음","경보"]);ax.set_yticks([0,1],["미변형","변형"])
        ax.set_title(title+f"\n재현율 {r.recall*100:.1f}% · 미변형 경보율 {r.background_alarm_rate*100:.1f}%")
    fig.suptitle("평가 결과 | kNN + 개인 기준선 · 각 285쌍의 통제된 변형",fontsize=15)
    save(fig,"07_test")
    rank=pd.read_csv(bench / "validation_ranking.csv").set_index("configuration")
    ids=["iforest_legacy28","iforest_distribution","iforest_256","iforest_quality","iforest_personal","knn_10","knn_personal"]
    labels=["IF 기존 28개 요약","IF 분포 9개","IF 분포·순서 16개","IF 품질 정보 추가","IF 개인 기준선 추가","kNN 분포·순서 16개","kNN 개인 기준선 추가"]
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    vals=rank.loc[ids,"macro_recall_05"].to_numpy()*100
    ax.barh(range(len(ids)),vals,color=[GRAY]*5+[BLUE]*2)
    ax.set_yticks(range(len(ids)),labels);ax.invert_yaxis()
    for i,v in enumerate(vals):ax.text(v+.2,i,f"{v:.1f}%",va="center")
    ax.set(xlim=(0,18),xlabel="검증 재현율 (%)",title="입력 비교 | 같은 경보 제한 기준 · 품질 변수를 늘려도 개선 미보장")
    save(fig,"08_ablation")
    labels=pd.read_csv(analysis / "daily_label_support.csv")
    ordered=["배설","욕창","낙상/이탈","호흡","수면"]
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
    for ax,split,title in zip(axes,["train","validation","test"],["학습","검증","평가"]):
        p=labels[labels.split==split].groupby(["risk_type","risk"]).judgments.sum().unstack(fill_value=0).reindex(index=ordered,columns=[0,1],fill_value=0).fillna(0)
        ax.bar(range(5),p[0],label="비위험 판정",color=BLUE)
        ax.bar(range(5),p[1],bottom=p[0],label="위험 판정",color=ORANGE)
        for i in range(5):ax.text(i,p.iloc[i].sum()+.35,f"{int(p.iloc[i].sum())}",ha="center")
        ax.set_xticks(range(5),ordered,rotation=20);ax.set_ylim(0,27)
        ax.set_title(title+f" | 위험 {int(p[1].sum())}건");ax.set_ylabel("환자·날짜·항목 판정 건수")
    axes[0].legend(frameon=False)
    fig.suptitle("위험 판정 연결 | 26명 · 107건 · 관리자판정·시나리오 합계",fontsize=15)
    save(fig,"09_labels")
    stress=pd.read_csv(bench / "missingness_stress.csv")
    fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
    ax.plot(stress.additional_dropout*100,stress.coverage*100,marker="o",color=BLUE)
    for x,y in zip(stress.additional_dropout*100,stress.coverage*100):ax.annotate(f"{y:.1f}%",(x,y),xytext=(0,8),textcoords="offset points",ha="center")
    ax.set(xticks=[0,5,10,20],ylim=(0,115),xlabel="추가로 가린 관측 비율 (%)",ylabel="평가 가능한 구간 비율 (%)",title="결측 시험 | 관측 부족 구간의 판정 보류")
    save(fig,"10_missingness")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.analysis,a.output)
