import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

BLUE, GREY, ORANGE = "#096787", "#8799A4", "#B96F17"
POLICIES = ["alarm_01", "alarm_05", "alarm_10", "alarm_20", "balanced"]
LABELS = ["1% 기준", "5% 기준", "10% 기준", "20% 기준", "오류 균형"]


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
                      *["| " + " | ".join(str(v) for v in row) + " |" for row in rows]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--font", default="/System/Library/Fonts/AppleSDGothicNeo.ttc")
    args = parser.parse_args()
    font_manager.fontManager.addfont(args.font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=args.font).get_name(), "font.size": 12,
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    root, dest = args.run, args.destination
    for folder in ["results", "figures", "models", "presentation"]:
        (dest / folder).mkdir(parents=True, exist_ok=True)
    for p in [*root.glob("*.csv"), *root.glob("*.json")]:
        if p.name == "presentation_data.json":
            continue
        shutil.copy2(p, dest / "results" / p.name)
    shutil.copytree(root / "features", dest / "results/features", dirs_exist_ok=True)
    shutil.copy2(root / "selected_model.joblib", dest / "models/selected_model.joblib")
    freeze = json.loads((root / "selection_frozen.json").read_text())
    ranking = pd.read_csv(root / "validation_ranking.csv")
    test = pd.read_csv(root / "test_metrics.csv")
    selected, baseline = freeze["selected"], freeze["baseline"]
    names = [baseline["configuration"], selected["configuration"]]
    colors = [GREY, BLUE]
    uncertainty = json.loads((root / "paired_bootstrap.json").read_text())

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(dest / "figures" / name, dpi=170, bbox_inches="tight")
        plt.close(fig)

    groups = [baseline, selected, *[freeze["group_champions"][g] for g in ["fusion", "small", "acute", "sustained"]]]
    group_labels = ["기존 28개", "설정 보완 28개", "급변·지속 결합", "소수 특징", "급변 특징", "지속 특징"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bars = ax.bar(group_labels, [r["validation_score"] * 100 for r in groups], color=[GREY, BLUE, ORANGE, GREY, GREY, GREY])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(ylabel="검증 종합 점수 (%)", ylim=(0, 30), title="검증 선정 결과")
    ax.text(.5, -.22, "4개 알림 기준 × 2개 변형 유형의 재현율 평균, 각 묶음의 검증 선정 설정", transform=ax.transAxes, ha="center", fontsize=10)
    save(fig, "01_validation.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, color, label in zip(names, colors, ["기존", "설정 보완"]):
        q = test[test.configuration.eq(name) & test.type.eq("primary")].set_index("policy").loc[POLICIES]
        for ax, field, title in zip(axes, ["recall", "background_alarm_rate"], ["변형 탐지", "짝 원본 알림"]):
            ax.plot(LABELS, q[field] * 100, marker="o", color=color, label=label)
            ax.set(ylabel="비율 (%)", title=title, ylim=(0, 65))
            ax.tick_params(axis="x", labelsize=10)
    axes[0].legend(frameon=False)
    fig.suptitle("고정한 검증 기준의 테스트 적용: 변형 285개·짝 원본 285개")
    save(fig, "02_tradeoff.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(2)
    for i, (name, color, label) in enumerate(zip(names, colors, ["기존", "설정 보완"])):
        q = test[test.configuration.eq(name) & test.policy.eq("alarm_05")].set_index("type").loc[["isolated_spike", "level_shift"]]
        bars = ax.bar(x + (i - .5) * .34, q.recall * 100, .34, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set(xticks=x, xticklabels=["한 시점 급변", "수준 변화"], ylabel="변형 탐지율 (%)", ylim=(0, 35), title="5% 기준의 변화 유형별 결과")
    ax.legend(frameon=False)
    save(fig, "03_types.png")

    context_names = [f"small_{c}_k75_manhattan" for c in ["mean30", "mean60", "robust60"]]
    context = ranking.set_index("configuration").loc[context_names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(["30분 평균", "60분 평균", "60분 중앙값"], context.validation_score * 100, color=[GREY, GREY, BLUE])
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set(ylabel="검증 종합 점수 (%)", ylim=(0, 25), title="같은 12개 특징·이웃 75·맨해튼 거리의 과거 기준선 비교")
    save(fig, "04_history.png")

    missing = pd.read_csv(root / "missingness_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    q = missing[missing.configuration.eq(names[1]) & missing.policy.eq("alarm_05")]
    bars = axes[0].bar(["0%", "5%", "10%", "20%"], q.scoreable_fraction * 100, color=BLUE)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[0].set(title="판정 가능 비율", xlabel="추가 가림 확률", ylim=(0, 115), ylabel="비율 (%)")
    for name, color, label in zip(names, colors, ["기존", "설정 보완"]):
        q = missing[missing.configuration.eq(name) & missing.policy.eq("alarm_05")]
        axes[1].plot(q.additional_missing_probability * 100, q.detected_fraction_of_all_positives * 100, marker="o", color=color, label=label)
    axes[1].set(title="전체 변형 대비 탐지", xlabel="추가 가림 확률 (%)", ylim=(0, 22), ylabel="비율 (%)")
    axes[1].legend(frameon=False)
    save(fig, "05_missingness.png")

    fig, ax = plt.subplots(figsize=(9, 2.8))
    diff, low, high = uncertainty["difference"] * 100, *[v * 100 for v in uncertainty["ci95"]]
    ax.errorbar(diff, 0, xerr=[[diff - low], [high - diff]], fmt="o", color=BLUE, capsize=8, markersize=9)
    ax.axvline(0, color=ORANGE, linestyle="--")
    ax.set(yticks=[], xlabel="설정 보완 - 기존, 재현율 평균 차이 (%p)", xlim=(-1, 3.2), title="환자·장비 그룹 재추출의 탐색적 95% 구간")
    ax.text(diff, .12, f"{diff:+.2f}%p  [{low:+.2f}, {high:+.2f}]", ha="center")
    ax.set_ylim(-.2, .3)
    save(fig, "06_uncertainty.png")

    comparison = []
    for policy, label in zip(POLICIES, LABELS):
        for name, model_label in zip(names, ["기존", "설정 보완"]):
            r = test[test.configuration.eq(name) & test.type.eq("primary") & test.policy.eq(policy)].iloc[0]
            comparison.append(dict(model=model_label, policy=policy, precision=r.precision, recall=r.recall, f1=r.f1,
                                   background_alarm_rate=r.background_alarm_rate, tp=int(r.tp), fp=int(r.fp), fn=int(r.fn), tn=int(r.tn)))
    pd.DataFrame(comparison).to_csv(dest / "results/before_after.csv", index=False)
    group_table = md_table(["구성", "특징 수", "검증 종합 점수"],
                          [[label, row["feature_count"], f"{row['validation_score']*100:.2f}%"] for label, row in zip(group_labels, groups)])
    metric_rows = [[LABELS[POLICIES.index(r["policy"])], r["model"], f"{r['precision']*100:.2f}%", f"{r['recall']*100:.2f}%",
                    f"{r['f1']:.4f}", f"{r['tp']}/285", f"{r['fp']}/285"] for r in comparison if r["policy"] in ["alarm_05", "alarm_10", "balanced"]]
    metrics_table = md_table(["기준", "모델", "정밀도", "재현율", "F1", "변형 탐지", "짝 원본 알림"], metric_rows)
    text = f'''# LOF 보완

- 선정 후보: **28개 특징·과거 60분 평균 기준선·이웃 75개·맨해튼 거리**
- 비교 기준: 기존 28개 특징·과거 60분 평균 기준선·이웃 50개·유클리드 거리
- 실험: 급변·지속 점수 분리, 소수 특징, 개인 기준선·LOF 설정의 100개 구성
- 검증 종합 점수: **22.30%에서 23.00%**, 약 **+0.70%p**
- 범위: 인위적 움직임 변화 탐지, 실제 환자 위험 성능 미평가
- 판단: 소폭 개선된 개발 후보, 기존 모델 대비 확실한 우위는 미확정

## 변경

| 항목 | 실행 | 판단 |
|---|---|---|
| 점수 분리 | 급변용·지속용 LOF와 점수 결합 4개 | 전체 28개 구성보다 낮은 종합 점수, 주 모델 채택 보류 |
| 소수 특징 | 6·8·10·12개 구성 | 작은 입력의 비교 근거 확보, 전체 구성 유지 |
| 과거 기준선 | 30분·60분, 평균·중앙값 | 소수 입력에서는 중앙값 방식 우세, 전체 최종 입력은 기존 60분 평균 유지 |
| LOF 설정 | 이웃 10·30·50·75, 두 거리 | 이웃 75·맨해튼 구성 선정 |

- 통합 전처리와 기존 실험 기준을 활용한 비교
- 원본 CSV·기존 모델 결과·다른 폴더 보존
- [방법](docs/method.md) · [실행](docs/reproduction.md) · [용어](docs/glossary.md)

## 검증

![입력별 검증 결과](figures/01_validation.png)

{group_table}

- 점수: 1%·5%·10%·20% 알림 기준과 급변·수준 변화의 재현율 평균
- 같은 검증 자료에서 모델과 설정 선정, 테스트 결과를 이용한 재선정 없음
- 과거 기준선의 별도 비교: 같은 12개 특징·이웃 75·맨해튼 고정

![과거 기준선 비교](figures/04_history.png)

## 테스트

{metrics_table}

- 분모: 인위적 변형 285개·짝 원본 285개, 합계 570표본
- 5% 기준: 변형 **4개 추가 탐지**, 짝 원본 알림 **2개 증가**, 정밀도 소폭 하락
- 10% 기준: 변형 **1개 추가 탐지**, 짝 원본 알림 **2개 감소**
- 오류 균형: 변형 **1개 추가 탐지**, 짝 원본 알림 **3개 감소**
- 5%·10% 등의 이름은 검증에서 정한 알림 상한, 테스트의 같은 비율 보장 없음
- 기존 테스트 재사용에 따른 개발 비교, 새로운 독립 최종 평가로 해석 제외

![알림 기준별 결과](figures/02_tradeoff.png)

![유형별 결과](figures/03_types.png)

## 불확실성

![차이의 범위](figures/06_uncertainty.png)

- 테스트의 네 알림 기준·두 유형 평균 재현율 차이: **{diff:+.2f}%p**
- 환자·장비 그룹 133개, 재추출 1,000회, 탐색적 95% 구간 **{low:+.2f}~{high:+.2f}%p**
- 구간에 0 포함, 확실한 개선 또는 새로운 환자에 대한 우위 주장 제외
- 작은 개선과 남아 있는 미탐의 동시 보고
- 여러 후보 선택에 따른 편향까지 제거한 구간으로 해석 제외

## 관측

![결측과 보류](figures/05_missingness.png)

- 유효 관측 24개 미만·연속 무효 3개 이상이면 판정 보류
- 결측 증가에 따른 판정 가능 비율과 전체 변형 대비 탐지 비율의 동시 확인
- 보류 상태의 정상·비위험 대체 없음

## 산출물

- [선정 모델](models/selected_model.joblib): 모델·특징 변환·임계값 저장본
- [추론 코드](src/inference.py): 새 30시점 입력의 점수·검토 표시·보류 상태 계산
- [비교 코드](src/run_refinement.py) · [검산 코드](src/verify_refinement.py)
- [이전·보완 비교표](results/before_after.csv) · [선정 고정](results/selection_frozen.json)
- [독립 검사](results/independent_verification.json) · [단위 검사](results/unit_tests.json)
- [발표자료·대본](presentation/README.md)
- 운영 임계값 미확정, SmartBIG·Linux 연결은 후속 작업

## 근거

- [LOF 공식 구현](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)
- [학습·검증 분리 지침](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [기존 모델 비교](../feature_comparison/README.md)
'''
    (dest / "README.md").write_text(text, encoding="utf-8")
    presentation = dict(selected=selected, baseline=baseline, groups=[dict(label=l, **r) for l, r in zip(group_labels, groups)],
                        comparison=comparison, history=[dict(label=l, **r) for l, r in zip(["30분 평균", "60분 평균", "60분 중앙값"], context.reset_index().to_dict("records"))],
                        uncertainty=uncertainty, test_types=test[test.configuration.isin(names) & test.type.isin(["isolated_spike", "level_shift"]) & test.policy.eq("alarm_05")].to_dict("records"))
    def finite_values(value):
        if isinstance(value, dict):
            return {k: finite_values(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite_values(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    (root / "presentation_data.json").write_text(json.dumps(finite_values(presentation), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"report and six figures: {dest}")


if __name__ == "__main__":
    main()
