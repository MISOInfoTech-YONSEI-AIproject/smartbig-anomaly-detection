import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

MODELS = {"lof": "LOF", "knn": "kNN", "iforest": "Isolation Forest", "masked_mlp": "자기지도 MLP"}
FEATURES = {"base": "기본 16개", "personal": "개인 기준선 20개", "trend": "변화 추가 24개",
            "persistence": "지속 추가 24개", "combined": "전체 추가 28개", "compact": "중복 축소 23개", "raw": "원본 시계열"}
POLICIES = {"alarm_01": "1% 기준", "alarm_05": "5% 기준", "alarm_10": "10% 기준", "alarm_20": "20% 기준", "balanced": "오류 균형"}
COLORS = {"lof": "#096787", "knn": "#338b70", "iforest": "#b96f17", "masked_mlp": "#8262a6"}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
                      *["| " + " | ".join(str(v) for v in row) + " |" for row in rows]])


def configure_font(font_path=None):
    candidates = [font_path] if font_path else ["/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    for path in candidates:
        if path and Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    else:
        raise RuntimeError("Korean font required; supply --font")
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "axes.titleweight": "bold"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--font")
    args = parser.parse_args()
    source, dest = args.results, args.destination
    configure_font(args.font)
    figures, results = dest / "figures", dest / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(exist_ok=True)
    (dest / "models").mkdir(exist_ok=True)
    for path in list(source.glob("*.csv")) + list(source.glob("*.json")):
        shutil.copy2(path, results / path.name)
    shutil.copytree(source / "features", results / "features", dirs_exist_ok=True)
    shutil.copy2(source / "selected_model.joblib", dest / "models/selected_model.joblib")
    frozen = json.loads((source / "selection_frozen.json").read_text())
    validation = pd.read_csv(source / "validation_metrics.csv")
    test = pd.read_csv(source / "test_metrics.csv")
    selected_id = frozen["selected"]["configuration"]
    selected = test[test.configuration.eq(selected_id)]
    champions = frozen["family_champions"]
    ablations = []
    for row in frozen["feature_champions"].values():
        q = test[test.configuration.eq(row["configuration"]) & test.type.isin(["isolated_spike", "level_shift"]) & test.policy.str.startswith("alarm_")]
        ablations.append(dict(configuration=row["configuration"], family=row["family"], features=row["features"],
                              feature_count=row["feature_count"], validation_selection_score=row["mean_macro_recall"],
                              test_mean_macro_recall=float(q.recall.mean())))
    ablation = pd.DataFrame(ablations)
    ablation.to_csv(results / "feature_ablation.csv", index=False)
    family_rows = []
    for family, row in champions.items():
        t = test[test.configuration.eq(row["configuration"]) & test.type.eq("primary") & test.policy.eq("alarm_05")].iloc[0]
        family_rows.append([MODELS[family], FEATURES[row["features"]], f"{row['mean_macro_recall'] * 100:.2f}%",
                            f"{t.precision * 100:.2f}%", f"{t.recall * 100:.2f}%", f"{t.f1:.4f}", f"{t.background_alarm_rate * 100:.2f}%"])
    family_table = table(["모델", "검증 선정 입력", "검증 선정 점수", "테스트 정밀도", "테스트 재현율", "테스트 F1", "미변형 알림 비율"], family_rows)
    policy_rows = []
    for policy, label in POLICIES.items():
        t = selected[selected.type.eq("primary") & selected.policy.eq(policy)].iloc[0]
        policy_rows.append([label, f"{t.recall * 100:.2f}%", f"{t.precision * 100:.2f}%", f"{t.f1:.4f}",
                            f"{t.background_alarm_rate * 100:.2f}%", f"{int(t.tp)}/285", f"{int(t.fp)}/285"])
    policy_table = table(["검증에서 정한 기준", "재현율", "정밀도", "F1", "미변형 알림 비율", "변형 탐지", "미변형 알림"], policy_rows)

    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = [("통합 CSV", "기존 분할·유효 표시"), ("입력", "16 → 20 → 28개\n중복 축소 23개"),
             ("모델", "kNN · LOF · IF\n자기지도 MLP"), ("검증", "4개 알림 기준\n모델·설정 고정"),
             ("테스트", "탐지·미탐·알림\n결측·불확실성")]
    for i, (title, subtitle) in enumerate(boxes):
        left = .01 + i * .20
        ax.add_patch(FancyBboxPatch((left, .30), .175, .46, boxstyle="round,pad=0.009", facecolor="#edf4f7", edgecolor="#a9c1cc"))
        ax.text(left + .0875, .63, title, ha="center", va="center", fontsize=14, weight="bold", color="#17485d")
        ax.text(left + .0875, .46, subtitle, ha="center", va="center", fontsize=10.5)
        if i < 4:
            ax.annotate("", xy=(left + .197, .53), xytext=(left + .180, .53), arrowprops=dict(arrowstyle="->", color="#557988", lw=1.6))
    ax.text(.5, .12, "통제된 센서 변화의 탐지 비교 · 실제 다섯 위험의 분류 성능 미평가", ha="center", color="#444", fontsize=11)
    fig.savefig(figures / "01_pipeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    order = list(FEATURES)[:6]
    matrix = ablation[ablation.family.ne("masked_mlp")].pivot(index="features", columns="family", values="validation_selection_score").reindex(order)[["knn", "lof", "iforest"]] * 100
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=30, aspect="auto")
    ax.set_xticks(range(3), ["kNN", "LOF", "Isolation Forest"])
    ax.set_yticks(range(6), [FEATURES[x] for x in order])
    ax.set_title("입력 구성별 검증 선정 점수", pad=14)
    for i in range(6):
        for j in range(3):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.2f}%", ha="center", va="center", color="white" if value >= 20 else "#102d3b", fontsize=12)
    cb = fig.colorbar(im, ax=ax, pad=.03)
    cb.set_label("4개 알림 기준 × 2개 유형의 재현율 평균 (%)")
    fig.savefig(figures / "02_features.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.3), constrained_layout=True)
    for family, row in champions.items():
        part = test[test.configuration.eq(row["configuration"]) & test.type.eq("primary")].set_index("policy").loc[list(POLICIES)]
        ax.plot(part.background_alarm_rate * 100, part.recall * 100, "o-", label=MODELS[family], color=COLORS[family], lw=2)
        if family == "lof":
            for p in ["alarm_05", "alarm_20", "balanced"]:
                v = part.loc[p]
                ax.annotate(POLICIES[p], (v.background_alarm_rate * 100, v.recall * 100), xytext=(7, 7), textcoords="offset points", fontsize=10, color=COLORS[family])
    ax.set(xlabel="미변형 알림 비율 (%)", ylabel="변형 재현율 (%)", xlim=(-1, 55), ylim=(0, 72), title="테스트의 알림과 탐지 관계")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(figures / "03_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, typ, label in zip(axes, ["isolated_spike", "level_shift"], ["단일 급변 · 146개", "수준 변화 · 139개"]):
        part = selected[selected.type.eq(typ)].set_index("policy").loc[["alarm_05", "alarm_20", "balanced"]]
        ax.bar(range(3), part.recall * 100, color=["#adcbd7", "#5899b0", "#096787"], width=.60)
        for i, row in enumerate(part.itertuples()):
            ax.text(i, row.recall * 100 + 2, f"{row.recall * 100:.1f}%\n{row.tp}/{row.tp + row.fn}", ha="center", fontsize=11)
        ax.set(xticks=range(3), xticklabels=["5% 기준", "20% 기준", "오류 균형"], ylim=(0, 82), title=label, ylabel="재현율 (%)")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("선택 LOF의 변형 유형별 결과", fontsize=15, weight="bold")
    fig.savefig(figures / "04_types.png", dpi=180)
    plt.close(fig)

    missing = pd.read_csv(source / "missingness_metrics.csv")
    missing = missing[missing.policy.eq("alarm_05")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    rates = missing.additional_missing_probability * 100
    axes[0].plot(rates, missing.scoreable_fraction * 100, "o-", color="#096787", lw=2)
    for a, b in zip(rates, missing.scoreable_fraction * 100):
        axes[0].annotate(f"{b:.1f}%", (a, b), xytext=(0, 8), textcoords="offset points", ha="center")
    axes[0].set(xlabel="추가 가림 확률 (%)", ylabel="판정 가능 비율 (%)", ylim=(0, 115), title="관측 부족에 따른 판정 보류")
    axes[1].plot(rates, missing.recall * 100, "o--", label="판정 가능한 변형 중 탐지", color="#a27c48")
    axes[1].plot(rates, missing.detected_fraction_of_all_primary_positives * 100, "o-", label="전체 변형 285개 중 탐지", color="#096787", lw=2)
    axes[1].set(xlabel="추가 가림 확률 (%)", ylabel="탐지 비율 (%)", ylim=(0, 25), title="보류를 포함한 탐지 범위 · 5% 기준")
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(figures / "05_missingness.png", dpi=180)
    plt.close(fig)

    bootstrap = pd.read_csv(source / "paired_bootstrap.csv")
    fig, ax = plt.subplots(figsize=(9, 3.7), constrained_layout=True)
    y = np.arange(len(bootstrap))
    point = bootstrap.difference.to_numpy() * 100
    ax.errorbar(point, y, xerr=np.vstack([point - bootstrap.ci95_low.to_numpy() * 100, bootstrap.ci95_high.to_numpy() * 100 - point]), fmt="o", capsize=5, color="#096787", lw=2)
    names = [MODELS[next(k for k, v in champions.items() if v["configuration"] == name)] for name in bootstrap.comparator]
    ax.set_yticks(y, ["LOF - " + n for n in names])
    ax.axvline(0, color="#b36d47", ls="--", lw=1)
    ax.set(xlabel="4개 알림 기준의 유형 평균 재현율 차이 (%p)", title="테스트 차이의 불확실성 · 그룹 재추출 95% 구간")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(figures / "06_uncertainty.png", dpi=180)
    plt.close(fig)

    readme = f"""# 모델 비교

- **검증 선정 후보: LOF · 28개 특징 · 이웃 50개**
- **근접 비교 후보: kNN · 중복 축소 23개 특징 · 이웃 10개**
- 비교: 모델 4종·설정 58개, 동일한 통합 전처리·평가 자료
- 선정: 검증의 1%·5%·10%·20% 알림 기준에서 유형 평균 재현율 비교
- 범위: 통제된 움직임 변화 탐지, 욕창·낙상 등 실제 위험 분류 미평가
- 상태: 비교·저장·추론 검사 완료, 운영 임계값·SmartBIG 연계 미확정

![비교 흐름](figures/01_pipeline.png)

## 변경

| 항목 | 기존 | 추가 |
|---|---|---|
| 모델 비교 | 후보별 입력 구성의 차이 | kNN·LOF·Isolation Forest의 동일 특징 구성별 비교 |
| 개인 기준선 | kNN 중심 추가 비교 | LOF·Isolation Forest까지 같은 조건 적용 |
| 특징 | 기본 16개·개인 기준선 4개 | 변화 4개·지속 4개 추가, 중복 축소 23개 비교 |
| 임계값 | 5% 기준·오류 균형 | 1%·5%·10%·20%와 오류 균형 동시 보고 |
| 자기지도 | 원본값 가림 복원 | 6시점 블록 복원·개인 이력 입력 유무 비교 |
| 이력 | 직전 60개 행 | 실제 직전 60분·같은 환자와 확인된 장비 |
| 결과 | 단일 선정 결과 | 입력 구성별 효과·유형별 오류·결측·차이의 불확실성 |

- 기존 실험 폴더·결과 보존, 새 비교의 독립 경로 추가
- 문서 표기: 통합 전처리·통합 CSV

## 특징

![입력 구성별 검증](figures/02_features.png)

- LOF 검증 선정 점수: 기본 16개 **16.04% → 전체 28개 22.30%**
- kNN 검증 선정 점수: 기본 16개 **14.98% → 중복 축소 23개 19.83%**
- Isolation Forest: 전체 28개 **14.71%**, 중복 축소 23개 **17.19%**
- 변수 확대 효과의 모델별 차이, 변수 개수와 성능의 단순 비례 관계 미확인
- 모든 수치: 4개 알림 기준×2개 변형 유형의 검증 재현율 평균
- 각 칸의 설정: 해당 모델·특징 구성 안에서 검증으로 선정
- 계산식: [특징](docs/features.md), 집계: [입력 비교](results/feature_ablation.csv)

## 비교

{family_table}

- 테스트 표: 검증에서 정한 **5% 기준**의 고정 적용
- 분모: 변형 285개·짝 미변형 285개, 총 570표본
- 검증 5% 상한과 테스트의 실제 알림 비율 사이 차이 존재
- 자기지도 MLP: 요약 특징 대신 원본 시계열과 마스크 사용
- 후보별 입력 표현·설정 탐색량의 차이, 순수한 모델 구조 우월성 주장 제외

## 알림

![알림과 탐지](figures/03_tradeoff.png)

{policy_table}

- 위 표: 선택 LOF, 같은 285쌍에서 임계값만 변경한 결과
- 전체 미변형 테스트 877구간의 알림 비율: 5% 기준 **3.99%**, 20% 기준 **15.28%**, 오류 균형 **32.73%**
- 285개 짝 원본과 877개 전체 원본의 분모 차이, 수치 혼용 금지
- 5% 기준: 낮은 알림과 많은 미탐의 동시 확인
- 오류 균형: 탐지 증가와 미변형 알림 증가의 동시 확인
- 운영용 단일 임계값 미선정, 사용 목적·실제 경보 비용 확인 필요

## 판단

- LOF: 여러 알림 기준을 종합한 검증 선정 점수 1위, 우선 구현 후보
- kNN: 테스트 5% 기준의 탐지 43개로 LOF와 동일, 비교 후보 유지
- kNN 오류 균형 F1 **0.5897**, LOF **0.5836**, 지표·임계값별 순위 차이
- Isolation Forest: 이번 설정에서 상대적으로 낮은 탐지, 주 모델 선정 보류
- 자기지도 MLP: 5% 기준 재현율 **4.21%**, 주 모델 선정 보류
- MLP 결과의 범위: 이번 구조·입력·학습 설정, 자기지도학습 전체의 부적합 주장 제외
- 실제 임상 위험에 대한 최고 모델·현장 적용 완료 주장 제외

![차이의 불확실성](figures/06_uncertainty.png)

- LOF−kNN 평균 재현율 차이: **+0.99%p**, 탐색적 95% 구간 **−2.29~+4.24%p**
- 구간에 0 포함, kNN 대비 명확한 우위 확정 곤란
- 테스트 이전 활용 이력과 다수 설정 비교의 한계 유지

## 오류

![유형별 결과](figures/04_types.png)

- 선택 LOF 5% 기준: 급변 **13/146개**, 수준 변화 **30/139개** 탐지
- 짧은 급변의 낮은 탐지율, 임상 낙상 미탐률로의 해석 제외
- 인위적 낮은 움직임 보조 시험: 802쌍 중 **72.94%** 탐지
- 인위적 상수 구간 보조 시험: 802쌍 중 **100%** 탐지
- 보조 시험은 쉬운 인위적 패턴의 기능 확인, 욕창·수면·장비 고장의 실제 성능과 구분

![결측과 보류](figures/05_missingness.png)

- 추가 결측 10%: 판정 가능 **71.93%**, 전체 변형 대비 탐지 **13.33%**
- 추가 결측 20%: 판정 가능 **25.61%**, 전체 변형 대비 탐지 **4.21%**
- 남은 표본의 재현율 상승만으로 결측에 강하다는 주장 제외

## 실행

- 코드·재현: [실행](docs/reproduction.md)
- 단어 설명: [용어](docs/glossary.md)
- 상세 기준: [방법](docs/method.md)
- 추가 작업과 후속 범위: [변경](docs/changes.md)
- 저장본: [선택 모델](models/selected_model.joblib)
- 반환: 이상 점수·검토 표시·관측량·개인 이력 여부·위험 분류 미평가 상태

## 근거

- [검증 순위](results/validation_ranking.csv) · [테스트 지표](results/test_metrics.csv)
- [선정 고정 기록](results/selection_frozen.json) · [실험 기준](results/protocol.json)
- [자료 검사](results/data_checks.csv) · [추론 검사](results/inference_checks.json)
- [그룹 재추출](results/paired_bootstrap.csv) · [추가 결측](results/missingness_metrics.csv)
- [LOF 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)
- [Isolation Forest 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [입력 훼손·복원 학습의 원 논문](https://www.jmlr.org/papers/v11/vincent10a.html): 개념 참고, 해당 논문의 구조·실험 재현 주장 없음
"""
    (dest / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"figures": len(list(figures.glob("*.png"))), "selected": selected_id}, ensure_ascii=False))


if __name__ == "__main__":
    main()
