"""Plot model checks from frozen evaluation results and saved test scores."""
from pathlib import Path
import argparse
import base64
import hashlib
import html
import json
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

HERE = Path(__file__).resolve().parent
NAMES = {'lof': 'LOF', 'pca': 'PCA', 'isolation_forest': 'Isolation Forest',
         'saits': 'SAITS', 'usad': 'USAD'}
ORDER = list(NAMES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE.parent / 'results')
    parser.add_argument('--scores', type=Path, required=True)
    args = parser.parse_args()
    figures, tables = HERE / 'figures', HERE / 'tables'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                         'font.size': 11, 'figure.dpi': 150})
    test = pd.read_csv(args.results / 'test_results.csv', float_precision='round_trip').set_index('model').loc[ORDER]
    assoc = pd.read_csv(args.results / 'coverage_score_associations.csv', float_precision='round_trip')
    details, curves, matrices = [], {}, {}
    source_hashes = {}
    for name in ['test_results.csv', 'coverage_score_associations.csv', 'test_types.csv', 'selection.json', 'protocol.json']:
        source = args.results / name
        source_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copyfile(source, tables / name)
    for name in ORDER:
        row = test.loc[name]
        path = args.scores / (name + '_test.npz')
        with np.load(path, allow_pickle=False) as saved:
            scores = saved['score']
        n = int(row.reference)
        assert int(row.injected) == n == 877
        assert len(scores) == 2*n and np.isfinite(scores).all()
        labels = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
        cm = confusion_matrix(labels, scores >= row.threshold, labels=[0, 1])
        tn, fp, fn, tp = map(int, cm.ravel())
        actual = {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                  'precision': tp/(tp+fp), 'injected_recall': tp/(tp+fn),
                  'f1': 2*tp/(2*tp+fp+fn), 'reference_alert_rate': fp/(tn+fp),
                  'injected_miss_rate': fn/(tp+fn),
                  'average_precision': average_precision_score(labels, scores),
                  'roc_auc': roc_auc_score(labels, scores)}
        for metric, value in actual.items():
            assert np.isclose(value, row[metric], atol=1e-10, rtol=1e-10), (name, metric)
        details.append({'model': name, **actual, 'threshold': float(row.threshold),
                        'saved_score_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        matrices[name] = cm
        curves[name] = (precision_recall_curve(labels, scores), roc_curve(labels, scores))

    def draw_cm(ax, name):
        cm = matrices[name]
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap='Blues')
        for r in range(2):
            for c in range(2):
                fraction = cm[r, c] / cm[r].sum()
                ax.text(c, r, f'{cm[r,c]}개\n{fraction:.1%}', ha='center', va='center',
                        color='white' if fraction > .6 else '#17212b', fontsize=12)
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=['경보 없음','경보 있음'],
               yticklabels=['원본 대조','합성 변형'], xlabel='모델 출력', ylabel='평가 구분', title=NAMES[name])

    fig, axes = plt.subplots(2,3,figsize=(14,8), layout='constrained')
    for ax, name in zip(axes.flat, ORDER): draw_cm(ax, name)
    axes[1,2].axis('off')
    axes[1,2].text(.05,.85,'Test: 대조 877개 + 변형 877개\n\n색·백분율: 각 행을 분모로 계산\n경보 기준: Validation에서 고정\n\n원본 대조 ≠ 확정 정상\n합성 변형 ≠ 실제 환자 위험', va='top', fontsize=12)
    fig.suptitle('모델별 혼동행렬 | 동일 Test · 고정 경보 기준', fontsize=17)
    fig.savefig(figures/'confusion_matrices.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5,4.5), layout='constrained')
    draw_cm(ax,'lof'); fig.savefig(figures/'lof_confusion_matrix.png'); plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    x = np.arange(5)
    for offset, key, label in [(-.25,'precision','정밀도'),(0,'injected_recall','변형 검출률'),(.25,'f1','F1')]:
        bars=axes[0].bar(x+offset,test[key],width=.24,label=label)
        axes[0].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    axes[0].set(xticks=x,xticklabels=[NAMES[n] for n in ORDER],ylim=(0,1),title='경보 기준을 적용한 결과')
    axes[0].legend(loc='lower left'); axes[0].tick_params(axis='x',labelrotation=18)
    for offset,key,label in [(-.18,'reference_alert_rate','대조 구간 경보 비율'),(.18,'injected_miss_rate','변형 미검출률')]:
        bars=axes[1].bar(x+offset,test[key],width=.34,label=label)
        axes[1].bar_label(bars,labels=[f'{v:.1%}' for v in test[key]],fontsize=9,padding=3)
    axes[1].set(xticks=x,xticklabels=[NAMES[n] for n in ORDER],ylim=(0,.45),title='경보 부담과 놓친 변형 | 낮을수록 작음')
    axes[1].legend(loc='upper left',fontsize=9); axes[1].tick_params(axis='x',labelrotation=18)
    fig.suptitle('Test 결과 | 실제 위험 성능과 구분',fontsize=16)
    fig.savefig(figures/'threshold_metrics.png'); plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for name in ORDER:
        (precision,recall,_),(fpr,tpr,_) = curves[name]
        axes[0].step(recall,precision,where='post',label=f'{NAMES[name]} · AP {test.loc[name,"average_precision"]:.4f}')
        axes[1].plot(fpr,tpr,label=f'{NAMES[name]} · AUC {test.loc[name,"roc_auc"]:.4f}')
    axes[0].axhline(.5,color='gray',ls='--',label='양성 비율 기준 0.5')
    axes[1].plot([0,1],[0,1],color='gray',ls='--',label='무작위 기준')
    axes[0].set(xlabel='합성 변형 검출률',ylabel='정밀도',title='Precision–Recall 곡선',xlim=(0,1),ylim=(0,1.02))
    axes[1].set(xlabel='대조 구간 경보 비율',ylabel='합성 변형 검출률',title='ROC 곡선',xlim=(0,1),ylim=(0,1.02))
    for ax in axes: ax.legend(fontsize=9); ax.grid(alpha=.2)
    fig.suptitle('저장된 Test 점수에서 재계산 | 경보 기준 전체를 살펴보는 곡선',fontsize=15)
    fig.savefig(figures/'pr_roc_curves.png'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,5),layout='constrained')
    for offset, split, label in [(-.18,'validation','Validation 대조 865개'),(.18,'test','Test 대조 877개')]:
        values=assoc[assoc.split.eq(split)].set_index('model').loc[ORDER,'reference_score_vs_motion_count_spearman']
        bars=ax.barh(x+offset,values,height=.34,label=label)
        ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
    ax.axvline(0,color='gray',lw=1)
    ax.set(yticks=x,yticklabels=[NAMES[n] for n in ORDER],xlim=(-1,1),
           xlabel='스피어만 상관계수 ρ (-1~1)',title='유효 움직임 관측 개수와 이상 점수의 관계')
    ax.invert_yaxis(); ax.legend(loc='lower right'); ax.grid(axis='x',alpha=.2)
    fig.savefig(figures/'spearman_coverage.png'); plt.close(fig)

    pd.DataFrame(details).drop(columns='saved_score_sha256').to_csv(tables/'recomputed_test_metrics.csv',index=False)
    (HERE/'verification.json').write_text(json.dumps({'date':'2026-11-17','test_score_vectors_recomputed':5,
        'metrics_match_saved_results':True,'thresholds_changed':False,'models_retrained':False,
        'spearman_source':'Existing reference-score versus valid-motion-count correlations; visualization only',
        'input_hashes':source_hashes,'checks':details},ensure_ascii=False,indent=2),encoding='utf-8')
    table='| 모델 | AP | ROC AUC | 정밀도 | 변형 검출률 | F1 | 대조 경보 비율 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for name in ORDER:
        r=test.loc[name]
        table+=f'| {NAMES[name]} | {r.average_precision:.4f} | {r.roc_auc:.4f} | {r.precision:.4f} | {r.injected_recall:.4f} | {r.f1:.4f} | {r.reference_alert_rate:.2%} |\n'
    blocks=[
      ('평가 범위','원본 Train으로 학습한 모델의 저장된 Test 점수를 다시 불러와 확인했다. 대조 877개와 합성 변형 877개이며, 경보 기준은 기존 Validation에서 정한 값을 유지했다. 모델 재학습이나 설정 재선택은 하지 않았다. 위험 라벨이 없으므로 아래 지표는 실제 환자 위험 성능이 아니다.'),
      ('1. 모델별 혼동행렬','![모델별 혼동행렬](figures/confusion_matrices.png)\n\n행은 평가 구분, 열은 모델의 경보 여부다. 각 칸은 개수와 행 기준 비율을 표시한다. 변형을 양성으로 정의해 TN·FP·FN·TP를 계산했지만 원본 대조는 확정 정상이 아니다.\n\nLOF는 대조 877개 중 676개에서 경보가 없고 201개에서 경보가 발생했다. 변형 877개 중 682개를 검출하고 195개를 놓쳤다. 대조 경보 비율은 22.92%, 변형 미검출률은 22.23%다.\n\n발표 설명: “모델이 맞힌 개수뿐 아니라 어디에서 경보가 발생하고 무엇을 놓치는지 확인했습니다. 다만 이 표는 합성 변형 평가이며 실제 정상·위험 판정표는 아닙니다.”'),
      ('2. 정밀도·검출률·F1 비교','![경보 기준별 지표](figures/threshold_metrics.png)\n\n정밀도 = TP/(TP+FP), 변형 검출률 = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN)이다. 대조 경보 비율 = FP/(TN+FP), 변형 미검출률 = FN/(TP+FN)이다. 모든 수치를 저장 점수에서 다시 계산해 기존 CSV와 허용 오차 1e-10 이내 일치함을 확인했다.\n\n'+table+'\nLOF가 이 평가에서 AP·F1이 가장 높고 대조 경보 비율도 가장 낮았다. 다만 원본 구간의 약 23%에 경보가 발생해 실제 운영 부담을 확인해야 한다. 정밀도는 이번 대조·변형 비율 1:1에 영향을 받으므로 다른 발생 비율에 그대로 적용할 수 없다.'),
      ('3. PR·ROC 곡선','![PR·ROC 곡선](figures/pr_roc_curves.png)\n\n경보 기준을 이동할 때 정밀도·변형 검출률·대조 경보 비율이 어떻게 달라지는지 보여준다. PR 곡선의 AP는 Average Precision으로 계산했다. ROC AUC와 AP는 고정 경보 기준의 F1과 다른 관점의 지표다. Test 곡선을 보고 경보 기준을 다시 선택하지 않았다.\n\n발표 설명: “하나의 경보 기준에서만 비교하지 않고 점수의 구분 능력도 살펴봤습니다. AP가 높아도 실제 운영에서 허용할 경보 부담을 충족하는지는 별도로 확인해야 합니다.”'),
      ('4. 스피어만 상관으로 관측량 영향 점검','![관측량과 점수의 상관](figures/spearman_coverage.png)\n\n스피어만 상관은 두 값의 순위 사이 단조 관계를 나타낸다. 기존 저장 집계에서 원본 대조 구간의 유효 움직임 관측 개수와 이상 점수의 상관을 시각화했다. 정확도나 정답 일치율을 뜻하지 않는다.\n\nLOF의 Test ρ는 −0.0669이고, 다섯 모델의 Test 상관 절댓값은 모두 0.067 미만이었다. 현재 선택 조건(유효 움직임 24~30개) 안에서는 강한 단조 연관이 나타나지 않았다. 범위가 제한돼 있고 환자별 반복 구간이 포함되므로 결측 영향이 없거나 모델이 공정하다는 증거로 삼지 않는다. 유의성 검정은 실시하지 않았다.\n\n발표 설명: “관측이 적다는 이유만으로 이상 점수가 올라가는지 보조 점검했습니다. 강한 순위 상관은 없었지만, 같은 신호에 결측을 늘린 실험은 아니어서 결측에 강하다고 결론 내릴 수는 없습니다.”'),
      ('결론과 남은 확인','이번 확인은 저장된 추론 점수의 혼동행렬·AP·ROC AUC·정밀도·검출률·F1 재계산과 기존 스피어만 집계 시각화다. 새로운 입력에 대한 재추론은 아니다. LOF를 현재 실험의 우선 후보로 유지하되, 짧은 스파이크 검출률 52.22%와 대조 경보 비율 22.92%를 보완해야 한다. PCA는 값 이동 검출률 92.81%로 LOF 81.51%보다 높아 비교 대상으로 유지한다.\n\n기존 Validation·Test를 이전 탐색에도 사용했으므로 새 독립 자료에서 확인해야 한다. 다음 단계는 원본 파형·관측 마스크·구간 점수·경보를 함께 표시한 개별 추론 사례 확인이며, 실제 위험 성능은 시점과 적용 범위가 맞는 확정 라벨 확보 후 평가한다. 환자별 개별 점수나 원본 데이터는 이 자료에 포함하지 않았다.'),
      ('재현','`python build_report.py --results /path/to/results --scores /path/to/private_scores`\n\n필요 패키지: numpy, pandas, matplotlib, scikit-learn. 그림은 Windows의 Malgun Gothic 글꼴을 사용했다. results에는 test_results.csv, coverage_score_associations.csv, test_types.csv, selection.json, protocol.json이 필요하다. scores에는 모델별 저장 점수 NPZ가 필요하며 이 공유 자료에는 포함하지 않았다. 원본 점수 배열의 해시와 검사 결과는 verification.json에 기록했다.')
    ]
    md='# 모델 추론 결과 확인\n\n작성일: 2026년 11월 17일\n\n'+'\n\n'.join(f'## {title}\n\n{text}' for title,text in blocks)+'\n'
    (HERE/'generated_report.md').write_text(md,encoding='utf-8')
    # Render Markdown through the installed parser when available; keep HTML standalone.
    import markdown
    rendered=markdown.markdown(md,extensions=['tables','fenced_code'])
    for image in figures.glob('*.png'):
        rendered=rendered.replace(f'src="figures/{image.name}"',f'src="data:image/png;base64,{base64.b64encode(image.read_bytes()).decode()}"')
    style='body{font-family:"Malgun Gothic",sans-serif;line-height:1.85;color:#172334;max-width:1100px;margin:35px auto;padding:0 24px}h1,h2{color:#164467}h2{margin-top:45px;border-bottom:1px solid #d9e0e7;padding-bottom:8px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ced9e2;padding:8px;text-align:right}th{background:#edf3f7}code{overflow-wrap:anywhere}@media print{img,table{break-inside:avoid}}'
    (HERE/'generated_report.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>모델 추론 결과 확인</title><style>'+style+'</style>'+rendered+'</html>',encoding='utf-8')
    print('Verified 5 saved test score vectors and generated 5 figures including LOF detail, Markdown and standalone HTML.')


if __name__ == '__main__':
    main()
