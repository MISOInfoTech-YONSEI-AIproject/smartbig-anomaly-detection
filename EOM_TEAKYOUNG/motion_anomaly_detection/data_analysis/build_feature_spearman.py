"""Summarize Train-only correlations for the six classical-model features."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUFFIX = 'KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/'
NAMES = ['mean', 'std', 'max', 'iqr', 'adjacent_abs_mean', 'adjacent_abs_max']
LABELS = ['평균 움직임지수', '움직임 표준편차', '움직임 최댓값', '움직임 사분위 범위', '연속 절대 변화 평균', '연속 절대 변화 최대']


def core_features(x, mask, center, scale):
    rows = []
    for a, m in zip(x[:, :, 0], mask[:, :, 0]):
        valid = a[m].astype(float)*scale + center
        assert len(valid) >= 24
        safe = np.where(m, a, 0).astype(float)*scale + center
        changes = np.abs(np.diff(safe))[m[1:] & m[:-1]]
        q = np.quantile(valid, [.25, .75])
        rows.append([valid.mean(), valid.std(ddof=0), valid.max(), q[1]-q[0], changes.mean(), changes.max()])
    return np.asarray(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-zip', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'feature_relationship_audit')
    args = p.parse_args()
    with zipfile.ZipFile(args.source_zip) as z:
        roots = [n[:-len('train_arrays.npz')] for n in z.namelist() if n.endswith(SUFFIX+'train_arrays.npz')]
        if len(roots) != 1: raise ValueError('Expected exactly one prepared Train array')
        raw = z.read(roots[0]+'train_arrays.npz')
        normalization = z.read(roots[0]+'normalization_parameters.csv')
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        x, mask = a['X'], a['feature_mask']
        assert x.shape == mask.shape == (4106, 30, 13) and mask.dtype == bool
        assert str(a['feature_names'][0]) == 'motion_index'
        assert np.isfinite(x[mask]).all()
    scalers = list(csv.DictReader(io.StringIO(normalization.decode('utf-8-sig'))))
    motion = next(r for r in scalers if r['변수'] == 'motion_index')
    features = core_features(x, mask, float(motion['중심값']), float(motion['나눗값']))
    assert features.shape == (4106, 6) and np.isfinite(features).all()
    df = pd.DataFrame(features, columns=NAMES)
    corr = df.corr(method='spearman')
    assert np.allclose(corr, corr.T) and np.allclose(np.diag(corr), 1)
    counts = pd.DataFrame(np.full((6, 6), len(df)), index=NAMES, columns=NAMES)
    args.output.mkdir(parents=True, exist_ok=True)
    corr.to_csv(args.output/'motion_core6_spearman.csv', index_label='feature')
    counts.to_csv(args.output/'motion_core6_pair_counts.csv', index_label='feature')
    plt.rcParams.update({'font.family':'Malgun Gothic', 'axes.unicode_minus':False})
    fig, ax = plt.subplots(figsize=(9.5,8.4), layout='constrained')
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set(xticks=range(6),yticks=range(6),xticklabels=LABELS,yticklabels=LABELS,
           title='LOF 입력 특징 간 스피어만 상관\nTrain 4,106개 구간 · 동일 6개 특징')
    plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    for i in range(6):
        for j in range(6):
            v=corr.iloc[i,j]
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.55 else '#17212b')
    fig.colorbar(im,ax=ax,shrink=.8,label='스피어만 순위 상관계수')
    fig.savefig(args.output/'motion_core6_spearman.png',dpi=170)
    plt.close(fig)
    summary={'analysis_date':'2026-11-18','split':'train','windows':4106,'feature_names':NAMES,
             'train_arrays_sha256':hashlib.sha256(raw).hexdigest(),
             'normalization_parameters_sha256':hashlib.sha256(normalization).hexdigest(),
             'feature_formula_source':'model_comparison/models.py:core_features',
             'values':'Prepared normalized float32 motion restored with the recorded Train scaler; matches benchmark input',
             'feature_values_sha256':hashlib.sha256(features.astype('<f8').tobytes()).hexdigest(),
             'individual_features_exported':False,'labels_used':False,'model_reselected':False,
             'spearman':corr.to_dict()}
    (args.output/'motion_core6_spearman.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(corr.round(4).to_string())


if __name__ == '__main__':
    main()
