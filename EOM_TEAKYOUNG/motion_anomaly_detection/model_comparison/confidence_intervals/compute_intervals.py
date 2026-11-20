"""Reproduce the published LOF confidence intervals with patient/device groups."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(MODEL_DIR))
from classification_data import load_prepared_zip
from evaluation_data import build_split, read_scalers

METRICS = ['average_precision', 'roc_auc', 'f1', 'precision', 'injected_recall',
           'reference_alert_rate', 'injected_miss_rate', 'spike_recall',
           'level_shift_recall', 'stuck_recall', 'ap_difference_lof_minus_pca']


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def measures(y, scores, alarm, kinds, pca):
    positive = y == 1
    tp = np.count_nonzero(alarm & positive)
    fp = np.count_nonzero(alarm & ~positive)
    fn = np.count_nonzero(~alarm & positive)
    tn = np.count_nonzero(~alarm & ~positive)
    ap = average_precision_score(y, scores)
    recall = tp / (tp + fn)
    values = [ap, roc_auc_score(y, scores), 2 * tp / (2 * tp + fp + fn),
              tp / (tp + fp), recall, fp / (tn + fp), 1 - recall]
    for kind in ['spike', 'level_shift', 'stuck']:
        mask = kinds == kind
        values.append(float(alarm[mask].mean()) if mask.any() else np.nan)
    values.append(ap - average_precision_score(y, pca))
    return np.asarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-zip', type=Path, required=True)
    parser.add_argument('--preprocessed-csv', type=Path, required=True)
    parser.add_argument('--results', type=Path, default=MODEL_DIR / 'results')
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261114)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((args.results / 'protocol.json').read_text(encoding='utf-8-sig'))
    assert sha256(args.source_zip) == protocol['source_audit']['source_zip_sha256']
    row = next(r for r in csv.DictReader((args.results / 'test_results.csv').open(encoding='utf-8-sig')) if r['model'] == 'lof')
    assert int(row['setting']) == 50
    threshold = float(row['threshold'])
    source, audit = load_prepared_zip(args.source_zip)
    benchmark, _ = build_split(source['test'], read_scalers(args.source_zip), 111003, 'test')
    patient_ids = {r['patient_id'] for r in source['test'].metadata}
    patient_to_group = {}
    with args.preprocessed_csv.open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            patient = record['patient_id']
            if record['split'] == 'test' and patient in patient_ids:
                group = record['split_group_id']
                assert group and patient_to_group.setdefault(patient, group) == group
    assert set(patient_to_group) == patient_ids
    cluster_ids = np.asarray([patient_to_group[r['patient_id']] for r in benchmark.metadata])
    unique_groups = np.unique(cluster_ids)
    groups = {group: np.flatnonzero(cluster_ids == group) for group in unique_groups}
    with np.load(args.scores / 'lof_test.npz', allow_pickle=False) as saved:
        scores = saved['score'].copy()
    with np.load(args.scores / 'pca_test.npz', allow_pickle=False) as saved:
        pca = saved['score'].copy()
    y = benchmark.y[:, 0].astype(int)
    kinds = np.asarray([r['injection_type'] for r in benchmark.metadata])
    assert len(scores) == len(pca) == len(y) == 1754
    alarm = scores >= threshold
    point = measures(y, scores, alarm, kinds, pca)
    np.testing.assert_allclose(point[:7], [float(row[key]) for key in METRICS[:7]], atol=1e-12)
    type_rows = list(csv.DictReader((args.results / 'test_types.csv').open(encoding='utf-8-sig')))
    for index, kind in enumerate(['spike', 'level_shift', 'stuck'], 7):
        expected = next(r for r in type_rows if r['model'] == 'lof' and r['type'] == kind)
        np.testing.assert_allclose(point[index], float(expected['injected_recall']), atol=1e-12)
    assert len(patient_ids) == 150 and len(groups) == 148
    rng = np.random.default_rng(args.seed)
    draws = np.empty((args.iterations, len(METRICS)))
    for iteration in range(args.iterations):
        selected = rng.choice(unique_groups, len(unique_groups), replace=True)
        take = np.concatenate([groups[group] for group in selected])
        assert np.count_nonzero(y[take] == 0) == np.count_nonzero(y[take] == 1)
        draws[iteration] = measures(y[take], scores[take], alarm[take], kinds[take], pca[take])
    assert np.isfinite(draws).all()
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    intervals = [dict(metric=key, estimate=float(point[i]), lower_95=float(lower[i]),
                      upper_95=float(upper[i]), resampling_unit='patient_device_group',
                      groups=len(groups), iterations=args.iterations)
                 for i, key in enumerate(METRICS)]
    with (args.output / 'selected_model_confidence.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(intervals[0]))
        writer.writeheader()
        writer.writerows(intervals)
    verification = dict(model='LOF', neighbors=50, threshold=threshold, test_patients=150,
                        patient_device_groups=148, reference_windows=877, injected_windows=877,
                        seed=args.seed, iterations=args.iterations, synthetic_seed=111003,
                        method='cluster percentile bootstrap, 2.5th and 97.5th percentiles',
                        same_group_draw_for_all_models=True, reference_injected_pairs_preserved=True,
                        point_estimates_match_saved_results=True, clinical_performance_evaluated=False,
                        source_zip_sha256=audit['source_zip_sha256'],
                        preprocessing_csv_sha256=sha256(args.preprocessed_csv),
                        lof_scores_sha256=sha256(args.scores / 'lof_test.npz'),
                        pca_scores_sha256=sha256(args.scores / 'pca_test.npz'),
                        script_sha256=sha256(__file__))
    (args.output / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    make_figure(args.output, intervals, args.iterations, len(groups))
    print(json.dumps({'verification': verification, 'intervals': intervals}, ensure_ascii=False))


def make_figure(output, intervals, iterations, group_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
    for ax, rows, names in [(axes[0], intervals[:4], ['AP', 'ROC AUC', 'F1', 'Precision']),
                            (axes[1], intervals[4:10], ['Injected recall', 'Reference alarm rate', 'Injected miss rate', 'Spike recall', 'Level-shift recall', 'Stuck recall'])]:
        for i, entry in enumerate(rows):
            ax.plot([entry['lower_95'], entry['upper_95']], [i, i], color='#19758a', linewidth=3)
            ax.scatter(entry['estimate'], i, color='#102a43', zorder=3)
        ax.set_yticks(range(len(rows)), names)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel('Estimate and exploratory 95% interval')
    axes[0].set_xlim(.70, .94)
    axes[1].set_xlim(0, 1.04)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'LOF k=50 | {group_count} patient/device groups | {iterations:,} bootstrap resamples')
    fig.savefig(output / 'confidence_intervals.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
