"""Evaluate a previously fitted local model. This command never trains or tunes."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def features(motion, mask, improved):
    if motion.ndim != 2 or motion.shape != mask.shape or motion.shape[1] != 30:
        raise ValueError('Expected matching (N, 30) motion and observation mask.')
    if not np.isfinite(motion[mask]).all():
        raise ValueError('Non-finite observed motion.')
    result = []
    for x, m in zip(motion.astype(float), mask):
        observed = x[m]
        changes = np.abs(np.diff(x))[m[:-1] & m[1:]]
        if len(observed) < 24 or not len(changes):
            raise ValueError('Insufficient observed motion.')
        q25, q75 = np.quantile(observed, [.25, .75])
        row = [observed.mean(), observed.std(ddof=0), observed.max(), q75-q25,
               changes.mean(), changes.max()]
        if improved:
            triples = m[:-2] & m[1:-1] & m[2:]
            peak = np.abs(x[1:-1]-(x[:-2]+x[2:])/2)[triples].max()
            left = x[:15][m[:15]]
            right = x[15:][m[15:]]
            half = abs(np.median(left)-np.median(right)) if min(len(left),len(right))>=8 else np.nan
            row += [peak, half]
        result.append(row)
    return np.asarray(result)


def metrics(y, scores, threshold, subset):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores>=threshold, labels=[0,1]).ravel())
    return dict(subset=subset, n=len(y), tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                f1=2*tp/max(2*tp+fp+fn,1), average_precision=average_precision_score(y,scores),
                roc_auc=roc_auc_score(y,scores), reference_alarm_rate=fp/(tn+fp),
                injected_miss_rate=fn/(tp+fn), threshold=threshold)


def run(dataset, model_path, mode):
    protocol = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    if digest(dataset/'test_evaluation.npz') != protocol['dataset_sha256']:
        raise ValueError('Test NPZ differs from the recorded common dataset.')
    expected = protocol['baseline_model_sha256' if mode=='baseline' else 'improved_model_sha256']
    if digest(model_path) != expected:
        raise ValueError('Model is not the recorded fitted snapshot.')
    meta = pd.read_csv(dataset/'test_metadata.csv', float_precision='round_trip')
    with np.load(dataset/'test_evaluation.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(meta.sample_id, z['sample_ids'])
        np.testing.assert_array_equal(meta.window_id, z['window_ids'])
        np.testing.assert_array_equal(meta.pair_id, z['pair_ids'])
        np.testing.assert_array_equal(meta.experiment_label, z['y_experiment'])
        keep = meta.evaluation_role.eq('primary').to_numpy()
        y = z['y_experiment'][keep]
        motion = z['X_raw'][keep,:,0].astype(float)
        mask = z['feature_mask'][keep,:,0].astype(bool)
    if len(y)!=570 or np.sum(y==0)!=285 or np.sum(y==1)!=285:
        raise ValueError('Expected 570 primary samples, balanced 285 + 285.')
    primary = meta.loc[keep].reset_index(drop=True)
    for _, pair in primary.groupby('pair_id'):
        if len(pair)!=2 or set(pair.experiment_label)!={0,1}:
            raise ValueError('Invalid original/transformed pair.')
    values = features(motion, mask, mode=='improved')
    placeholder = motion.copy()
    placeholder[~mask] = np.nan
    np.testing.assert_allclose(values, features(placeholder,mask,mode=='improved'), equal_nan=True)
    # Only load a trusted local joblib supplied by the model owner.
    bundle = joblib.load(model_path)
    estimator = bundle['estimator'] if mode=='baseline' else bundle['model']
    if mode=='improved' and bundle['columns']!=list(range(8)):
        raise ValueError('Expected the Validation-selected eight-feature configuration.')
    scores = -estimator.score_samples(bundle['transform'].transform(values))
    threshold = protocol['baseline_threshold' if mode=='baseline' else 'improved_threshold']
    rows = [metrics(y,scores,threshold,'primary')]
    for kind in sorted(primary.paired_transformation_type.unique()):
        take = primary.paired_transformation_type.eq(kind).to_numpy()
        rows.append(metrics(y[take],scores[take],threshold,kind))
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='Repository-root shared_test_dataset folder')
    parser.add_argument('--model', type=Path, required=True, help='Previously fitted trusted local joblib')
    parser.add_argument('--mode', choices=['baseline','improved'], default='baseline')
    parser.add_argument('--output', type=Path, default=Path('reevaluated_metrics.csv'))
    args = parser.parse_args()
    result = run(args.dataset,args.model,args.mode)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False)
    print(result.to_string(index=False))
