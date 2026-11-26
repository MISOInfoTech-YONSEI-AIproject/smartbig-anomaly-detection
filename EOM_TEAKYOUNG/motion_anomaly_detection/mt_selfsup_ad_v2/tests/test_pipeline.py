"""Automated pytest suite verifying mask safety, zero train/val/test leakage, and models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import (
    DEFAULT_CSV_PATH,
    GRUDHybridConfig,
    MaskedPCAConfig,
    MTSelfSupConfig,
    SAITSConfig,
    SelfSupConfig,
)
from src.data.model_input import (
    PatientBatch,
    compute_time_deltas,
    fit_scaler,
    load_patient_sequences,
    load_sequences,
    load_table,
    stitch_window_scores,
)
from src.data.synthetic_anomalies import (
    OOD_SCENARIO_NAMES,
    augment_batch_selfsup_v2,
    inject_unseen_ood_benchmark,
    inject_validation_benchmark,
)
from src.eval.metrics import (
    compute_confusion_summary,
    compute_point_metrics,
    compute_vus_pr,
    find_best_f1_threshold,
)
from src.models import (
    GRUDHybridAD,
    IsolationForestBaseline,
    MaskedPCADetector,
    MixedTypeMaskedLoss,
    MTSelfSupAD,
    OneClassSVMBaseline,
    PerChannelRobustScorer,
    ProposedEnsembleConfig,
    ProposedMGAEnsemble,
    SAITSMaskedAD,
    SelfSupAnomalyDetector,
    StatZScoreBaseline,
    VanillaLSTMAEBaseline,
    VanillaPCABaseline,
    VanillaTransformerAEBaseline,
    build_semantic_feature_groups,
)


def _make_tiny_table(n_patients_per_split: int = 4, seq_len: int = 180, n_features: int = 13):
    rng = np.random.default_rng(7)
    splits_list = ["train", "validation", "test"]
    n_p = n_patients_per_split * len(splits_list)
    n_rows = n_p * seq_len

    values = np.zeros((n_rows, n_features), dtype=np.float32)
    masks = (rng.random((n_rows, n_features)) > 0.2).astype(np.float32)
    # Continuous cols 0..4
    values[:, :5] = rng.normal(0.0, 1.0, size=(n_rows, 5)).astype(np.float32)
    # Binary cols 5..12
    values[:, 5:] = (rng.random((n_rows, n_features - 5)) > 0.7).astype(np.float32)
    values = np.where(masks > 0.5, values, np.nan)

    splits = np.repeat(
        np.concatenate([np.full(n_patients_per_split, sp) for sp in splits_list]), seq_len
    )
    pids = np.repeat(np.array([f"P{i:05d}" for i in range(n_p)]), seq_len)
    sids = np.repeat(np.array([f"seq_{i:06d}" for i in range(n_p)]), seq_len)
    rids = np.array([f"obs_{i:07d}" for i in range(n_rows)])
    ts = np.tile(np.array([f"2026-06-01 00:{t//60:02d}:{t%60:02d}" for t in range(seq_len)]), n_p)

    # Inject huge outlier ONLY into validation & test to prove train scaler ignores them
    val_mask = splits == "validation"
    values[val_mask, 0] = 99999.0
    masks[val_mask, 0] = 1.0

    import pandas as pd

    feature_names = [
        "motion_index",
        "motion_ma3",
        "motion_residual_ma3",
        "motion_delta1",
        "immobility_raw",
        "presence",
        "exit_flag",
        "posture_supine",
        "posture_left_lateral",
        "posture_right_lateral",
        "posture_prone",
        "posture_sitting",
        "posture_standing",
    ]
    meta_df = pd.DataFrame({"row_id": rids, "patient_id": pids, "split": splits})
    return {
        "values": values,
        "masks": masks,
        "splits": splits,
        "patient_ids": pids,
        "sequence_ids": sids,
        "row_ids": rids,
        "timestamps": ts,
        "feature_names": feature_names,
        "continuous_idx": [0, 1, 2, 3, 4],
        "binary_idx": [5, 6, 7, 8, 9, 10, 11, 12],
        "poor_negative_masked_count": 0,
        "meta_df": meta_df,
        "n_rows": n_rows,
        "n_patients": n_p,
        "seq_len": seq_len,
    }


def test_scaler_no_leakage_and_binary_preserved():
    table = _make_tiny_table()
    scaler = fit_scaler(
        table["values"],
        table["masks"],
        table["splits"],
        table["feature_names"],
        table["continuous_idx"],
    )
    # Train values have N(0, 1); validation has 99999.0. Mean must stay near 0.
    assert abs(float(scaler.mean[0])) < 0.2
    assert float(scaler.std[0]) < 2.0

    pb_tr = load_patient_sequences(table, scaler, split="train", norm_mode="global")
    assert pb_tr.X.shape == (4, 180, 13)
    # Missing locations must be strictly 0.0
    assert np.all(pb_tr.X[pb_tr.mask == 0.0] == 0.0)
    # Observed binary locations stay strictly {0.0, 1.0}
    bin_obs = pb_tr.X[:, :, pb_tr.binary_idx][pb_tr.mask[:, :, pb_tr.binary_idx] > 0.5]
    assert set(np.unique(bin_obs).tolist()).issubset({0.0, 1.0})


def test_hybrid_instance_low_obs_fallback():
    table = _make_tiny_table()
    # Give patient 0 only 2 observations of motion_index (below min_patient_obs=10)
    table["masks"][:180, 0] = 0.0
    table["values"][:180, 0] = np.nan
    table["masks"][0, 0] = 1.0
    table["values"][0, 0] = 50.0
    table["masks"][1, 0] = 1.0
    table["values"][1, 0] = 50.0

    scaler = fit_scaler(
        table["values"],
        table["masks"],
        table["splits"],
        table["feature_names"],
        table["continuous_idx"],
    )
    pb = load_patient_sequences(
        table, scaler, split="train", norm_mode="hybrid_instance", min_patient_obs=10
    )
    # Because obs count < 10, patient 0 fell back to train median (~0), not centering at 50.0!
    expected = (50.0 - float(scaler.median[0])) / float(scaler.std[0])
    assert np.isclose(float(pb.X[0, 0, 0]), expected, atol=1e-4)
    assert abs(float(pb.X[0, 0, 0])) > 10.0


def test_windowing_and_stitch_roundtrip():
    table = _make_tiny_table()
    scaler = fit_scaler(
        table["values"],
        table["masks"],
        table["splits"],
        table["feature_names"],
        table["continuous_idx"],
    )
    pb = load_patient_sequences(table, scaler, split="train", norm_mode="global")
    wb30 = load_sequences(pb, window_size=30, stride=30)
    assert wb30.X.shape == (4 * 6, 30, 13)

    wb15 = load_sequences(pb, window_size=30, stride=15)
    assert wb15.X.shape == (4 * 11, 30, 13)
    stitched = stitch_window_scores(
        wb15.X, wb15.patient_indices, wb15.start_steps, n_patients=4, seq_len=180
    )
    assert np.allclose(stitched, pb.X, atol=1e-6)


def test_mixed_type_masked_loss_zero_grad_on_missing():
    loss_fn = MixedTypeMaskedLoss(continuous_idx=[0, 1], binary_idx=[2, 3])
    pred = torch.randn(2, 5, 4, requires_grad=True)
    target = torch.zeros(2, 5, 4)
    target[:, :, 2:] = 1.0
    mask = torch.tensor(
        [
            [[1, 0, 1, 0]] * 5,
            [[0, 1, 0, 1]] * 5,
        ],
        dtype=torch.float32,
    )
    loss = loss_fn(pred, target, mask)
    loss.backward()
    assert pred.grad is not None
    assert torch.all(pred.grad[mask == 0] == 0.0)
    assert torch.all(pred.grad[mask == 1] != 0.0)


def test_all_four_models_and_metrics_end_to_end():
    table = _make_tiny_table(n_patients_per_split=6)
    # Remove synthetic 99999 outlier so tiny batch mimics normal val
    table["values"][table["splits"] == "validation", 0] = 0.2
    scaler = fit_scaler(
        table["values"],
        table["masks"],
        table["splits"],
        table["feature_names"],
        table["continuous_idx"],
    )
    pb_tr = load_patient_sequences(table, scaler, split="train", norm_mode="global")
    pb_va = load_patient_sequences(table, scaler, split="validation", norm_mode="global")

    device = torch.device("cpu")
    detectors = [
        MaskedPCADetector(pb_tr.continuous_idx, pb_tr.binary_idx, MaskedPCAConfig(n_components=4)),
        SAITSMaskedAD(
            13, pb_tr.continuous_idx, pb_tr.binary_idx, device, SAITSConfig(epochs=2, batch_size=16)
        ),
        GRUDHybridAD(
            13, pb_tr.continuous_idx, pb_tr.binary_idx, device, GRUDHybridConfig(epochs=2, batch_size=4)
        ),
        SelfSupAnomalyDetector(
            13, pb_tr.continuous_idx, pb_tr.binary_idx, device, SelfSupConfig(epochs=2, batch_size=16)
        ),
    ]

    for det in detectors:
        det.fit(pb_tr, val_batch=pb_va, seed=42)
        out = det.score_patients(pb_va)
        scores = out["scores"]
        assert scores.shape == (6, 180)
        assert np.isfinite(scores).all()
        assert np.std(scores) > 1e-6

    bench = inject_validation_benchmark(
        pb_va.X, pb_va.mask, pb_va.deltas, pb_va.feature_names, pb_va.continuous_idx, pb_va.binary_idx
    )
    comb = bench.scenarios["combined"]
    # Verify synthetic benchmark never fabricated nonzero values at missing positions
    assert np.all(comb["X"][comb["mask"] == 0.0] == 0.0)

    s_perfect = comb["y_true"].astype(np.float32)
    vus = compute_vus_pr(comb["y_true"], s_perfect, max_buffer=3)
    pt = compute_point_metrics(comb["y_true"], s_perfect)
    assert vus > 0.99
    assert pt["pr_auc"] > 0.99


def test_robust_scorer_rare_binary_no_explosion():
    rng = np.random.default_rng(123)
    n = 2000
    errors = np.where(rng.random((n, 1)) < 0.93, 0.05, 2.5).astype(np.float32)
    masks = np.ones((n, 1), dtype=np.float32)
    scorer = PerChannelRobustScorer().fit(errors, masks)
    _, channel_z = scorer.score(np.array([[2.5]], dtype=np.float32), np.ones((1, 1), dtype=np.float32))
    assert float(channel_z[0, 0]) <= 2.0


def test_confusion_summary_and_threshold():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.3])
    th = find_best_f1_threshold(y_true, scores)
    cm = compute_confusion_summary(y_true, scores, th)
    assert cm["tp"] == 3
    assert cm["fp"] == 0
    assert cm["fn"] == 0
    assert cm["tn"] == 5
    assert np.isclose(cm["precision"], 1.0)
    assert np.isclose(cm["recall"], 1.0)
    assert np.isclose(cm["f1"], 1.0)
    assert np.isclose(cm["specificity"], 1.0)
    assert np.isclose(cm["alert_rate"], 3 / 8)


def test_semantic_group_scorer_prevents_rare_binary_domination():
    rng = np.random.default_rng(11)
    # 5 features: 2 continuous, 3 posture binary (one with 0.26% rare spikes)
    n_p, seq_len, n_f = 10, 180, 5
    errors = rng.uniform(0.0, 0.2, size=(n_p, seq_len, n_f)).astype(np.float32)
    # Simulate rare posture_standing (col 4) having 0.26% normal errors ~ 1.0
    rare = rng.random((n_p, seq_len)) < 0.0026
    errors[:, :, 4] = np.where(rare, 1.0, 0.01)
    masks = np.ones((n_p, seq_len, n_f), dtype=np.float32)
    fnames = ["motion_index", "immobility_raw", "posture_supine", "posture_sitting", "posture_standing"]
    groups = build_semantic_feature_groups(fnames)
    assert len(groups["posture"]) == 3

    scorer = PerChannelRobustScorer(
        scale_quantile=0.99, min_binary_scale=0.5, binary_idx=[2, 3, 4], feature_groups=groups, max_weight=0.15
    ).fit(errors, masks)
    scores, ch_z = scorer.score(errors, masks)
    # Rare 1.0 error in binary col 4 must be scaled down (<= 2.0, NOT saturating at max_z=8.0)
    assert float(ch_z[:, :, 4].max()) <= 2.1
    assert float(scores.max()) < 2.0


def test_proposed_ensemble_inductive_and_multi_horizon():
    table = _make_tiny_table(n_patients_per_split=6)
    table["values"][table["splits"] == "validation", 0] = 0.2
    scaler = fit_scaler(
        table["values"], table["masks"], table["splits"], table["feature_names"], table["continuous_idx"]
    )
    pb_tr = load_patient_sequences(table, scaler, split="train", norm_mode="hybrid_instance")
    pb_va = load_patient_sequences(table, scaler, split="validation", norm_mode="hybrid_instance")

    ens = ProposedMGAEnsemble(
        feature_names=pb_tr.feature_names,
        continuous_idx=pb_tr.continuous_idx,
        binary_idx=pb_tr.binary_idx,
        device=torch.device("cpu"),
        pca_config=MaskedPCAConfig(n_components=4),
        grud_config=GRUDHybridConfig(epochs=2, batch_size=4, forecast5_weight=0.3),
        ens_config=ProposedEnsembleConfig(w_pca=0.70, ema_alpha=0.70),
    )
    ens.fit(pb_tr, val_batch=pb_va, seed=42)
    out_all = ens.score_patients(pb_va)
    assert out_all["scores"].shape == (6, 180)
    assert np.isfinite(out_all["scores"]).all()
    # Inductive guarantee: scoring patient 0 alone must match scoring all 6 patients!
    s_single, _ = ens.score_sequences(pb_va.X[:1], pb_va.mask[:1], pb_va.deltas[:1])
    assert np.allclose(s_single[0], out_all["scores"][0], atol=1e-6)


def test_six_basic_baselines_end_to_end():
    table = _make_tiny_table(n_patients_per_split=4)
    table["values"][table["splits"] == "validation", 0] = 0.2
    scaler = fit_scaler(
        table["values"], table["masks"], table["splits"], table["feature_names"], table["continuous_idx"]
    )
    pb_tr = load_patient_sequences(table, scaler, split="train", norm_mode="global")
    pb_va = load_patient_sequences(table, scaler, split="validation", norm_mode="global")
    dev = torch.device("cpu")

    baselines = [
        StatZScoreBaseline(),
        IsolationForestBaseline(n_estimators=20, max_samples=64),
        OneClassSVMBaseline(n_components=20),
        VanillaPCABaseline(n_components=4),
        VanillaLSTMAEBaseline(13, dev, epochs=2),
        VanillaTransformerAEBaseline(13, dev, epochs=2),
    ]
    for b in baselines:
        b.fit(pb_tr, val_batch=pb_va, seed=42)
        s = b.score_patients(pb_va)["scores"]
        assert s.shape == (4, 180)
        assert np.isfinite(s).all()
        assert np.std(s) > 1e-6


@pytest.mark.skipif(not DEFAULT_CSV_PATH.exists(), reason="Real dataset CSV not present")
def test_real_csv_invariants_and_poor_negative_masking():
    table_a = load_table(DEFAULT_CSV_PATH, track="track_a_core13", mask_poor_negative_gateway=True)
    assert table_a["n_rows"] == 180000
    assert table_a["n_patients"] == 1000
    assert table_a["poor_negative_masked_count"] == 0

    table_b = load_table(DEFAULT_CSV_PATH, track="track_b_gw16", mask_poor_negative_gateway=True)
    assert table_b["poor_negative_masked_count"] == 29

    scaler_a = fit_scaler(
        table_a["values"],
        table_a["masks"],
        table_a["splits"],
        table_a["feature_names"],
        table_a["continuous_idx"],
    )
    pb_tr = load_patient_sequences(table_a, scaler_a, split="train", norm_mode="global")
    wb_tr = load_sequences(pb_tr, window_size=30, stride=30)
    assert pb_tr.X.shape == (700, 180, 13)
    assert wb_tr.X.shape == (4200, 30, 13)
    assert compute_time_deltas(pb_tr.mask).shape == (700, 180, 13)


def test_selfsup_v2_augmentation_and_unseen_ood():
    table = _make_tiny_table(n_patients_per_split=6)
    table["values"][table["splits"] == "validation", 0] = 0.2
    scaler = fit_scaler(
        table["values"], table["masks"], table["splits"], table["feature_names"], table["continuous_idx"]
    )
    pb_va = load_patient_sequences(table, scaler, split="validation", norm_mode="hybrid_instance")
    wb = load_sequences(pb_va, window_size=60, stride=30)

    rng = np.random.default_rng(7)
    X_aug, M_aug, Y_step, Y_ch = augment_batch_selfsup_v2(
        wb.X, wb.mask, wb.continuous_idx, wb.binary_idx, anomaly_prob=0.8, rng=rng
    )
    assert X_aug.shape == wb.X.shape
    assert Y_step.shape == wb.X.shape[:2]
    assert Y_ch.shape == wb.X.shape
    assert np.all(X_aug[M_aug == 0.0] == 0.0)
    assert np.all(Y_ch[M_aug == 0.0] == 0.0)
    assert float(Y_step.sum()) > 0.0

    # Allowed types filtering works cleanly
    X_f, M_f, Y_sf, Y_cf = augment_batch_selfsup_v2(
        wb.X, wb.mask, wb.continuous_idx, wb.binary_idx, anomaly_prob=0.8, allowed_types=(4, 5), rng=rng
    )
    assert np.all(X_f[M_f == 0.0] == 0.0)
    assert float(Y_sf.sum()) > 0.0 and float(Y_cf.sum()) > 0.0

    ood = inject_unseen_ood_benchmark(
        pb_va.X, pb_va.mask, pb_va.deltas, pb_va.feature_names, pb_va.continuous_idx, pb_va.binary_idx, seed=77
    )
    for sc in OOD_SCENARIO_NAMES:
        assert sc in ood.scenarios
        assert np.all(ood.scenarios[sc]["X"][ood.scenarios[sc]["mask"] == 0.0] == 0.0)
    comb = ood.scenarios["combined_ood"]
    assert np.all(comb["X"][comb["mask"] == 0.0] == 0.0)
    assert int(comb["y_true"].sum()) > 0
    assert int(comb["y_ch_true"].sum()) > 0


def test_mt_selfsup_v2_inductive_and_bundle_roundtrip(tmp_path):
    table = _make_tiny_table(n_patients_per_split=6)
    table["values"][table["splits"] == "validation", 0] = 0.2
    scaler = fit_scaler(
        table["values"], table["masks"], table["splits"], table["feature_names"], table["continuous_idx"]
    )
    pb_tr = load_patient_sequences(table, scaler, split="train", norm_mode="hybrid_instance")
    pb_va = load_patient_sequences(table, scaler, split="validation", norm_mode="hybrid_instance")

    cfg = MTSelfSupConfig(
        window_size=60,
        train_stride=30,
        eval_stride=30,
        d_model=32,  # deliberately not divisible by 3 to verify stem split guard
        n_heads=4,
        d_ff=64,
        n_layers=2,
        epochs=2,
        batch_size=8,
    )
    det = MTSelfSupAD(
        n_features=13,
        continuous_idx=pb_tr.continuous_idx,
        binary_idx=pb_tr.binary_idx,
        device=torch.device("cpu"),
        config=cfg,
        feature_names=pb_tr.feature_names,
    )
    det.fit(pb_tr, val_batch=pb_va, seed=42)
    out = det.score_patients(pb_va)
    scores = out["scores"]
    ch_z = out["channel_z"]
    assert out["has_channel_attribution"] is True
    assert scores.shape == (6, 180)
    assert ch_z.shape == (6, 180, 13)
    assert np.isfinite(scores).all() and np.isfinite(ch_z).all()
    assert np.std(scores) > 1e-6

    # Inductive invariance: scoring patient 0 alone equals scoring inside full batch
    s_one, cz_one = det.score_sequences(pb_va.X[:1], pb_va.mask[:1], pb_va.deltas[:1])
    assert np.allclose(s_one[0], scores[0], atol=1e-5)
    assert np.allclose(cz_one[0], ch_z[0], atol=1e-5)

    # Single-file bundle save/load roundtrip
    bundle_path = tmp_path / "mt_selfsup_v2_test.pt"
    det.save_bundle(bundle_path, scaler=scaler, extra_meta={"val_p95": 1.25})
    det2, scaler2, meta2 = MTSelfSupAD.load_bundle(bundle_path, device=torch.device("cpu"))
    assert scaler2 is not None and np.allclose(scaler2.std, scaler.std)
    assert meta2["val_p95"] == 1.25
    s_reloaded, cz_reloaded = det2.score_sequences(pb_va.X, pb_va.mask, pb_va.deltas)
    assert np.allclose(s_reloaded, scores, atol=1e-5)
    assert np.allclose(cz_reloaded, ch_z, atol=1e-5)
