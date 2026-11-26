"""Evaluation metrics, rank aggregation, and clinical/diagnostic reporting."""

from src.eval.metrics import (
    compute_point_metrics,
    compute_vus_pr,
    compute_missingness_correlation,
    rank_aggregate,
    find_best_f1_threshold,
    compute_confusion_summary,
)
from src.eval.diagnostics import (
    compute_reference_enrichment,
    extract_clinical_review_candidates,
    plot_eda_overview,
    plot_model_comparison,
    plot_top_anomaly_timelines,
    plot_reference_enrichment,
    plot_confusion_matrices,
)

__all__ = [
    "compute_point_metrics",
    "compute_vus_pr",
    "compute_missingness_correlation",
    "rank_aggregate",
    "find_best_f1_threshold",
    "compute_confusion_summary",
    "compute_reference_enrichment",
    "extract_clinical_review_candidates",
    "plot_eda_overview",
    "plot_model_comparison",
    "plot_top_anomaly_timelines",
    "plot_reference_enrichment",
    "plot_confusion_matrices",
]
