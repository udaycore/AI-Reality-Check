"""Explicit test-only entry points for synthetic evaluation fixtures.

This module is intended for automated tests. Production application and upload
code must use the public runner functions, which reject bundles whose
self-reported origin is ``synthetic_test``.
"""

from __future__ import annotations

from pathlib import Path

from evaluation.averitec import AVeriTeCEvaluationResult, _run_averitec_classification_impl
from evaluation.runner import EvaluationRunResult, MetricConfig, _run_evaluation_impl
from evaluation.schema import DatasetManifest, EvaluationSplit


def run_synthetic_evaluation_for_tests(
    dataset_path: str | Path,
    manifest: DatasetManifest,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
) -> EvaluationRunResult:
    """Evaluate an explicitly synthetic fixture through the real runner.

    The prediction bundle must declare ``synthetic_test``. This API is kept in
    a separate module and is never imported by the Streamlit application.
    """
    return _run_evaluation_impl(
        dataset_path,
        manifest,
        predictions_path,
        split=split,
        metric_config=metric_config,
        _allow_synthetic_test_fixture=True,
    )


def run_synthetic_averitec_classification_for_tests(
    train_path: str | Path,
    dev_path: str | Path,
    manifest: DatasetManifest,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
) -> AVeriTeCEvaluationResult:
    """Run classification metrics over an explicitly test-only AVeriTeC fixture."""
    return _run_averitec_classification_impl(
        train_path,
        dev_path,
        manifest,
        predictions_path,
        split=split,
        _allow_synthetic_test_fixture=True,
    )
