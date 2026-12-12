"""Explicit test-only entry points for synthetic evaluation fixtures.

This module is intended for automated tests. Production application and upload
code must use the public runner functions, which reject bundles whose
self-reported origin is ``synthetic_test``.
"""

from __future__ import annotations

from pathlib import Path

from evaluation.averitec import AVeriTeCEvaluationResult, _run_averitec_classification_impl
from evaluation.runner import (
    EvaluationRunResult,
    MetricConfig,
    _run_evaluation_impl,
    _run_snapshot_evaluation_impl,
    _synthetic_test_context,
)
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
    with _synthetic_test_context():
        return _run_evaluation_impl(
            dataset_path,
            manifest,
            predictions_path,
            split=split,
            metric_config=metric_config,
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


def run_synthetic_snapshot_evaluation_for_tests(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
) -> EvaluationRunResult:
    """Exercise snapshot evaluation with explicitly marked synthetic test inputs.

    This helper is isolated from production entry points and does not confer
    eligibility or approval on any dataset used outside a test.
    """
    with _synthetic_test_context():
        result = _run_snapshot_evaluation_impl(
            snapshot_directory,
            predictions_path,
            split=split,
            metric_config=metric_config,
        )
    if not isinstance(result, EvaluationRunResult):
        raise ValueError("Synthetic snapshot helper supports AI-specific test fixtures only.")
    return result


def create_synthetic_final_test_authorization_for_tests(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    validation_result_path: str | Path,
    *,
    approved_by: str,
    purpose: str,
    approval_reason: str,
    validation_selection_rationale: str,
    metric_config: MetricConfig = MetricConfig(),
    model_artifact_path: str | Path | None = None,
):
    """Build authorization-shaped metadata for synthetic fixtures only."""
    from evaluation.final_test import _make_authorization

    with _synthetic_test_context():
        return _make_authorization(
            snapshot_directory,
            predictions_path,
            validation_result_path,
            approved_by=approved_by,
            purpose=purpose,
            approval_reason=approval_reason,
            validation_selection_rationale=validation_selection_rationale,
            validation_result_attested_by="synthetic test helper",
            validation_result_attestation="Synthetic fixture validation output; not a genuine evaluation.",
            metric_config=metric_config,
            model_artifact_path=model_artifact_path,
        )


def run_synthetic_final_test_for_tests(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    authorization_path: str | Path,
    validation_result_path: str | Path,
    *,
    metric_config: MetricConfig,
    ledger_path: str | Path,
    ledger_head_path: str | Path,
) -> EvaluationRunResult:
    """Exercise final-test flow only with explicit synthetic fixtures/temp ledgers."""
    import evaluation.final_test as final_test

    with _synthetic_test_context():
        with final_test._synthetic_ledger_override(ledger_path, ledger_head_path):
            result = final_test._run_final_test(
                snapshot_directory,
                predictions_path,
                authorization_path,
                validation_result_path,
                metric_config=metric_config,
            )
    if not isinstance(result, EvaluationRunResult):
        raise ValueError("Synthetic final-test helper supports AI-specific fixtures only.")
    return result
