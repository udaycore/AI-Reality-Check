"""Deterministic orchestration for local evaluation prediction bundles.

The runner only joins supplied predictions to a local validated dataset and calls
the existing metric functions. It never loads a model or performs inference.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping

from evaluation.data_loader import LoadedEvaluationDataset, load_evaluation_dataset
from evaluation.metrics import (
    ClassificationMetrics,
    EvidenceAttributionMetrics,
    InsufficientEvidenceMetrics,
    RetrievalMetrics,
    classification_metrics,
    evidence_attribution_metrics,
    insufficient_evidence_metrics,
    retrieval_metrics,
)
from evaluation.predictions import (
    PredictionBundle,
    PredictionRecord,
    SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION,
    load_prediction_bundle,
)
from evaluation.schema import (
    DatasetFamily,
    DatasetManifest,
    EligibilityStatus,
    EvaluationExample,
    EvaluationSplit,
    FinalVerdict,
    NliLabel,
    require_disagreement_adjudication,
)
from evaluation.splits import SplitValidationError, validate_split_leakage
from evaluation.snapshots import SnapshotError, VerifiedSnapshotDataset, load_verified_snapshot


class EvaluationRunError(ValueError):
    """Raised when dataset, split, or prediction inputs cannot form a valid run."""


class PredictionAlignmentError(EvaluationRunError):
    """Prediction IDs do not exactly match the requested dataset split."""

    def __init__(
        self,
        *,
        expected_ids: tuple[str, ...],
        matched_ids: tuple[str, ...],
        missing_ids: tuple[str, ...],
        unexpected_ids: tuple[str, ...],
    ) -> None:
        self.expected_ids = expected_ids
        self.expected_count = len(expected_ids)
        self.matched_ids = matched_ids
        self.matched_count = len(matched_ids)
        self.missing_ids = missing_ids
        self.unexpected_ids = unexpected_ids
        self.coverage = self.matched_count / self.expected_count if self.expected_count else None
        super().__init__(
            "Prediction IDs must exactly match the selected split; "
            f"matched {self.matched_count}/{self.expected_count}, "
            f"missing={list(missing_ids)}, unexpected={list(unexpected_ids)}."
        )


_SYNTHETIC_TEST_CONTEXT: ContextVar[bool] = ContextVar(
    "ai_reality_check_synthetic_test_context", default=False
)
_FINAL_TEST_ATTEMPT_CONTEXT: ContextVar[Any | None] = ContextVar(
    "ai_reality_check_final_test_attempt", default=None
)


@contextmanager
def _synthetic_test_context():
    """Explicit context used only by evaluation.testing synthetic fixture helpers."""
    token = _SYNTHETIC_TEST_CONTEXT.set(True)
    try:
        yield
    finally:
        _SYNTHETIC_TEST_CONTEXT.reset(token)


def _in_synthetic_test_context() -> bool:
    return _SYNTHETIC_TEST_CONTEXT.get()


@contextmanager
def _final_test_attempt_context(attempt: Any):
    """Install an internal final-test attempt for the scoring call only."""
    token = _FINAL_TEST_ATTEMPT_CONTEXT.set(attempt)
    try:
        yield
    finally:
        _FINAL_TEST_ATTEMPT_CONTEXT.reset(token)


def _has_final_test_attempt() -> bool:
    return _FINAL_TEST_ATTEMPT_CONTEXT.get() is not None


def _current_final_test_attempt() -> Any | None:
    return _FINAL_TEST_ATTEMPT_CONTEXT.get()


def _consume_final_test_attempt(context: Mapping[str, Any]) -> Mapping[str, Any]:
    """Consume the active authorization through the fixed production ledger."""
    attempt = _FINAL_TEST_ATTEMPT_CONTEXT.get()
    if attempt is None:
        raise EvaluationRunError("Test scoring requires an active single-use authorization attempt.")
    from evaluation.final_test import _consume_final_test_attempt as consume

    return consume(attempt, context)


@dataclass(frozen=True, slots=True)
class MetricConfig:
    """Retrieval cutoffs; other metric definitions are fixed by evaluation.metrics."""

    precision_k: int = 5
    recall_k: int = 5
    mrr_k: int = 10

    def __post_init__(self) -> None:
        for name in ("precision_k", "recall_k", "mrr_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class NliEvaluationMetrics:
    classification: ClassificationMetrics
    gold_pair_count: int
    scored_pair_count: int
    missing_prediction_count: int
    unscored_prediction_count: int
    unannotated_retrieved_evidence_count: int


@dataclass(frozen=True, slots=True)
class EvaluationRunResult:
    """Machine-readable result values plus run and dataset provenance."""

    run: Mapping[str, Any]
    dataset: Mapping[str, Any]
    predictions: Mapping[str, Any]
    counts: Mapping[str, int]
    retrieval: RetrievalMetrics
    final_verdict: ClassificationMetrics
    gold_pair_nli: NliEvaluationMetrics
    retrieved_nli: NliEvaluationMetrics
    insufficient_evidence: InsufficientEvidenceMetrics
    evidence_attribution: EvidenceAttributionMetrics

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible result while preserving undefined metric reasons."""
        return _json_value({
            "result_schema_version": 1,
            "run": self.run,
            "dataset": self.dataset,
            "predictions": self.predictions,
            "counts": self.counts,
            "metrics": {
                "retrieval": self.retrieval,
                "final_verdict": self.final_verdict,
                "gold_pair_nli": self.gold_pair_nli,
                "retrieved_nli": self.retrieved_nli,
                "insufficient_evidence": self.insufficient_evidence,
                "evidence_attribution": self.evidence_attribution,
            },
        })

    def to_json(self) -> str:
        """Serialize with stable key order; the run timestamp remains actual and variable."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        ) + "\n"


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise EvaluationRunError("Result objects may only contain string mapping keys.")
        return {key: _json_value(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise EvaluationRunError("Non-finite values cannot be written to an evaluation result.")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise EvaluationRunError(f"Unsupported result value type: {type(value).__name__}.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise EvaluationRunError(f"Could not hash local file {path}: {exc}") from exc
    return digest.hexdigest()


def _requested_split(value: EvaluationSplit | str) -> EvaluationSplit:
    if isinstance(value, EvaluationSplit):
        return value
    if not isinstance(value, str):
        raise EvaluationRunError("An explicit EvaluationSplit is required.")
    try:
        return EvaluationSplit(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in EvaluationSplit)
        raise EvaluationRunError(f"split must be one of: {allowed}.") from exc


def _prediction_index(
    bundle: PredictionBundle,
    selected: tuple[EvaluationExample, ...],
) -> dict[str, PredictionRecord]:
    expected_ids = {example.example_id for example in selected}
    records = {record.example_id: record for record in bundle.predictions}
    actual_ids = set(records)
    missing = tuple(sorted(expected_ids - actual_ids))
    unexpected = tuple(sorted(actual_ids - expected_ids))
    if missing or unexpected:
        raise PredictionAlignmentError(
            expected_ids=tuple(sorted(expected_ids)),
            matched_ids=tuple(sorted(expected_ids & actual_ids)),
            missing_ids=missing,
            unexpected_ids=unexpected,
        )
    return records


def _nli_metrics(
    gold_labels: list[NliLabel],
    predicted_labels: list[NliLabel],
    *,
    gold_pair_count: int,
    unscored_prediction_count: int = 0,
    unannotated_retrieved_count: int = 0,
) -> NliEvaluationMetrics:
    scored_count = len(gold_labels)
    return NliEvaluationMetrics(
        classification=classification_metrics(
            gold_labels,
            predicted_labels,
            labels=tuple(NliLabel),
        ),
        gold_pair_count=gold_pair_count,
        scored_pair_count=scored_count,
        missing_prediction_count=gold_pair_count - scored_count,
        unscored_prediction_count=unscored_prediction_count,
        unannotated_retrieved_evidence_count=unannotated_retrieved_count,
    )


def _software_versions() -> dict[str, str | None]:
    packages = (
        "ai-reality-check",
        "streamlit",
        "pandas",
        "sentence-transformers",
        "faiss-cpu",
        "transformers",
        "scikit-learn",
        "plotly",
        "pytest",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _git_provenance() -> tuple[str | None, bool | None]:
    repository = Path(__file__).resolve().parents[1]
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repository,
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit_result.stdout.strip(), bool(status_result.stdout.strip())


def _producer_metadata(bundle: PredictionBundle) -> dict[str, Any]:
    return {
        "name": bundle.producer_name,
        "model_id": bundle.model_id,
        "model_revision": bundle.model_revision,
        "seed": bundle.seed,
        "configuration": dict(bundle.configuration),
    }


def _has_synthetic_origin(value: Any) -> bool:
    """Recognize explicit synthetic-origin metadata without trusting its value."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if (
                isinstance(key, str)
                and key.casefold() in {"origin", "origin_declaration", "dataset_origin", "fixture_origin"}
                and item == "synthetic_test"
            ):
                return True
            if _has_synthetic_origin(item):
                return True
    elif isinstance(value, (tuple, list)):
        for item in value:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], str)
                and item[0].casefold() in {"origin", "origin_declaration", "dataset_origin", "fixture_origin"}
                and item[1] == "synthetic_test"
            ):
                return True
            if _has_synthetic_origin(item):
                return True
    return False


def _validate_ai_specific_scoring_readiness(
    manifest: DatasetManifest,
    examples: tuple[EvaluationExample, ...],
) -> None:
    """Fail closed unless an AI dataset and its labels are ready to score.

    Synthetic fixtures can bypass governance only through the isolated
    ``evaluation.testing`` API. An uploaded origin declaration is never passed
    here as authorization.
    """
    synthetic_test_context = _in_synthetic_test_context()
    if not synthetic_test_context:
        if manifest.eligibility_status != EligibilityStatus.APPROVED:
            status = manifest.eligibility_status.value if manifest.eligibility_status else "missing"
            raise EvaluationRunError(
                "AI-specific scoring requires dataset eligibility_status='approved'; "
                f"the manifest status is {status!r}. Approval is user-attested, not independently verified."
            )
        unapproved_sources = sorted({
            source.source_id
            for example in examples
            for source in example.sources
            if source.eligibility_status != EligibilityStatus.APPROVED
        })
        if unapproved_sources:
            raise EvaluationRunError(
                "AI-specific scoring requires approved eligibility for every source; "
                "pending or rejected source IDs: " + ", ".join(unapproved_sources) + "."
            )

    incomplete: list[str] = []
    for example in examples:
        if example.verdict is None:
            incomplete.append(f"{example.example_id}: final verdict missing")
        for evidence in example.evidence:
            if evidence.relevant_to_claim is None or evidence.nli_label is None:
                incomplete.append(
                    f"{example.example_id}/{evidence.evidence_id}: relevance/NLI missing"
                )
        if synthetic_test_context:
            continue
        if len(example.annotations) != 2:
            incomplete.append(f"{example.example_id}: two independent annotations required")
        try:
            require_disagreement_adjudication(example)
        except ValueError as exc:
            incomplete.append(f"{example.example_id}: {exc}")
        for annotation in example.annotations:
            if annotation.verdict is None:
                incomplete.append(f"{example.example_id}/{annotation.annotator_id}: verdict missing")
            if annotation.evidence_ids is None:
                incomplete.append(f"{example.example_id}/{annotation.annotator_id}: evidence selection missing")
            if annotation.subclaim_evidence is None:
                incomplete.append(f"{example.example_id}/{annotation.annotator_id}: subclaim assignments missing")
            judgments = {
                (item.evidence_id, item.subclaim_id): item
                for item in annotation.evidence_judgments or ()
            }
            targets = tuple(subclaim.subclaim_id for subclaim in example.subclaims)
            required_pairs = {
                (item.evidence_id, target)
                for item in example.evidence
                for target in (targets if targets else (None,))
            }
            for key in required_pairs:
                item = judgments.get(key)
                if item is None or item.relevant_to_claim is None or item.nli_label is None:
                    incomplete.append(
                        f"{example.example_id}/{annotation.annotator_id}: relevance/NLI missing for {key}"
                    )
    if incomplete:
        preview = "; ".join(incomplete[:8])
        suffix = " ..." if len(incomplete) > 8 else ""
        raise EvaluationRunError(
            "AI-specific dataset is approved but not complete for scoring: " + preview + suffix
        )


def _run_evaluation_impl(
    dataset_path: str | Path | None,
    manifest: DatasetManifest,
    predictions_path: str | Path | None,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
    _loaded_dataset: LoadedEvaluationDataset | None = None,
    _dataset_digest: str | None = None,
    _snapshot_provenance: Mapping[str, Any] | None = None,
    _prediction_bundle: PredictionBundle | None = None,
) -> EvaluationRunResult:
    """Score a prediction bundle on one explicit split of a validated local dataset.

    AI-specific leakage is checked across the full dataset before split filtering.
    AVeriTeC split assignments are retained as supplied and are never reassigned.
    The call reads local files only; model inference and network access are absent.
    """
    if not isinstance(manifest, DatasetManifest):
        raise EvaluationRunError("manifest must be a validated DatasetManifest instance.")
    if not isinstance(metric_config, MetricConfig):
        raise EvaluationRunError("metric_config must be a MetricConfig instance.")
    selected_split = _requested_split(split)
    synthetic_test_context = _in_synthetic_test_context()
    if _prediction_bundle is not None:
        if not isinstance(_prediction_bundle, PredictionBundle):
            raise EvaluationRunError("_prediction_bundle must be a validated PredictionBundle.")
        if predictions_path is not None:
            raise EvaluationRunError(
                "Pass either a prediction file path or a validated bundle, not both."
            )
        if _snapshot_provenance is not None and _loaded_dataset is None:
            raise EvaluationRunError(
                "Snapshot-bound predictions require records from a verified snapshot."
            )
        bundle = _prediction_bundle
    else:
        if _snapshot_provenance is not None:
            raise EvaluationRunError(
                "Snapshot evaluation requires the already validated prediction bundle."
            )
        if predictions_path is None:
            raise EvaluationRunError("A prediction file path is required for raw-file evaluation.")
        bundle = None
    if _loaded_dataset is None:
        if dataset_path is None:
            raise EvaluationRunError("A local dataset path is required for raw-file evaluation.")
        dataset_file = Path(dataset_path)
        if not dataset_file.is_file():
            raise EvaluationRunError(f"Evaluation dataset file was not found: {dataset_file}")
        dataset_digest = _sha256_file(dataset_file)
        if manifest.sha256 is not None and dataset_digest.lower() != manifest.sha256.lower():
            raise EvaluationRunError(
                "Dataset SHA-256 does not match the supplied manifest: "
                f"expected {manifest.sha256}, computed {dataset_digest}."
            )
        loaded = load_evaluation_dataset(dataset_file, manifest)
        dataset_filename: str | None = dataset_file.name
    else:
        if dataset_path is not None:
            raise EvaluationRunError(
                "Snapshot evaluation cannot accept an external dataset path."
            )
        if _loaded_dataset.manifest != manifest:
            raise EvaluationRunError("Verified snapshot records do not match its dataset identity.")
        if not isinstance(_dataset_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", _dataset_digest):
            raise EvaluationRunError("Verified snapshot dataset digest is invalid.")
        loaded = _loaded_dataset
        dataset_digest = _dataset_digest
        dataset_filename = None
    synthetic_examples = [
        example.example_id
        for example in loaded.examples
        if _has_synthetic_origin(loaded.metadata_for(example.example_id))
        or any(_has_synthetic_origin(source.metadata) for source in example.sources)
    ]
    if synthetic_test_context:
        if len(synthetic_examples) != len(loaded.examples):
            raise EvaluationRunError(
                "The isolated test-only path requires every dataset record to carry an "
                "explicit synthetic_test origin marker."
            )
    elif synthetic_examples:
        raise EvaluationRunError(
            "Production evaluation rejects records or sources explicitly marked "
            "origin='synthetic_test': " + ", ".join(synthetic_examples[:8]) + "."
        )
    if manifest.family == DatasetFamily.AI_SPECIFIC:
        try:
            validate_split_leakage(loaded.examples)
        except SplitValidationError as exc:
            raise EvaluationRunError(
                f"AI-specific dataset leakage validation failed: {exc}"
            ) from exc

    if bundle is None:
        prediction_file = Path(predictions_path)
        if not prediction_file.is_file():
            raise EvaluationRunError(f"Prediction file was not found: {prediction_file}")
        bundle = load_prediction_bundle(prediction_file)
    if _snapshot_provenance is None and bundle.format_version == SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION:
        raise EvaluationRunError(
            "Snapshot-bound prediction v2 bundles must be evaluated with "
            "run_snapshot_evaluation()."
        )
    if _snapshot_provenance is not None and bundle.format_version != SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION:
        raise EvaluationRunError("Snapshot evaluation requires a snapshot-bound prediction v2 bundle.")
    if _snapshot_provenance is not None:
        if bundle.snapshot_id != _snapshot_provenance.get("snapshot_id"):
            raise EvaluationRunError("Prediction snapshot_id does not match verified snapshot provenance.")
        if bundle.snapshot_manifest_sha256 != _snapshot_provenance.get("manifest_sha256"):
            raise EvaluationRunError(
                "Prediction snapshot manifest SHA-256 does not match verified snapshot provenance."
            )
    if bundle.origin_declaration == "synthetic_test":
        if not synthetic_test_context:
            raise EvaluationRunError(
                "Synthetic-origin prediction bundles are restricted to the isolated "
                "test-only evaluation path and cannot be scored by production evaluation."
            )
    elif synthetic_test_context:
        raise EvaluationRunError(
            "The test-only evaluation path accepts only bundles declared synthetic_test."
        )
    identity_mismatches = []
    if bundle.dataset_id != manifest.dataset_id:
        identity_mismatches.append(
            f"dataset_id {bundle.dataset_id!r} != {manifest.dataset_id!r}"
        )
    if bundle.dataset_version != manifest.version:
        identity_mismatches.append(
            f"dataset version {bundle.dataset_version!r} != {manifest.version!r}"
        )
    if bundle.family != manifest.family:
        identity_mismatches.append(
            f"family {bundle.family.value!r} != {manifest.family.value!r}"
        )
    if bundle.split != selected_split:
        identity_mismatches.append(
            f"prediction split {bundle.split.value!r} != requested split {selected_split.value!r}"
        )
    if identity_mismatches:
        raise EvaluationRunError(
            "Prediction bundle does not match the requested dataset/run: "
            + "; ".join(identity_mismatches)
            + "."
        )

    if manifest.family == DatasetFamily.AI_SPECIFIC:
        _validate_ai_specific_scoring_readiness(
            manifest,
            loaded.examples,
        )

    selected_examples = tuple(
        example for example in loaded.examples if example.split == selected_split
    )
    if not selected_examples:
        raise EvaluationRunError(
            f"Dataset contains no examples for requested split {selected_split.value!r}."
        )
    predictions = _prediction_index(bundle, selected_examples)

    ranked_by_query: dict[str, tuple[str, ...]] = {}
    relevant_by_query: dict[str, tuple[str, ...]] = {}
    gold_pair_true: list[NliLabel] = []
    gold_pair_pred: list[NliLabel] = []
    retrieved_nli_true: list[NliLabel] = []
    retrieved_nli_pred: list[NliLabel] = []
    retrieved_nli_overrides: dict[tuple[str, str], NliLabel] = {}
    gold_pair_total = 0
    retrieved_annotated_total = 0
    unannotated_retrieval_total = 0
    unscored_retrieved_nli_predictions = 0
    attribution_tuples: list[tuple[str, str, str]] = []

    for example in selected_examples:
        prediction = predictions[example.example_id]
        gold_by_id = {item.evidence_id: item for item in example.evidence}
        ranked_by_query[example.example_id] = prediction.retrieved_evidence_ids
        relevant_by_query[example.example_id] = tuple(
            item.evidence_id for item in example.evidence if item.relevant_to_claim
        )

        gold_pair_predictions = {
            item.evidence_id: item.label for item in prediction.gold_pair_nli_predictions
        }
        unexpected_gold_pair_ids = set(gold_pair_predictions) - set(gold_by_id)
        if unexpected_gold_pair_ids:
            raise EvaluationRunError(
                f"Gold-pair NLI predictions for {example.example_id!r} reference evidence "
                f"without gold annotation: {', '.join(sorted(unexpected_gold_pair_ids))}."
            )
        gold_pair_total += len(example.evidence)
        for evidence in example.evidence:
            predicted_label = gold_pair_predictions.get(evidence.evidence_id)
            if predicted_label is not None:
                gold_pair_true.append(evidence.nli_label)
                gold_pair_pred.append(predicted_label)

        retrieved_nli_predictions = {
            item.evidence_id: item.label for item in prediction.retrieved_nli_predictions
        }
        retrieved_ids = set(prediction.retrieved_evidence_ids)
        unannotated_ids = retrieved_ids - set(gold_by_id)
        unannotated_retrieval_total += len(retrieved_ids - set(gold_by_id))
        unscored_retrieved_nli_predictions += sum(
            evidence_id in unannotated_ids and label is not None
            for evidence_id, label in retrieved_nli_predictions.items()
        )
        annotated_retrieved_ids = retrieved_ids & set(gold_by_id)
        retrieved_annotated_total += len(annotated_retrieved_ids)
        for evidence_id in annotated_retrieved_ids:
            predicted_label = retrieved_nli_predictions.get(evidence_id)
            if predicted_label is not None:
                retrieved_nli_true.append(gold_by_id[evidence_id].nli_label)
                retrieved_nli_pred.append(predicted_label)
                retrieved_nli_overrides[(example.example_id, evidence_id)] = predicted_label

        attribution_tuples.extend(
            (example.example_id, subclaim_id, evidence_id)
            for subclaim_id, evidence_id in prediction.subclaim_attributions
        )

    final_test_provenance: Mapping[str, Any] | None = None
    if selected_split == EvaluationSplit.TEST and not synthetic_test_context:
        if _snapshot_provenance is None:
            raise EvaluationRunError(
                "The test split is protected from ordinary evaluation. Test scoring requires "
                "a verified snapshot and the authorized final-test workflow."
            )
        from evaluation.final_test import FINAL_TEST_EVALUATION_ENABLED

        if not FINAL_TEST_EVALUATION_ENABLED or not _has_final_test_attempt():
            raise EvaluationRunError(
                "The test split is protected from ordinary evaluation. Use the enabled, "
                "authorized run_final_test_evaluation() workflow."
            )
    if selected_split == EvaluationSplit.TEST and _has_final_test_attempt():
        final_test_provenance = _consume_final_test_attempt({
            "manifest": manifest,
            "loaded_dataset": loaded,
            "bundle": bundle,
            "dataset_digest": dataset_digest,
            "snapshot": _snapshot_provenance,
            "split": selected_split,
            "metric_configuration": metric_config,
        })

    retrieval_result = retrieval_metrics(
        ranked_by_query,
        relevant_by_query,
        precision_k=metric_config.precision_k,
        recall_k=metric_config.recall_k,
        mrr_k=metric_config.mrr_k,
    )
    final_verdict_result = classification_metrics(
        [example.verdict for example in selected_examples],
        [predictions[example.example_id].verdict for example in selected_examples],
        labels=tuple(FinalVerdict),
    )
    gold_pair_result = _nli_metrics(
        gold_pair_true,
        gold_pair_pred,
        gold_pair_count=gold_pair_total,
    )
    retrieved_nli_result = _nli_metrics(
        retrieved_nli_true,
        retrieved_nli_pred,
        gold_pair_count=retrieved_annotated_total,
        unscored_prediction_count=unscored_retrieved_nli_predictions,
        unannotated_retrieved_count=unannotated_retrieval_total,
    )
    insufficient_result = insufficient_evidence_metrics(
        selected_examples,
        {example_id: prediction.verdict for example_id, prediction in predictions.items()},
        evidence_nli_labels=retrieved_nli_overrides,
    )
    attribution_result = evidence_attribution_metrics(selected_examples, attribution_tuples)

    git_commit, git_worktree_dirty = _git_provenance()
    timestamp = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    run_metadata = {
        "run_id": f"eval-{uuid.uuid4().hex}",
        "timestamp_utc": timestamp,
        "evaluation_origin_declaration": bundle.origin_declaration,
        "origin_declaration_is_self_reported": True,
        "split": selected_split.value,
        "metric_configuration": {
            "precision_k": metric_config.precision_k,
            "recall_k": metric_config.recall_k,
            "mrr_k": metric_config.mrr_k,
        },
        "random_seeds": {"prediction_producer": bundle.seed, "runner": None},
        "producer": _producer_metadata(bundle),
        "software": {
            "python": sys.version,
            "packages": _software_versions(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "git_commit": git_commit,
            "git_worktree_dirty": git_worktree_dirty,
        },
        "metric_calculations_are_deterministic": True,
        "serialized_key_order_is_stable": True,
        "byte_for_byte_reproducibility_claimed": False,
    }
    if _snapshot_provenance is not None:
        run_metadata["snapshot"] = dict(_snapshot_provenance)
    if final_test_provenance is not None:
        run_metadata["final_test_authorization"] = dict(final_test_provenance)
    dataset_metadata = {
        "dataset_id": manifest.dataset_id,
        "family": manifest.family.value,
        "version": manifest.version,
        "license": manifest.license,
        "citation": manifest.citation,
        "source_url": manifest.source_url,
        "sha256_declared": manifest.sha256,
        "sha256_computed": dataset_digest,
        "eligibility_status": (
            manifest.eligibility_status.value if manifest.eligibility_status is not None else None
        ),
        "eligibility_status_is_user_attested": (
            manifest.family == DatasetFamily.AI_SPECIFIC
            and bundle.origin_declaration != "synthetic_test"
        ),
        "eligibility_status_note": (
            "User-provided status; not independent verification of legal permissions."
            if manifest.family == DatasetFamily.AI_SPECIFIC
            else None
        ),
        "filename": dataset_filename,
        "split_validation": (
            "ai_specific_cross_split_check_passed"
            if manifest.family == DatasetFamily.AI_SPECIFIC
            else "official_splits_preserved_no_ai_specific_regrouping"
        ),
    }
    prediction_metadata = {
        "filename": bundle.source_name,
        "sha256": bundle.sha256,
        "format_version": bundle.format_version,
        "prediction_schema_version": bundle.prediction_schema_version,
    }
    if _snapshot_provenance is not None:
        prediction_metadata["snapshot_id"] = _snapshot_provenance["snapshot_id"]
        prediction_metadata["snapshot_manifest_sha256"] = _snapshot_provenance["manifest_sha256"]
    counts = {
        "dataset_examples_total": len(loaded.examples),
        "selected_split_examples": len(selected_examples),
        "prediction_records": len(bundle.predictions),
        "gold_pair_nli_pairs": gold_pair_total,
        "gold_pair_nli_scored_pairs": len(gold_pair_true),
        "gold_pair_nli_missing_predictions": gold_pair_total - len(gold_pair_true),
        "retrieved_evidence_items": sum(len(ids) for ids in ranked_by_query.values()),
        "retrieved_evidence_without_gold_annotation": unannotated_retrieval_total,
        "retrieved_nli_annotated_pairs": retrieved_annotated_total,
        "retrieved_nli_scored_pairs": len(retrieved_nli_true),
        "retrieved_nli_missing_predictions": retrieved_annotated_total - len(retrieved_nli_true),
        "retrieved_nli_unscored_no_gold_annotation": unannotated_retrieval_total,
        "retrieved_nli_predictions_unscored_without_gold": unscored_retrieved_nli_predictions,
    }

    return EvaluationRunResult(
        run=run_metadata,
        dataset=dataset_metadata,
        predictions=prediction_metadata,
        counts=counts,
        retrieval=retrieval_result,
        final_verdict=final_verdict_result,
        gold_pair_nli=gold_pair_result,
        retrieved_nli=retrieved_nli_result,
        insufficient_evidence=insufficient_result,
        evidence_attribution=attribution_result,
    )


def run_evaluation(
    dataset_path: str | Path,
    manifest: DatasetManifest,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
) -> EvaluationRunResult:
    """Run production evaluation; uploaded origin metadata is never authorization."""
    return _run_evaluation_impl(
        dataset_path,
        manifest,
        predictions_path,
        split=split,
        metric_config=metric_config,
    )


def _verified_snapshot_digest(snapshot_manifest: Mapping[str, Any]) -> str:
    """Hash the ordered processed-file identity list from an already verified snapshot."""
    files = snapshot_manifest.get("processed_files")
    if not isinstance(files, list):
        raise EvaluationRunError("Verified snapshot does not contain a processed file list.")
    identity = [
        {"path": item["path"], "sha256": item["sha256"], "size_bytes": item["size_bytes"]}
        for item in files
    ]
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _run_snapshot_evaluation_impl(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
) -> EvaluationRunResult:
    """Verify frozen bytes and bundle binding before any production scoring."""
    selected_split = _requested_split(split)
    synthetic_test_context = _in_synthetic_test_context()
    if selected_split == EvaluationSplit.TEST and not synthetic_test_context:
        from evaluation.final_test import FINAL_TEST_EVALUATION_ENABLED

        if not FINAL_TEST_EVALUATION_ENABLED or not _has_final_test_attempt():
            raise EvaluationRunError(
                "The test split is protected from ordinary evaluation. Use the enabled, "
                "authorized run_final_test_evaluation() workflow."
            )
    if not isinstance(metric_config, MetricConfig):
        raise EvaluationRunError("metric_config must be a MetricConfig instance.")
    try:
        verified = load_verified_snapshot(snapshot_directory)
    except SnapshotError as exc:
        raise EvaluationRunError(f"Snapshot verification failed: {exc}") from exc

    manifest = verified.dataset.manifest
    if manifest.family == DatasetFamily.AVERITEC:
        raise EvaluationRunError(
            "AVeriTeC snapshot evaluation is disabled because generic snapshots do not "
            "establish official train/dev partition provenance. Use the existing "
            "run_averitec_classification() route."
        )

    # Read predictions only after the snapshot has been independently verified.
    bundle = load_prediction_bundle(predictions_path)
    if bundle.format_version != SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION:
        raise EvaluationRunError("Snapshot evaluation requires a snapshot-bound prediction v2 bundle.")
    if bundle.origin_declaration == "synthetic_test":
        if not synthetic_test_context:
            raise EvaluationRunError(
                "Synthetic-origin prediction bundles cannot be scored by production snapshot evaluation."
            )
    elif synthetic_test_context:
        raise EvaluationRunError(
            "The isolated test-only snapshot path accepts only synthetic_test bundles."
        )

    snapshot = verified.snapshot_manifest
    binding_errors = []
    if bundle.snapshot_id != verified.snapshot_id:
        binding_errors.append("snapshot_id does not match the verified snapshot")
    if bundle.snapshot_manifest_sha256 != verified.manifest_sha256:
        binding_errors.append("snapshot_manifest_sha256 does not match the verified snapshot")
    if (
        manifest.family == DatasetFamily.AI_SPECIFIC
        and snapshot.get("format_version") != 2
    ):
        raise EvaluationRunError(
            "AI-specific snapshot evaluation requires snapshot format v2 with independently "
            "verified split assignments."
        )
    if bundle.dataset_id != manifest.dataset_id:
        binding_errors.append("dataset_id does not match the snapshot")
    if bundle.dataset_version != manifest.version:
        binding_errors.append("dataset version does not match the snapshot")
    if bundle.family != manifest.family:
        binding_errors.append("dataset family does not match the snapshot")
    if bundle.split != selected_split:
        binding_errors.append("prediction split does not match the requested split")
    if binding_errors:
        raise EvaluationRunError("Prediction bundle binding failed: " + "; ".join(binding_errors) + ".")

    synthetic_records = [
        example.example_id
        for example in verified.dataset.examples
        if _has_synthetic_origin(verified.dataset.metadata_for(example.example_id))
        or any(_has_synthetic_origin(source.metadata) for source in example.sources)
    ]
    if manifest.family == DatasetFamily.AI_SPECIFIC:
        if synthetic_test_context:
            if len(synthetic_records) != len(verified.dataset.examples):
                raise EvaluationRunError(
                    "The isolated test-only snapshot path requires every record to carry "
                    "an explicit synthetic_test marker."
                )
        elif synthetic_records:
            raise EvaluationRunError(
                "Production snapshot evaluation rejects synthetic dataset records or sources: "
                + ", ".join(synthetic_records[:8]) + "."
            )

    dataset_digest = _verified_snapshot_digest(snapshot)

    snapshot_provenance = {
        "snapshot_id": verified.snapshot_id,
        "manifest_sha256": verified.manifest_sha256,
        "processed_files_sha256": dataset_digest,
    }
    # The regular AI-specific runner retains all eligibility, annotation,
    # alignment and metric logic; it receives only in-memory verified records.
    return _run_evaluation_impl(
        None,
        manifest,
        None,
        split=selected_split,
        metric_config=metric_config,
        _loaded_dataset=verified.dataset,
        _dataset_digest=dataset_digest,
        _snapshot_provenance=snapshot_provenance,
        _prediction_bundle=bundle,
    )


def run_snapshot_evaluation(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    metric_config: MetricConfig = MetricConfig(),
) -> EvaluationRunResult:
    """Evaluate a v2 prediction bundle against records loaded from a verified snapshot.

    This production API has no dataset-path override and never performs inference.
    AVeriTeC uses its separate raw conversion and classification-only runner.
    """
    return _run_snapshot_evaluation_impl(
        snapshot_directory,
        predictions_path,
        split=split,
        metric_config=metric_config,
    )


def write_evaluation_result(
    result: EvaluationRunResult,
    output_path: str | Path,
) -> None:
    """Write a JSON result to a new local path; existing files are never overwritten."""
    if not isinstance(result, EvaluationRunResult):
        raise EvaluationRunError("result must be an EvaluationRunResult instance.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(result.to_json())
    except FileExistsError as exc:
        raise EvaluationRunError(f"Refusing to overwrite existing evaluation result: {path}") from exc
    except OSError as exc:
        raise EvaluationRunError(f"Could not write evaluation result {path}: {exc}") from exc
