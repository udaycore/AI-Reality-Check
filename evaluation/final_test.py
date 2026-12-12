"""Versioned approval contract for one frozen final-test scoring attempt.

Production test evaluation is intentionally disabled until project governance
and source-permission controls have been operationally verified. The approval
artifact is a local owner attestation, not a digital signature.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, Mapping

from evaluation.predictions import PredictionBundle, load_prediction_bundle
from evaluation.runner import MetricConfig, _in_synthetic_test_context
from evaluation.schema import DatasetFamily, EvaluationSplit, FinalVerdict, NliLabel
from evaluation.snapshots import SnapshotError, load_verified_snapshot


FINAL_TEST_AUTHORIZATION_SCHEMA_VERSION = 2
FINAL_TEST_EVALUATION_ENABLED = False
VALIDATION_RESULT_PROVENANCE = "schema_validated_owner_attestation"
DEFAULT_FINAL_TEST_LEDGER = Path(r"C:\AI_Reality_Check_Private_Data\final_test_runs.sqlite3")
DEFAULT_FINAL_TEST_LEDGER_HEAD = Path(
    r"C:\AI_Reality_Check_Private_Data\final_test_runs.head.json"
)
_SYNTHETIC_LEDGER_OVERRIDE: ContextVar[tuple[Path, Path] | None] = ContextVar(
    "ai_reality_check_synthetic_ledger_override", default=None
)
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_IMMUTABLE_REVISION = re.compile(r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$")
_KNOWN_MUTABLE_REVISIONS = {"main", "master", "latest", "stable", "default"}


class FinalTestError(ValueError):
    """Raised when a final-test plan or authorization is incomplete or invalid."""


@contextmanager
def _synthetic_ledger_override(
    database_path: str | Path, checkpoint_path: str | Path
):
    """Use temporary ledger paths only inside the explicit synthetic test context."""
    from evaluation.runner import _in_synthetic_test_context

    if not _in_synthetic_test_context():
        raise FinalTestError("Temporary ledger paths are permitted only for synthetic tests.")
    token = _SYNTHETIC_LEDGER_OVERRIDE.set((Path(database_path), Path(checkpoint_path)))
    try:
        yield
    finally:
        _SYNTHETIC_LEDGER_OVERRIDE.reset(token)


def _effective_final_test_ledger_paths() -> tuple[Path, Path]:
    """Resolve test overrides locally; production always uses fixed constants."""
    from evaluation.runner import _in_synthetic_test_context

    if _in_synthetic_test_context():
        override = _SYNTHETIC_LEDGER_OVERRIDE.get()
        if override is not None:
            return override
    return DEFAULT_FINAL_TEST_LEDGER, DEFAULT_FINAL_TEST_LEDGER_HEAD


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FinalTestError(f"Value is not canonical JSON: {exc}") from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise FinalTestError(f"Could not hash file {path}: {exc}") from exc
    return digest.hexdigest()


def _artifact_digest(path: Path) -> tuple[str, str]:
    """Hash one local artifact file or a deterministic directory file tree."""
    if path.is_symlink():
        raise FinalTestError("Model artifact path must not be a symbolic link.")
    if path.is_file():
        return _sha256_file(path), "file-sha256-v1"
    if not path.is_dir():
        raise FinalTestError("Model artifact must be an existing regular file or directory.")
    files = sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix())
    entries: list[dict[str, Any]] = []
    for item in files:
        if item.is_symlink():
            raise FinalTestError("Model artifact directory contains a symbolic link.")
        if item.is_file():
            entries.append({
                "path": item.relative_to(path).as_posix(),
                "size_bytes": item.stat().st_size,
                "sha256": _sha256_file(item),
            })
    if not entries:
        raise FinalTestError("Model artifact directory contains no regular files.")
    return _sha256_bytes(_canonical(entries)), "directory-tree-sha256-v1"


def _code_fingerprint() -> tuple[str, str]:
    root = Path(__file__).resolve().parents[1]
    included: list[Path] = [root / "app.py", root / "requirements.txt", root / "pyproject.toml"]
    for directory in (root / "src", root / "evaluation"):
        if directory.is_dir():
            included.extend(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)
    entries = []
    for path in sorted(set(item for item in included if item.is_file()), key=lambda item: item.relative_to(root).as_posix()):
        entries.append({
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root,
            capture_output=True, check=True, text=True, timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise FinalTestError(f"Could not capture Git commit provenance: {exc}") from exc
    return commit, _sha256_bytes(_canonical(entries))


def _environment_fingerprint() -> tuple[str, str]:
    packages = sorted(
        (item.metadata.get("Name", "").casefold(), item.version)
        for item in distributions()
        if item.metadata.get("Name")
    )
    details = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }
    return sys.version, _sha256_bytes(_canonical(details))


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FinalTestError(f"{field} must be a non-empty string.")
    return value


def _validate_producer_provenance(bundle: PredictionBundle) -> None:
    configuration = bundle.configuration
    inference = configuration.get("inference_parameters")
    software = configuration.get("software_versions")
    if not isinstance(inference, Mapping):
        raise FinalTestError("Final-test producer configuration must include inference_parameters.")
    if not isinstance(software, Mapping) or not software:
        raise FinalTestError("Final-test producer configuration must include software_versions.")
    if any(not isinstance(key, str) or not key.strip() for key in software):
        raise FinalTestError("Producer software version keys must be non-empty strings.")
    if any(not isinstance(value, str) or not value.strip() for value in software.values()):
        raise FinalTestError("Producer software versions must be non-empty strings.")


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise FinalTestError(f"{field} must be an ISO UTC timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FinalTestError(f"{field} must be an ISO UTC timestamp.") from exc
    if parsed.tzinfo is None:
        raise FinalTestError(f"{field} must include a UTC offset.")
    return parsed.astimezone(UTC)


def _strict_json(raw: bytes, field: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise FinalTestError(f"{field} contains duplicate JSON key {key!r}.")
            result[key] = value
        return result

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    except FinalTestError:
        raise
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise FinalTestError(f"Could not parse {field}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class FinalTestAuthorization:
    """Owner-approved, single-use authorization bound to exact frozen inputs."""

    authorization_id: str
    approved_by: str
    purpose: str
    approval_reason: str
    validation_selection_rationale: str
    issued_at_utc: str
    expires_at_utc: str
    dataset_id: str
    dataset_version: str
    snapshot_id: str
    snapshot_manifest_sha256: str
    prediction_sha256: str
    metric_configuration: Mapping[str, int]
    producer_name: str
    model_id: str
    model_revision: str
    model_artifact_sha256: str | None
    model_artifact_hash_algorithm: str | None
    model_artifact_path: str | None
    producer_seed: int | None
    producer_configuration_sha256: str
    validation_result_sha256: str
    validation_result_run_id: str
    validation_result_provenance: str
    validation_result_attested_by: str
    validation_result_attestation: str
    validation_snapshot_id: str
    validation_manifest_sha256: str
    operational_governance_verified: bool
    source_permissions_verified: bool
    governance_review_reference: str
    git_commit: str
    code_fingerprint_sha256: str
    python_version: str
    environment_fingerprint_sha256: str
    schema_version: int = FINAL_TEST_AUTHORIZATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != FINAL_TEST_AUTHORIZATION_SCHEMA_VERSION:
            raise FinalTestError("Unsupported final-test authorization schema version.")
        for field in (
            "authorization_id", "approved_by", "purpose", "approval_reason",
            "validation_selection_rationale",
            "dataset_id", "dataset_version", "producer_name", "model_id",
            "model_revision", "git_commit", "python_version",
            "validation_result_run_id", "validation_result_attested_by",
            "validation_result_attestation",
        ):
            _required_text(getattr(self, field), field)
        for field in (
            "snapshot_manifest_sha256", "prediction_sha256",
            "producer_configuration_sha256", "validation_result_sha256",
            "validation_manifest_sha256", "code_fingerprint_sha256",
            "environment_fingerprint_sha256",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise FinalTestError(f"{field} must be a lowercase SHA-256 digest.")
        if not isinstance(self.snapshot_id, str) or not re.fullmatch(r"sha256-[a-f0-9]{64}", self.snapshot_id):
            raise FinalTestError("snapshot_id must be a SHA-256 snapshot ID.")
        if not isinstance(self.validation_snapshot_id, str) or not re.fullmatch(r"sha256-[a-f0-9]{64}", self.validation_snapshot_id):
            raise FinalTestError("validation_snapshot_id must be a SHA-256 snapshot ID.")
        issued = _utc(self.issued_at_utc, "issued_at_utc")
        expires = _utc(self.expires_at_utc, "expires_at_utc")
        if expires <= issued:
            raise FinalTestError("Authorization expiry must be after its issue time.")
        if not re.fullmatch(r"eval-[a-f0-9]{32}", self.validation_result_run_id):
            raise FinalTestError("validation_result_run_id must identify a runner evaluation result.")
        if self.validation_result_provenance != VALIDATION_RESULT_PROVENANCE:
            raise FinalTestError("Unsupported validation-result provenance declaration.")
        if not isinstance(self.metric_configuration, Mapping):
            raise FinalTestError("metric_configuration must be an object.")
        try:
            MetricConfig(**dict(self.metric_configuration))
        except (TypeError, ValueError) as exc:
            raise FinalTestError(f"metric_configuration is invalid: {exc}") from exc
        if self.model_artifact_sha256 is not None and (
            not isinstance(self.model_artifact_sha256, str)
            or not _SHA256.fullmatch(self.model_artifact_sha256)
        ):
            raise FinalTestError("model_artifact_sha256 must be a lowercase SHA-256 digest.")
        if self.model_artifact_sha256 is None:
            if not _IMMUTABLE_REVISION.fullmatch(self.model_revision.casefold()):
                raise FinalTestError(
                    "Without a local artifact hash, model_revision must be an immutable 40- or 64-digit commit ID."
                )
        elif self.model_artifact_hash_algorithm not in {
            "file-sha256-v1", "directory-tree-sha256-v1"
        }:
            raise FinalTestError("A model artifact digest requires a supported hash algorithm.")
        if (self.model_artifact_path is None) != (self.model_artifact_sha256 is None):
            raise FinalTestError("A model artifact path and digest must be supplied together.")
        if self.model_artifact_path is not None and (
            not isinstance(self.model_artifact_path, str) or not self.model_artifact_path.strip()
        ):
            raise FinalTestError("model_artifact_path must be a non-empty string or null.")
        if self.model_artifact_sha256 is None and self.model_artifact_hash_algorithm is not None:
            raise FinalTestError("A model artifact hash algorithm requires an artifact digest.")
        if self.producer_seed is not None and (
            isinstance(self.producer_seed, bool) or not isinstance(self.producer_seed, int)
        ):
            raise FinalTestError("producer_seed must be an integer or null.")
        if type(self.operational_governance_verified) is not bool or type(self.source_permissions_verified) is not bool:
            raise FinalTestError("Governance verification fields must be actual booleans.")
        if not isinstance(self.governance_review_reference, str):
            raise FinalTestError("governance_review_reference must be a string.")
        if (
            self.operational_governance_verified or self.source_permissions_verified
        ) and not self.governance_review_reference.strip():
            raise FinalTestError("Verified governance requires a review reference.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, value: object) -> "FinalTestAuthorization":
        if not isinstance(value, dict):
            raise FinalTestError("Final-test authorization must be a JSON object.")
        names = set(cls.__dataclass_fields__)
        if set(value) != names:
            raise FinalTestError("Final-test authorization has missing or unsupported fields.")
        return cls(**value)

    @classmethod
    def from_path(cls, path: str | Path) -> "FinalTestAuthorization":
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise FinalTestError(f"Could not read authorization artifact: {exc}") from exc
        return cls.from_dict(_strict_json(raw, "final-test authorization"))

    @classmethod
    def from_bytes(cls, raw: bytes) -> "FinalTestAuthorization":
        return cls.from_dict(_strict_json(raw, "final-test authorization"))


@dataclass(slots=True)
class _FinalTestAttempt:
    authorization: FinalTestAuthorization
    authorization_sha256: str
    run_id: str
    validation_result_path: Path
    metric_config: MetricConfig
    consumed: bool = False
    consumption_event_id: str | None = None


def _required_mapping(value: Any, field: str, required_keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, dict) or not required_keys.issubset(value):
        raise FinalTestError(f"Validation result {field} is missing required fields.")
    return value


def _required_text_field(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FinalTestError(f"Validation result {field} must be a non-empty string.")
    return value


def _validate_metric_value(value: Any, field: str) -> None:
    metric = _required_mapping(
        value, field, {"value", "denominator", "undefined_reason"}
    )
    denominator = metric["denominator"]
    if isinstance(denominator, bool) or not isinstance(denominator, int) or denominator < 0:
        raise FinalTestError(f"Validation result {field}.denominator is invalid.")
    score = metric["value"]
    reason = metric["undefined_reason"]
    if score is None:
        if not isinstance(reason, str) or not reason.strip():
            raise FinalTestError(f"Validation result {field} must explain an undefined metric.")
    elif isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise FinalTestError(f"Validation result {field}.value is invalid.")
    else:
        if not 0 <= score <= 1:
            raise FinalTestError(f"Validation result {field}.value is outside [0, 1].")
        if reason is not None:
            raise FinalTestError(f"Validation result {field} has a reason for a defined metric.")


def _validate_classification_result(
    value: Any,
    field: str,
    *,
    require_samples: bool = True,
    expected_labels: tuple[str, ...] | None = None,
) -> None:
    classification = _required_mapping(
        value,
        field,
        {"labels", "accuracy", "macro_f1", "per_class", "confusion_matrix", "sample_count"},
    )
    labels = classification["labels"]
    count = classification["sample_count"]
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or (expected_labels is not None and tuple(labels) != expected_labels)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < (1 if require_samples else 0)
    ):
        raise FinalTestError(f"Validation result {field} has no valid scored classification sample.")
    for name in ("accuracy", "macro_f1"):
        _validate_metric_value(classification[name], f"{field}.{name}")
    per_class = classification["per_class"]
    matrix = classification["confusion_matrix"]
    if not isinstance(per_class, list) or len(per_class) != len(labels):
        raise FinalTestError(f"Validation result {field}.per_class is incomplete.")
    for index, item in enumerate(per_class):
        class_metrics = _required_mapping(
            item, f"{field}.per_class[{index}]",
            {"label", "precision", "recall", "f1", "support", "predicted_count"},
        )
        if class_metrics["label"] != labels[index]:
            raise FinalTestError(f"Validation result {field}.per_class labels are inconsistent.")
        for metric_name in ("precision", "recall", "f1"):
            _validate_metric_value(
                class_metrics[metric_name], f"{field}.per_class[{index}].{metric_name}"
            )
        for count_name in ("support", "predicted_count"):
            count_value = class_metrics[count_name]
            if isinstance(count_value, bool) or not isinstance(count_value, int) or count_value < 0:
                raise FinalTestError(f"Validation result {field}.per_class count is invalid.")
    if (
        not isinstance(matrix, list)
        or len(matrix) != len(labels)
        or any(
            not isinstance(row, list)
            or len(row) != len(labels)
            or any(isinstance(cell, bool) or not isinstance(cell, int) or cell < 0 for cell in row)
            for row in matrix
        )
        or sum(sum(row) for row in matrix) != count
    ):
        raise FinalTestError(
            f"Validation result {field}.confusion_matrix or sample_count is inconsistent."
        )
    row_supports = [sum(row) for row in matrix]
    column_predictions = [sum(matrix[row][column] for row in range(len(labels))) for column in range(len(labels))]
    if any(
        per_class[index]["support"] != row_supports[index]
        or per_class[index]["predicted_count"] != column_predictions[index]
        for index in range(len(labels))
    ):
        raise FinalTestError(f"Validation result {field} class counts disagree with its confusion matrix.")


def _validate_validation_metrics(value: Any) -> None:
    metrics = _required_mapping(
        value,
        "metrics",
        {"retrieval", "final_verdict", "gold_pair_nli", "retrieved_nli", "insufficient_evidence", "evidence_attribution"},
    )
    retrieval = _required_mapping(
        metrics["retrieval"], "metrics.retrieval",
        {"precision_at_k", "recall_at_k", "mean_reciprocal_rank_at_k", "queries", "query_count", "precision_k", "recall_k", "mrr_k"},
    )
    for name in ("precision_at_k", "recall_at_k", "mean_reciprocal_rank_at_k"):
        _validate_metric_value(retrieval[name], f"metrics.retrieval.{name}")
    query_count = retrieval["query_count"]
    if (
        isinstance(query_count, bool)
        or not isinstance(query_count, int)
        or query_count <= 0
        or not isinstance(retrieval["queries"], list)
        or len(retrieval["queries"]) != query_count
    ):
        raise FinalTestError("Validation result retrieval metrics have no complete query results.")
    for name in ("precision_k", "recall_k", "mrr_k"):
        cutoff = retrieval[name]
        if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff <= 0:
            raise FinalTestError("Validation result retrieval cutoffs are invalid.")
    no_relevant = retrieval.get("queries_without_relevant_evidence")
    if isinstance(no_relevant, bool) or not isinstance(no_relevant, int) or not 0 <= no_relevant <= query_count:
        raise FinalTestError("Validation result no-relevant-query count is invalid.")
    query_ids: set[str] = set()
    for index, query in enumerate(retrieval["queries"]):
        query_metrics = _required_mapping(
            query, f"metrics.retrieval.queries[{index}]",
            {"query_id", "precision_at_k", "recall_at_k", "reciprocal_rank_at_k", "relevant_evidence_count"},
        )
        if not isinstance(query_metrics["query_id"], str) or not query_metrics["query_id"]:
            raise FinalTestError("Validation result retrieval query has no identifier.")
        if query_metrics["query_id"] in query_ids:
            raise FinalTestError("Validation result retrieval query IDs are duplicated.")
        query_ids.add(query_metrics["query_id"])
        relevant_count = query_metrics["relevant_evidence_count"]
        if isinstance(relevant_count, bool) or not isinstance(relevant_count, int) or relevant_count < 0:
            raise FinalTestError("Validation result retrieval relevant-evidence count is invalid.")
        for name in ("precision_at_k", "recall_at_k", "reciprocal_rank_at_k"):
            _validate_metric_value(query_metrics[name], f"metrics.retrieval.queries[{index}].{name}")
    verdict_labels = tuple(item.value for item in FinalVerdict)
    nli_labels = tuple(item.value for item in NliLabel)
    _validate_classification_result(
        metrics["final_verdict"], "metrics.final_verdict", expected_labels=verdict_labels
    )
    nli_keys = {
        "classification", "gold_pair_count", "scored_pair_count",
        "missing_prediction_count", "unscored_prediction_count",
        "unannotated_retrieved_evidence_count",
    }
    for name in ("gold_pair_nli", "retrieved_nli"):
        nli = _required_mapping(metrics[name], f"metrics.{name}", nli_keys)
        _validate_classification_result(
            nli["classification"], f"metrics.{name}.classification",
            require_samples=False, expected_labels=nli_labels,
        )
        for count_name in nli_keys - {"classification"}:
            count_value = nli[count_name]
            if isinstance(count_value, bool) or not isinstance(count_value, int) or count_value < 0:
                raise FinalTestError(f"Validation result {name} has an invalid count.")
    insufficient = _required_mapping(
        metrics["insufficient_evidence"], "metrics.insufficient_evidence",
        {"classification", "false_directional_rate", "coverage", "selective_error", "evidence_strata", "gold_insufficient_count", "gold_conflicting_evidence_count"},
    )
    _validate_classification_result(
        insufficient["classification"], "metrics.insufficient_evidence.classification",
        expected_labels=verdict_labels,
    )
    for name in ("false_directional_rate", "coverage", "selective_error"):
        _validate_metric_value(insufficient[name], f"metrics.insufficient_evidence.{name}")
    strata = insufficient["evidence_strata"]
    if not isinstance(strata, list):
        raise FinalTestError("Validation result insufficient-evidence strata are invalid.")
    for index, raw_stratum in enumerate(strata):
        stratum = _required_mapping(
            raw_stratum, f"metrics.insufficient_evidence.evidence_strata[{index}]",
            {"stratum", "count", "false_directional_rate"},
        )
        _required_text_field(stratum["stratum"], "insufficient-evidence stratum")
        count = stratum["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise FinalTestError("Validation result insufficient-evidence stratum count is invalid.")
        _validate_metric_value(
            stratum["false_directional_rate"],
            f"metrics.insufficient_evidence.evidence_strata[{index}].false_directional_rate",
        )
    for count_name in ("gold_insufficient_count", "gold_conflicting_evidence_count"):
        count = insufficient[count_name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise FinalTestError("Validation result insufficient-evidence counts are invalid.")
    attribution = _required_mapping(
        metrics["evidence_attribution"], "metrics.evidence_attribution",
        {"tuple_precision", "tuple_recall", "tuple_f1", "exact_assignment_accuracy", "true_positive_tuples", "false_positive_tuples", "false_negative_tuples", "wrong_subclaim_count", "annotated_example_count", "excluded_example_count", "eligible_evidence_count"},
    )
    for name in ("tuple_precision", "tuple_recall", "tuple_f1", "exact_assignment_accuracy"):
        _validate_metric_value(attribution[name], f"metrics.evidence_attribution.{name}")
    for name in (
        "true_positive_tuples", "false_positive_tuples", "false_negative_tuples",
        "wrong_subclaim_count", "annotated_example_count", "excluded_example_count",
        "eligible_evidence_count",
    ):
        count = attribution[name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise FinalTestError("Validation result evidence-attribution counts are invalid.")


def _validation_reference(
    path: Path,
    snapshot: Mapping[str, Any],
    bundle: PredictionBundle,
    metric_config: MetricConfig,
) -> tuple[str, str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FinalTestError(f"Could not read validation result reference: {exc}") from exc
    payload = _strict_json(raw, "validation result")
    required_top_level = {
        "result_schema_version", "run", "dataset", "predictions", "counts", "metrics"
    }
    if not isinstance(payload, dict) or set(payload) != required_top_level:
        raise FinalTestError("Validation result does not match the complete evaluation-result schema.")
    if type(payload["result_schema_version"]) is not int or payload["result_schema_version"] != 1:
        raise FinalTestError("Validation result has an unsupported schema version.")
    run = payload.get("run")
    dataset = payload.get("dataset")
    predictions = payload.get("predictions")
    run = _required_mapping(
        run, "run", {
            "run_id", "timestamp_utc", "split", "metric_configuration", "snapshot",
            "producer", "software", "evaluation_origin_declaration",
            "origin_declaration_is_self_reported", "random_seeds",
            "metric_calculations_are_deterministic", "serialized_key_order_is_stable",
            "byte_for_byte_reproducibility_claimed",
        }
    )
    dataset = _required_mapping(dataset, "dataset", {"family", "dataset_id", "version"})
    predictions = _required_mapping(
        predictions, "predictions",
        {"sha256", "format_version", "prediction_schema_version", "snapshot_id", "snapshot_manifest_sha256"},
    )
    if not re.fullmatch(r"eval-[a-f0-9]{32}", str(run["run_id"])):
        raise FinalTestError("Validation result run_id is invalid.")
    _utc(run["timestamp_utc"], "validation result timestamp_utc")
    if (
        not isinstance(predictions["sha256"], str)
        or not _SHA256.fullmatch(predictions["sha256"])
        or type(predictions["format_version"]) is not int
        or predictions["format_version"] != 2
        or type(predictions["prediction_schema_version"]) is not int
        or predictions["prediction_schema_version"] != 1
    ):
        raise FinalTestError("Validation result prediction provenance is invalid or incomplete.")
    if (
        predictions["snapshot_id"] != snapshot.get("snapshot_id")
        or predictions["snapshot_manifest_sha256"] != snapshot.get("manifest_sha256")
    ):
        raise FinalTestError("Validation prediction provenance does not match the frozen snapshot.")
    counts = _required_mapping(
        payload["counts"], "counts",
        {"dataset_examples_total", "selected_split_examples", "prediction_records"},
    )
    selected_count = counts["selected_split_examples"]
    total_count = counts["dataset_examples_total"]
    prediction_count = counts["prediction_records"]
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in counts.values()
    ):
        raise FinalTestError("Validation result counts must be non-negative integers.")
    if (
        isinstance(selected_count, bool)
        or not isinstance(selected_count, int)
        or selected_count <= 0
        or isinstance(total_count, bool)
        or not isinstance(total_count, int)
        or total_count < selected_count
        or isinstance(prediction_count, bool)
        or not isinstance(prediction_count, int)
        or prediction_count != selected_count
    ):
        raise FinalTestError("Validation result counts do not show complete prediction coverage.")
    _validate_validation_metrics(payload["metrics"])
    metrics = payload["metrics"]
    if (
        metrics["retrieval"]["query_count"] != selected_count
        or metrics["final_verdict"]["sample_count"] != selected_count
        or metrics["insufficient_evidence"]["classification"]["sample_count"] != selected_count
    ):
        raise FinalTestError("Validation result metric sample counts do not match split coverage.")
    for name in ("gold_pair_nli", "retrieved_nli"):
        nli = metrics[name]
        if (
            nli["classification"]["sample_count"] != nli["scored_pair_count"]
            or nli["scored_pair_count"] + nli["missing_prediction_count"] != nli["gold_pair_count"]
        ):
            raise FinalTestError(f"Validation result {name} counts are inconsistent.")
    if (
        metrics["insufficient_evidence"]["gold_insufficient_count"] < 0
        or metrics["insufficient_evidence"]["gold_conflicting_evidence_count"] < 0
        or metrics["insufficient_evidence"]["gold_insufficient_count"]
        + metrics["insufficient_evidence"]["gold_conflicting_evidence_count"] > selected_count
    ):
        raise FinalTestError("Validation result insufficient-evidence strata counts are invalid.")
    if run.get("split") != EvaluationSplit.VALIDATION.value:
        raise FinalTestError("Model selection reference must be a validation-split result.")
    expected_metrics = {
        "precision_k": metric_config.precision_k,
        "recall_k": metric_config.recall_k,
        "mrr_k": metric_config.mrr_k,
    }
    if run.get("metric_configuration") != expected_metrics:
        raise FinalTestError("Validation result metric configuration differs from the frozen final plan.")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in run["metric_configuration"].values()
    ):
        raise FinalTestError("Validation result metric configuration is invalid.")
    if dataset.get("family") != DatasetFamily.AI_SPECIFIC.value:
        raise FinalTestError("Model selection reference must be AI-specific.")
    run_snapshot = run.get("snapshot")
    run_snapshot = _required_mapping(
        run_snapshot, "run.snapshot", {"snapshot_id", "manifest_sha256", "processed_files_sha256"}
    )
    expected_processed_digest = snapshot.get("processed_files_sha256")
    if expected_processed_digest is None:
        from evaluation.runner import _verified_snapshot_digest

        expected_processed_digest = _verified_snapshot_digest(snapshot)
    if (
        run_snapshot.get("snapshot_id") != snapshot.get("snapshot_id")
        or run_snapshot.get("manifest_sha256") != snapshot.get("manifest_sha256")
        or run_snapshot.get("processed_files_sha256") != expected_processed_digest
        or dataset.get("dataset_id") != bundle.dataset_id
        or dataset.get("version") != bundle.dataset_version
        or dataset.get("sha256_computed") != expected_processed_digest
    ):
        raise FinalTestError("Validation result does not match the final-test snapshot and dataset.")
    producer = run.get("producer")
    producer = _required_mapping(
        producer, "run.producer", {"name", "model_id", "model_revision", "seed", "configuration"}
    )
    _required_text_field(producer.get("name"), "run.producer.name")
    _required_text_field(producer.get("model_id"), "run.producer.model_id")
    if producer.get("model_revision") is not None:
        _required_text_field(producer.get("model_revision"), "run.producer.model_revision")
    if producer.get("seed") is not None and (
        isinstance(producer["seed"], bool) or not isinstance(producer["seed"], int)
    ):
        raise FinalTestError("Validation result producer seed is invalid.")
    if not isinstance(producer.get("configuration"), dict):
        raise FinalTestError("Validation result producer configuration is invalid.")
    software = _required_mapping(
        run.get("software"), "run.software",
        {"python", "packages", "platform", "machine", "git_commit", "git_worktree_dirty"},
    )
    for software_field in ("python", "platform", "machine"):
        _required_text_field(software.get(software_field), f"run.software.{software_field}")
    if not isinstance(software.get("packages"), dict):
        raise FinalTestError("Validation result software package provenance is invalid.")
    if software.get("git_commit") is not None and not isinstance(software["git_commit"], str):
        raise FinalTestError("Validation result Git commit provenance is invalid.")
    if software.get("git_worktree_dirty") is not None and type(software["git_worktree_dirty"]) is not bool:
        raise FinalTestError("Validation result Git worktree state is invalid.")
    if run.get("origin_declaration_is_self_reported") is not True:
        raise FinalTestError("Validation result must mark prediction origin as self-reported.")
    if run.get("evaluation_origin_declaration") not in {"benchmark_candidate", "synthetic_test"}:
        raise FinalTestError("Validation result origin declaration is invalid.")
    if run.get("evaluation_origin_declaration") == "synthetic_test" and not _in_synthetic_test_context():
        raise FinalTestError("Production authorization cannot use a synthetic validation result.")
    if producer.get("name") != bundle.producer_name:
        raise FinalTestError("Validation result producer name does not match final predictions.")
    config_digest = _sha256_bytes(_canonical(dict(bundle.configuration)))
    if (
        producer.get("model_id") != bundle.model_id
        or producer.get("model_revision") != bundle.model_revision
        or producer.get("seed") != bundle.seed
        or _sha256_bytes(_canonical(producer.get("configuration", {}))) != config_digest
    ):
        raise FinalTestError("Validation result model/configuration does not match final predictions.")
    return _sha256_bytes(raw), str(run["run_id"])


def _make_authorization(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    validation_result_path: str | Path,
    *,
    approved_by: str,
    purpose: str,
    approval_reason: str,
    validation_selection_rationale: str,
    validation_result_attested_by: str,
    validation_result_attestation: str,
    metric_config: MetricConfig,
    model_artifact_path: str | Path | None = None,
    now: datetime | None = None,
    expires_at_utc: str | None = None,
    operational_governance_verified: bool = False,
    source_permissions_verified: bool = False,
    governance_review_reference: str = "",
) -> FinalTestAuthorization:
    allow_synthetic = _in_synthetic_test_context()
    try:
        verified = load_verified_snapshot(snapshot_directory)
    except SnapshotError as exc:
        raise FinalTestError(f"Snapshot verification failed: {exc}") from exc
    snapshot = verified.snapshot_manifest
    manifest = verified.dataset.manifest
    if manifest.family != DatasetFamily.AI_SPECIFIC or snapshot.get("format_version") != 2:
        raise FinalTestError("Final-test authorization requires an AI-specific snapshot format v2.")
    try:
        raw_predictions = Path(predictions_path).read_bytes()
    except OSError as exc:
        raise FinalTestError(f"Could not read prediction bundle: {exc}") from exc
    bundle = load_prediction_bundle(predictions_path)
    if _sha256_bytes(raw_predictions) != bundle.sha256:
        raise FinalTestError("Prediction bundle changed while its authorization was being prepared.")
    if bundle.format_version != 2 or bundle.split != EvaluationSplit.TEST:
        raise FinalTestError("Final-test authorization requires a snapshot-bound v2 test bundle.")
    if bundle.origin_declaration == "synthetic_test" and not allow_synthetic:
        raise FinalTestError("Production final-test authorization rejects synthetic-origin bundles.")
    if bundle.snapshot_id != verified.snapshot_id or bundle.snapshot_manifest_sha256 != verified.manifest_sha256:
        raise FinalTestError("Prediction bundle is not bound to the verified snapshot.")
    if bundle.dataset_id != manifest.dataset_id or bundle.dataset_version != manifest.version or bundle.family != manifest.family:
        raise FinalTestError("Prediction dataset identity does not match the verified snapshot.")
    if bundle.model_id is None:
        raise FinalTestError("Final-test producer metadata must include model_id.")
    _validate_producer_provenance(bundle)
    if not isinstance(metric_config, MetricConfig):
        raise FinalTestError("metric_config must be a MetricConfig instance.")
    if not allow_synthetic and (
        operational_governance_verified is not True
        or source_permissions_verified is not True
        or not isinstance(governance_review_reference, str)
        or not governance_review_reference.strip()
    ):
        raise FinalTestError(
            "Final-test authorization requires documented operational governance and source-permission review."
        )

    artifact_hash: str | None = None
    artifact_algorithm: str | None = None
    artifact_path: str | None = None
    if model_artifact_path is not None:
        original_path = Path(model_artifact_path)
        if original_path.is_symlink():
            raise FinalTestError("Model artifact path must not be a symbolic link.")
        try:
            path = original_path.resolve(strict=True)
        except OSError as exc:
            raise FinalTestError(f"Could not resolve model artifact path: {exc}") from exc
        artifact_hash, artifact_algorithm = _artifact_digest(path)
        declared_hash = bundle.configuration.get("model_artifact_sha256")
        if declared_hash is not None and declared_hash != artifact_hash:
            raise FinalTestError("Model artifact hash does not match producer configuration.")
        artifact_path = str(path)
    else:
        if bundle.configuration.get("model_artifact_sha256") is not None:
            raise FinalTestError(
                "Producer configuration declares a model artifact digest, but no local artifact "
                "was supplied for verification."
            )
        if bundle.model_revision is None:
            raise FinalTestError(
                "Final-test provenance requires a local model artifact digest or immutable model revision."
            )
        if not _IMMUTABLE_REVISION.fullmatch(bundle.model_revision.casefold()):
            raise FinalTestError("Mutable or unrecognized model revisions cannot authorize final test.")

    validation_hash, validation_run_id = _validation_reference(
        Path(validation_result_path), snapshot, bundle, metric_config
    )
    if allow_synthetic:
        if any(
            not _has_synthetic_metadata(
                example, verified.dataset.metadata_for(example.example_id)
            )
            for example in verified.dataset.examples
        ):
            raise FinalTestError("Test-only final-test fixtures require a synthetic marker on every record.")
    elif manifest.eligibility_status is None or manifest.eligibility_status.value != "approved":
        # The full runner also checks each source and all annotation fields before
        # authorization consumption. This early check prevents malformed plans.
        raise FinalTestError("Final-test dataset eligibility must be approved.")
    if not allow_synthetic:
        from evaluation.runner import _prediction_index, _validate_ai_specific_scoring_readiness

        _validate_ai_specific_scoring_readiness(manifest, verified.dataset.examples)
        test_examples = tuple(
            item for item in verified.dataset.examples if item.split == EvaluationSplit.TEST
        )
        if not test_examples:
            raise FinalTestError("Frozen snapshot has no test records.")
        _prediction_index(bundle, test_examples)

    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise FinalTestError("Authorization creation time must be timezone-aware.")
    issued = now.astimezone(UTC)
    expires = _utc(expires_at_utc, "expires_at_utc") if expires_at_utc else issued + timedelta(days=7)
    git_commit, source_fingerprint = _code_fingerprint()
    python_version, env_fingerprint = _environment_fingerprint()
    return FinalTestAuthorization(
        authorization_id=f"final-test-{uuid_hex()}",
        approved_by=_required_text(approved_by, "approved_by"),
        purpose=_required_text(purpose, "purpose"),
        approval_reason=_required_text(approval_reason, "approval_reason"),
        validation_selection_rationale=_required_text(
            validation_selection_rationale, "validation_selection_rationale"
        ),
        issued_at_utc=issued.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        expires_at_utc=expires.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        dataset_id=manifest.dataset_id,
        dataset_version=manifest.version,
        snapshot_id=verified.snapshot_id,
        snapshot_manifest_sha256=verified.manifest_sha256,
        prediction_sha256=_sha256_bytes(raw_predictions),
        metric_configuration={
            "precision_k": metric_config.precision_k,
            "recall_k": metric_config.recall_k,
            "mrr_k": metric_config.mrr_k,
        },
        producer_name=bundle.producer_name,
        model_id=bundle.model_id,
        model_revision=bundle.model_revision or "artifact-pinned",
        model_artifact_sha256=artifact_hash,
        model_artifact_hash_algorithm=artifact_algorithm,
        model_artifact_path=artifact_path,
        producer_seed=bundle.seed,
        producer_configuration_sha256=_sha256_bytes(_canonical(dict(bundle.configuration))),
        validation_result_sha256=validation_hash,
        validation_result_run_id=validation_run_id,
        validation_result_provenance=VALIDATION_RESULT_PROVENANCE,
        validation_result_attested_by=_required_text(
            validation_result_attested_by, "validation_result_attested_by"
        ),
        validation_result_attestation=_required_text(
            validation_result_attestation, "validation_result_attestation"
        ),
        validation_snapshot_id=verified.snapshot_id,
        validation_manifest_sha256=verified.manifest_sha256,
        operational_governance_verified=operational_governance_verified,
        source_permissions_verified=source_permissions_verified,
        governance_review_reference=governance_review_reference,
        git_commit=git_commit,
        code_fingerprint_sha256=source_fingerprint,
        python_version=python_version,
        environment_fingerprint_sha256=env_fingerprint,
    )


def uuid_hex() -> str:
    import uuid
    return uuid.uuid4().hex


def _has_synthetic_metadata(example: Any, metadata: Any) -> bool:
    keys = {"origin", "origin_declaration", "dataset_origin", "fixture_origin"}

    def marked(values: Any) -> bool:
        items = values.items() if isinstance(values, Mapping) else values
        try:
            return any(
                isinstance(key, str) and key.casefold() in keys and value == "synthetic_test"
                for key, value in items
            )
        except (TypeError, ValueError):
            return False

    return marked(metadata) or any(marked(source.metadata) for source in example.sources)


def create_final_test_authorization(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    validation_result_path: str | Path,
    *,
    approved_by: str,
    purpose: str,
    approval_reason: str,
    validation_selection_rationale: str,
    validation_result_attested_by: str,
    validation_result_attestation: str,
    metric_config: MetricConfig = MetricConfig(),
    model_artifact_path: str | Path | None = None,
    expires_at_utc: str | None = None,
    operational_governance_verified: bool = False,
    source_permissions_verified: bool = False,
    governance_review_reference: str = "",
) -> FinalTestAuthorization:
    """Prepare a local approval artifact for exact frozen, non-synthetic inputs."""
    return _make_authorization(
        snapshot_directory, predictions_path, validation_result_path,
        approved_by=approved_by, purpose=purpose, approval_reason=approval_reason,
        validation_selection_rationale=validation_selection_rationale,
        validation_result_attested_by=validation_result_attested_by,
        validation_result_attestation=validation_result_attestation,
        metric_config=metric_config, model_artifact_path=model_artifact_path,
        expires_at_utc=expires_at_utc,
        operational_governance_verified=operational_governance_verified,
        source_permissions_verified=source_permissions_verified,
        governance_review_reference=governance_review_reference,
    )


def write_final_test_authorization(
    authorization: FinalTestAuthorization, path: str | Path
) -> None:
    """Create a new authorization file without overwriting an existing artifact."""
    if not isinstance(authorization, FinalTestAuthorization):
        raise FinalTestError("authorization must be a FinalTestAuthorization instance.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(authorization.to_json())
    except FileExistsError as exc:
        raise FinalTestError("Refusing to overwrite an existing authorization artifact.") from exc
    except OSError as exc:
        raise FinalTestError(f"Could not write authorization artifact: {exc}") from exc


def _validate_authorization_for_run(
    authorization: FinalTestAuthorization,
    *,
    snapshot: Mapping[str, Any],
    bundle: PredictionBundle,
    metric_config: MetricConfig,
    validation_result_path: Path,
) -> None:
    allow_synthetic = _in_synthetic_test_context()
    if not allow_synthetic and (
        authorization.operational_governance_verified is not True
        or authorization.source_permissions_verified is not True
        or not authorization.governance_review_reference.strip()
    ):
        raise FinalTestError(
            "Final-test authorization lacks verified operational governance or source permissions."
        )
    now = datetime.now(UTC)
    if now >= _utc(authorization.expires_at_utc, "expires_at_utc"):
        raise FinalTestError("Final-test authorization has expired.")
    if now < _utc(authorization.issued_at_utc, "issued_at_utc"):
        raise FinalTestError("Final-test authorization is not yet valid.")
    if authorization.metric_configuration != {
        "precision_k": metric_config.precision_k,
        "recall_k": metric_config.recall_k,
        "mrr_k": metric_config.mrr_k,
    }:
        raise FinalTestError("Metric configuration differs from the approved final-test plan.")
    if (
        authorization.snapshot_id != snapshot.get("snapshot_id")
        or authorization.snapshot_manifest_sha256 != snapshot.get("manifest_sha256")
        or authorization.dataset_id != bundle.dataset_id
        or authorization.dataset_version != bundle.dataset_version
        or bundle.split != EvaluationSplit.TEST
        or bundle.format_version != 2
    ):
        raise FinalTestError("Authorization does not match the frozen snapshot, dataset, or test split.")
    if authorization.prediction_sha256 != bundle.sha256:
        raise FinalTestError("Prediction bytes differ from the approved final-test plan.")
    config_digest = _sha256_bytes(_canonical(dict(bundle.configuration)))
    if (
        authorization.producer_name != bundle.producer_name
        or authorization.model_id != bundle.model_id
        or authorization.model_revision != (bundle.model_revision or "artifact-pinned")
        or authorization.producer_seed != bundle.seed
        or authorization.producer_configuration_sha256 != config_digest
    ):
        raise FinalTestError("Producer/model provenance differs from the approved final-test plan.")
    _validate_producer_provenance(bundle)
    if authorization.model_artifact_path is not None:
        digest, algorithm = _artifact_digest(Path(authorization.model_artifact_path))
        if digest != authorization.model_artifact_sha256 or algorithm != authorization.model_artifact_hash_algorithm:
            raise FinalTestError("Local model artifact no longer matches its approved digest.")
    elif not _IMMUTABLE_REVISION.fullmatch(authorization.model_revision.casefold()):
        raise FinalTestError("Approved model revision is not immutable.")
    validation_hash, validation_run_id = _validation_reference(
        validation_result_path, snapshot, bundle, metric_config
    )
    if (
        validation_hash != authorization.validation_result_sha256
        or validation_run_id != authorization.validation_result_run_id
        or authorization.validation_result_provenance != VALIDATION_RESULT_PROVENANCE
        or authorization.validation_snapshot_id != snapshot.get("snapshot_id")
        or authorization.validation_manifest_sha256 != snapshot.get("manifest_sha256")
    ):
        raise FinalTestError("Validation selection reference differs from the approved plan.")
    commit, source_fingerprint = _code_fingerprint()
    python_version, environment_fingerprint = _environment_fingerprint()
    if (
        commit != authorization.git_commit
        or source_fingerprint != authorization.code_fingerprint_sha256
        or python_version != authorization.python_version
        or environment_fingerprint != authorization.environment_fingerprint_sha256
    ):
        raise FinalTestError("Code or runtime environment differs from the approved final-test plan.")


def _consume_final_test_attempt(
    attempt: _FinalTestAttempt, context: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Validate and consume the scoped attempt immediately before metric scoring."""
    from evaluation.run_ledger import consume_authorization, initialize_ledger
    from evaluation.runner import _current_final_test_attempt

    if _current_final_test_attempt() is not attempt or attempt.consumed:
        raise FinalTestError("Final-test scoring has no active, unused authorization attempt.")
    authorization = attempt.authorization
    _validate_authorization_for_run(
        authorization,
        snapshot=context["snapshot"],
        bundle=context["bundle"],
        metric_config=attempt.metric_config,
        validation_result_path=attempt.validation_result_path,
    )
    database_path, checkpoint_path = _effective_final_test_ledger_paths()
    initialize_ledger(database_path, checkpoint_path)
    event_id = consume_authorization(
        database_path,
        checkpoint_path,
        authorization_id=authorization.authorization_id,
        run_id=attempt.run_id,
        provenance={
            "authorization_sha256": attempt.authorization_sha256,
            "approved_by": authorization.approved_by,
            "purpose": authorization.purpose,
            "approval_reason": authorization.approval_reason,
            "validation_selection_rationale": authorization.validation_selection_rationale,
            "validation_result_run_id": authorization.validation_result_run_id,
            "validation_result_provenance": authorization.validation_result_provenance,
            "validation_result_attested_by": authorization.validation_result_attested_by,
            "validation_result_attestation": authorization.validation_result_attestation,
            "snapshot_id": context["snapshot"]["snapshot_id"],
            "snapshot_manifest_sha256": context["snapshot"]["manifest_sha256"],
            "prediction_sha256": context["bundle"].sha256,
            "dataset_id": context["manifest"].dataset_id,
            "dataset_version": context["manifest"].version,
            "split": context["split"].value,
            "model_id": context["bundle"].model_id,
            "model_revision": context["bundle"].model_revision,
            "producer_configuration_sha256": authorization.producer_configuration_sha256,
            "validation_result_sha256": authorization.validation_result_sha256,
            "metric_configuration": {
                "precision_k": attempt.metric_config.precision_k,
                "recall_k": attempt.metric_config.recall_k,
                "mrr_k": attempt.metric_config.mrr_k,
            },
        },
    )
    attempt.consumed = True
    attempt.consumption_event_id = event_id
    return {
        "authorization_id": authorization.authorization_id,
        "approved_by": authorization.approved_by,
        "purpose": authorization.purpose,
        "approval_reason": authorization.approval_reason,
        "validation_selection_rationale": authorization.validation_selection_rationale,
        "issued_at_utc": authorization.issued_at_utc,
        "validation_result_sha256": authorization.validation_result_sha256,
        "validation_result_run_id": authorization.validation_result_run_id,
        "validation_result_provenance": authorization.validation_result_provenance,
        "validation_result_attested_by": authorization.validation_result_attested_by,
        "validation_result_attestation": authorization.validation_result_attestation,
        "authorization_sha256": attempt.authorization_sha256,
        "model_artifact_sha256": authorization.model_artifact_sha256,
        "producer_configuration_sha256": authorization.producer_configuration_sha256,
        "code_fingerprint_sha256": authorization.code_fingerprint_sha256,
        "environment_fingerprint_sha256": authorization.environment_fingerprint_sha256,
        "run_id": attempt.run_id,
        "consumption_event_id": event_id,
        "single_use": True,
    }


def _run_final_test(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    authorization_path: str | Path,
    validation_result_path: str | Path,
    *,
    metric_config: MetricConfig = MetricConfig(),
):
    from evaluation.run_ledger import record_terminal_event
    from evaluation.runner import _run_snapshot_evaluation_impl

    synthetic_test_context = _in_synthetic_test_context()
    if not synthetic_test_context and not FINAL_TEST_EVALUATION_ENABLED:
        raise FinalTestError(
            "Real AI-specific final-test evaluation remains disabled until operational "
            "governance and source permissions are verified and the project gate is enabled."
        )

    try:
        authorization_bytes = Path(authorization_path).read_bytes()
    except OSError as exc:
        raise FinalTestError(f"Could not read authorization artifact: {exc}") from exc
    authorization = FinalTestAuthorization.from_bytes(authorization_bytes)
    authorization_digest = _sha256_bytes(authorization_bytes)
    auth = authorization
    run_id = f"final-run-{uuid_hex()}"
    attempt = _FinalTestAttempt(
        authorization=auth,
        authorization_sha256=authorization_digest,
        run_id=run_id,
        validation_result_path=Path(validation_result_path),
        metric_config=metric_config,
    )
    try:
        from evaluation.runner import _final_test_attempt_context

        with _final_test_attempt_context(attempt):
            result = _run_snapshot_evaluation_impl(
                snapshot_directory,
                predictions_path,
                split=EvaluationSplit.TEST,
                metric_config=metric_config,
            )
        database_path, checkpoint_path = _effective_final_test_ledger_paths()
        record_terminal_event(
            database_path, checkpoint_path,
            authorization_id=auth.authorization_id,
            run_id=run_id,
            outcome="completed",
            result_sha256=_sha256_bytes(result.to_json().encode("utf-8")),
        )
        return result
    except BaseException as exc:
        if attempt.consumed:
            outcome = "interrupted" if not isinstance(exc, Exception) else "failed"
            try:
                database_path, checkpoint_path = _effective_final_test_ledger_paths()
                record_terminal_event(
                    database_path, checkpoint_path,
                    authorization_id=auth.authorization_id,
                    run_id=run_id,
                    outcome=outcome,
                    error_type=type(exc).__name__,
                )
            except Exception as ledger_exc:
                raise FinalTestError(
                    f"Final-test attempt was consumed, but failure recording also failed: {ledger_exc}"
                ) from exc
        raise


def run_final_test_evaluation(
    snapshot_directory: str | Path,
    predictions_path: str | Path,
    authorization_path: str | Path,
    validation_result_path: str | Path,
    *,
    metric_config: MetricConfig = MetricConfig(),
):
    """Run one authorized test evaluation; disabled pending governance verification."""
    if not FINAL_TEST_EVALUATION_ENABLED:
        raise FinalTestError(
            "Real AI-specific final-test evaluation remains disabled until operational "
            "governance and source permissions are verified and the project gate is enabled."
        )
    return _run_final_test(
        snapshot_directory, predictions_path, authorization_path, validation_result_path,
        metric_config=metric_config,
    )
