"""Versioned local prediction bundles for evaluation runs.

This module parses supplied predictions only. It does not create predictions,
contact a network, or run a model.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from evaluation.schema import DatasetFamily, EvaluationSplit, FinalVerdict, NliLabel


PREDICTION_FORMAT_VERSION = 1
SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION = 2
PREDICTION_SCHEMA_VERSION = 1
_ORIGIN_DECLARATIONS = {"synthetic_test", "benchmark_candidate"}
_V1_BUNDLE_FIELDS = {
    "format_version", "dataset", "origin_declaration", "producer", "predictions"
}
_V2_BUNDLE_FIELDS = _V1_BUNDLE_FIELDS | {"snapshot", "prediction_schema_version"}
_DATASET_FIELDS = {"dataset_id", "version", "family", "split"}
_SNAPSHOT_FIELDS = {"snapshot_id", "manifest_sha256"}
_SNAPSHOT_ID_PATTERN = re.compile(r"^sha256-[a-f0-9]{64}$")
_SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")
_PRODUCER_FIELDS = {"name", "model_id", "model_revision", "seed", "configuration"}
_PREDICTION_FIELDS = {
    "example_id",
    "verdict",
    "retrieved_evidence_ids",
    "gold_pair_nli_predictions",
    "retrieved_nli_predictions",
    "subclaim_attributions",
}


class PredictionBundleError(ValueError):
    """Raised when a local prediction bundle is malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class NliPrediction:
    evidence_id: str
    label: NliLabel | None


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    example_id: str
    verdict: FinalVerdict
    retrieved_evidence_ids: tuple[str, ...]
    gold_pair_nli_predictions: tuple[NliPrediction, ...]
    retrieved_nli_predictions: tuple[NliPrediction, ...]
    subclaim_attributions: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class PredictionBundle:
    dataset_id: str
    dataset_version: str
    family: DatasetFamily
    split: EvaluationSplit
    # Self-reported provenance only. The runner never treats this value as
    # authorization to bypass eligibility or annotation requirements.
    origin_declaration: str
    producer_name: str
    model_id: str | None
    model_revision: str | None
    seed: int | None
    configuration: Mapping[str, Any]
    predictions: tuple[PredictionRecord, ...]
    source_name: str
    sha256: str
    format_version: int = PREDICTION_FORMAT_VERSION
    prediction_schema_version: int = PREDICTION_SCHEMA_VERSION
    snapshot_id: str | None = None
    snapshot_manifest_sha256: str | None = None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant {value!r} is not allowed.")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object while rejecting repeated keys at every JSON depth."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PredictionBundleError(f"Duplicate JSON object key {key!r}.")
        result[key] = value
    return result


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PredictionBundleError(f"{field} must be a JSON object.")
    return value


def _validate_finite_numbers(value: Any, field: str = "prediction bundle") -> None:
    """Reject exponent values that JSON decoders may turn into infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        raise PredictionBundleError(f"{field} contains a non-finite number.")
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite_numbers(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite_numbers(item, f"{field}[{index}]")


def _exact_fields(
    value: dict[str, Any], *, required: set[str], allowed: set[str], field: str
) -> None:
    missing = sorted(required - value.keys())
    extra = sorted(value.keys() - allowed)
    if missing:
        raise PredictionBundleError(f"{field} is missing required fields: {', '.join(missing)}.")
    if extra:
        raise PredictionBundleError(f"{field} contains unsupported fields: {', '.join(extra)}.")


def _text(value: object, field: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise PredictionBundleError(f"{field} must be a non-empty string.")
    return value


def _enum(value: object, enum_type: type, field: str):
    if not isinstance(value, str):
        raise PredictionBundleError(f"{field} must be a declared string value.")
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in enum_type)
        raise PredictionBundleError(f"{field} must be one of: {allowed}.") from exc


def _string_list(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise PredictionBundleError(f"{field} must be a JSON array of strings.")
    result = tuple(_text(item, field) for item in value)
    if len(result) != len(set(result)):
        raise PredictionBundleError(f"{field} must not contain duplicate IDs.")
    return result  # type: ignore[return-value]


def _nli_predictions(value: object, field: str) -> tuple[NliPrediction, ...]:
    if not isinstance(value, list):
        raise PredictionBundleError(f"{field} must be a JSON array.")
    results = []
    seen_ids: set[str] = set()
    for index, raw_item in enumerate(value):
        item = _object(raw_item, f"{field}[{index}]")
        _exact_fields(
            item,
            required={"evidence_id", "label"},
            allowed={"evidence_id", "label"},
            field=f"{field}[{index}]",
        )
        evidence_id = _text(item["evidence_id"], f"{field}[{index}].evidence_id")
        if evidence_id in seen_ids:
            raise PredictionBundleError(f"{field} contains duplicate evidence ID {evidence_id!r}.")
        seen_ids.add(evidence_id)
        raw_label = item["label"]
        label = None if raw_label is None else _enum(raw_label, NliLabel, f"{field}[{index}].label")
        results.append(NliPrediction(evidence_id, label))
    return tuple(results)


def _attributions(value: object, field: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        raise PredictionBundleError(f"{field} must be a JSON array.")
    result = []
    for index, raw_item in enumerate(value):
        item = _object(raw_item, f"{field}[{index}]")
        _exact_fields(
            item,
            required={"subclaim_id", "evidence_id"},
            allowed={"subclaim_id", "evidence_id"},
            field=f"{field}[{index}]",
        )
        result.append((
            _text(item["subclaim_id"], f"{field}[{index}].subclaim_id"),
            _text(item["evidence_id"], f"{field}[{index}].evidence_id"),
        ))
    if len(result) != len(set(result)):
        raise PredictionBundleError(f"{field} must not contain duplicate attribution pairs.")
    return tuple(result)  # type: ignore[return-value]


def _prediction_record(raw_record: object, index: int) -> PredictionRecord:
    field = f"predictions[{index}]"
    record = _object(raw_record, field)
    _exact_fields(
        record,
        required=_PREDICTION_FIELDS,
        allowed=_PREDICTION_FIELDS,
        field=field,
    )
    example_id = _text(record["example_id"], f"{field}.example_id")
    verdict = _enum(record["verdict"], FinalVerdict, f"{field}.verdict")
    retrieved_ids = _string_list(record["retrieved_evidence_ids"], f"{field}.retrieved_evidence_ids")
    gold_nli = _nli_predictions(record["gold_pair_nli_predictions"], f"{field}.gold_pair_nli_predictions")
    retrieved_nli = _nli_predictions(
        record["retrieved_nli_predictions"], f"{field}.retrieved_nli_predictions"
    )
    not_retrieved = {item.evidence_id for item in retrieved_nli} - set(retrieved_ids)
    if not_retrieved:
        raise PredictionBundleError(
            f"{field}.retrieved_nli_predictions references evidence not present in "
            f"retrieved_evidence_ids: {', '.join(sorted(not_retrieved))}."
        )
    attributions = _attributions(record["subclaim_attributions"], f"{field}.subclaim_attributions")
    return PredictionRecord(
        example_id=example_id,
        verdict=verdict,
        retrieved_evidence_ids=retrieved_ids,
        gold_pair_nli_predictions=gold_nli,
        retrieved_nli_predictions=retrieved_nli,
        subclaim_attributions=attributions,
    )


def load_prediction_bundle(path: str | Path) -> PredictionBundle:
    """Read and validate a legacy v1 or snapshot-bound v2 JSON bundle."""
    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise PredictionBundleError(f"Prediction file was not found: {bundle_path}")
    try:
        raw_bytes = bundle_path.read_bytes()
        payload = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except PredictionBundleError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise PredictionBundleError(f"Could not read prediction JSON {bundle_path}: {exc}") from exc

    root = _object(payload, "prediction bundle")
    _validate_finite_numbers(root)
    if "format_version" not in root:
        raise PredictionBundleError("prediction bundle is missing required field 'format_version'.")
    version = root["format_version"]
    if type(version) is not int or version not in {
        PREDICTION_FORMAT_VERSION,
        SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION,
    }:
        raise PredictionBundleError(
            "format_version must be 1 (legacy) or 2 (snapshot-bound); "
            f"got {version!r}."
        )
    bundle_fields = (
        _V1_BUNDLE_FIELDS
        if version == PREDICTION_FORMAT_VERSION
        else _V2_BUNDLE_FIELDS
    )
    _exact_fields(
        root,
        required=bundle_fields,
        allowed=bundle_fields,
        field="prediction bundle",
    )

    snapshot_id: str | None = None
    snapshot_manifest_sha256: str | None = None
    prediction_schema_version = PREDICTION_SCHEMA_VERSION
    if version == SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION:
        snapshot = _object(root["snapshot"], "snapshot")
        _exact_fields(
            snapshot,
            required=_SNAPSHOT_FIELDS,
            allowed=_SNAPSHOT_FIELDS,
            field="snapshot",
        )
        snapshot_id = _text(snapshot["snapshot_id"], "snapshot.snapshot_id")
        snapshot_manifest_sha256 = _text(
            snapshot["manifest_sha256"], "snapshot.manifest_sha256"
        )
        if not _SNAPSHOT_ID_PATTERN.fullmatch(snapshot_id):
            raise PredictionBundleError(
                "snapshot.snapshot_id must use sha256- followed by 64 lowercase hex characters."
            )
        if not _SHA256_PATTERN.fullmatch(snapshot_manifest_sha256):
            raise PredictionBundleError(
                "snapshot.manifest_sha256 must contain 64 lowercase hex characters."
            )
        prediction_schema_version = root["prediction_schema_version"]
        if type(prediction_schema_version) is not int or prediction_schema_version != PREDICTION_SCHEMA_VERSION:
            raise PredictionBundleError(
                f"prediction_schema_version must be {PREDICTION_SCHEMA_VERSION}."
            )

    dataset = _object(root["dataset"], "dataset")
    _exact_fields(dataset, required=_DATASET_FIELDS, allowed=_DATASET_FIELDS, field="dataset")
    dataset_id = _text(dataset["dataset_id"], "dataset.dataset_id")
    dataset_version = _text(dataset["version"], "dataset.version")
    family = _enum(dataset["family"], DatasetFamily, "dataset.family")
    split = _enum(dataset["split"], EvaluationSplit, "dataset.split")

    # This is untrusted producer metadata, not a test-mode or eligibility flag.
    origin = _text(root["origin_declaration"], "origin_declaration")
    if origin not in _ORIGIN_DECLARATIONS:
        raise PredictionBundleError(
            "origin_declaration must be 'synthetic_test' or 'benchmark_candidate'."
        )

    producer = _object(root["producer"], "producer")
    _exact_fields(
        producer,
        required={"name"},
        allowed=_PRODUCER_FIELDS,
        field="producer",
    )
    producer_name = _text(producer["name"], "producer.name")
    model_id = _text(producer.get("model_id"), "producer.model_id", nullable=True)
    model_revision = _text(
        producer.get("model_revision"), "producer.model_revision", nullable=True
    )
    seed = producer.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise PredictionBundleError("producer.seed must be an integer or null.")
    configuration = producer.get("configuration", {})
    if not isinstance(configuration, dict):
        raise PredictionBundleError("producer.configuration must be a JSON object.")

    raw_predictions = root["predictions"]
    if not isinstance(raw_predictions, list):
        raise PredictionBundleError("predictions must be a JSON array.")
    predictions = tuple(
        _prediction_record(record, index) for index, record in enumerate(raw_predictions)
    )
    example_ids = [record.example_id for record in predictions]
    if len(example_ids) != len(set(example_ids)):
        raise PredictionBundleError("predictions contains duplicate example_id values.")

    return PredictionBundle(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        family=family,
        split=split,
        origin_declaration=origin,
        producer_name=producer_name,
        model_id=model_id,
        model_revision=model_revision,
        seed=seed,
        configuration=configuration,
        predictions=predictions,
        source_name=bundle_path.name,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        format_version=version,
        prediction_schema_version=prediction_schema_version,
        snapshot_id=snapshot_id,
        snapshot_manifest_sha256=snapshot_manifest_sha256,
    )
