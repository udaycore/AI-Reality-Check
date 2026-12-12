"""Adapt application verification results to versioned evaluation bundles.

This adapter preserves model outputs only. It does not create gold labels,
source records, dataset metadata, or model provenance that is absent from the
verification result. The caller must provide evaluation identifiers and bundle
metadata explicitly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from evaluation.predictions import (
    PREDICTION_FORMAT_VERSION,
    PREDICTION_SCHEMA_VERSION,
    SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION,
    NliPrediction,
    PredictionRecord,
)
from evaluation.schema import (
    DatasetManifest,
    EvaluationSplit,
    FinalVerdict,
    NliLabel,
)
from src.verdict_engine import ClassifiedEvidence, Verdict, VerificationResult

_VERDICT_MAP = {
    Verdict.SUPPORTED: FinalVerdict.SUPPORTED,
    Verdict.CONTRADICTED: FinalVerdict.REFUTED,
    Verdict.INSUFFICIENT: FinalVerdict.NOT_ENOUGH_EVIDENCE,
}


class VerificationAdapterError(ValueError):
    """A verification result cannot be represented safely by the evaluation schema."""

    def __init__(self, message: str, *, application_verdict: str | None = None) -> None:
        super().__init__(message)
        self.application_verdict = application_verdict


@dataclass(frozen=True, slots=True)
class AdaptedVerification:
    """Mapped prediction plus the original application output for traceability."""

    record: PredictionRecord
    application_claim: str
    application_verdict: str
    explanation: str
    subclaim_attribution_status: str


def _required_identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VerificationAdapterError(f"{field} must be a non-empty string.")
    return value


def adapt_verification_result(
    result: VerificationResult,
    *,
    example_id: str,
    subclaim_ids_by_text: Mapping[str, str] | None = None,
) -> AdaptedVerification:
    """Convert one actual pipeline result into a validated prediction record.

    ``example_id`` and any evaluation subclaim IDs must come from the evaluation
    dataset. If no text-to-ID mapping is supplied, attribution is explicitly
    marked unavailable and the version 1 record contains an empty attribution
    list. Callers evaluating annotated subclaims should supply the mapping.
    """
    application_verdict = str(getattr(result, "verdict", ""))
    if not isinstance(result, VerificationResult):
        raise VerificationAdapterError(
            "result must be a VerificationResult from the application pipeline.",
            application_verdict=application_verdict or None,
        )

    def require_identifier(value: object, field: str) -> str:
        try:
            return _required_identifier(value, field)
        except VerificationAdapterError as exc:
            exc.application_verdict = application_verdict or None
            raise

    try:
        example_id = require_identifier(example_id, "example_id")
        claim = require_identifier(result.claim, "result.claim")
        explanation = require_identifier(result.explanation, "result.explanation")
        verdict = _VERDICT_MAP[result.verdict]
    except (KeyError, TypeError) as exc:
        raise VerificationAdapterError(
            f"Unsupported or ambiguous application verdict {application_verdict!r}; "
            "no evaluation verdict was inferred.",
            application_verdict=application_verdict or None,
        ) from exc
    except VerificationAdapterError as exc:
        exc.application_verdict = application_verdict or None
        raise

    if not isinstance(result.evidence, (tuple, list)):
        raise VerificationAdapterError(
            "result.evidence must be a sequence of classified evidence records.",
            application_verdict=application_verdict,
        )
    if verdict in {FinalVerdict.SUPPORTED, FinalVerdict.REFUTED} and not result.evidence:
        raise VerificationAdapterError(
            f"Application verdict {application_verdict!r} requires retrieved evidence.",
            application_verdict=application_verdict,
        )

    evidence_ids: list[str] = []
    retrieved_nli: list[NliPrediction] = []
    evidence_subclaims: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for index, classified in enumerate(result.evidence):
        if not isinstance(classified, ClassifiedEvidence):
            raise VerificationAdapterError(
                f"result.evidence[{index}] must be a ClassifiedEvidence record.",
                application_verdict=application_verdict,
            )
        hit = getattr(classified, "hit", None)
        evidence = getattr(hit, "evidence", None)
        evidence_id = require_identifier(
            getattr(evidence, "evidence_id", None),
            f"result.evidence[{index}].evidence_id",
        )
        if evidence_id in seen_ids:
            raise VerificationAdapterError(
                f"Duplicate retrieved evidence ID {evidence_id!r}; the bundle cannot represent "
                "per-subclaim duplicate retrievals without ambiguity.",
                application_verdict=application_verdict,
            )
        seen_ids.add(evidence_id)
        evidence_ids.append(evidence_id)

        classification = getattr(classified, "classification", None)
        raw_label = getattr(classification, "label", None)
        try:
            if type(getattr(classification, "certainty_passed", None)) is not bool:
                raise ValueError("certainty_passed must be an explicit boolean")
            if not classification.certainty_passed:
                label = NliLabel.NEUTRAL
            elif isinstance(raw_label, NliLabel):
                label = raw_label
            else:
                label = NliLabel(raw_label)
        except (TypeError, ValueError) as exc:
            raise VerificationAdapterError(
                f"Retrieved evidence {evidence_id!r} has an unsupported NLI prediction "
                f"{raw_label!r} or certainty flag.",
                application_verdict=application_verdict,
            ) from exc
        retrieved_nli.append(NliPrediction(evidence_id=evidence_id, label=label))

        subclaim_text = getattr(classified, "subclaim", "")
        if subclaim_text is not None and subclaim_text != "":
            evidence_subclaims.append(
                (evidence_id, require_identifier(subclaim_text, "evidence subclaim"))
            )

    predicted_nli_labels = {item.label for item in retrieved_nli}
    if verdict == FinalVerdict.SUPPORTED and predicted_nli_labels != {NliLabel.ENTAILMENT}:
        raise VerificationAdapterError(
            "Supported application verdict is inconsistent with its retrieved NLI predictions.",
            application_verdict=application_verdict,
        )
    if verdict == FinalVerdict.REFUTED and predicted_nli_labels != {NliLabel.CONTRADICTION}:
        raise VerificationAdapterError(
            "Contradicted application verdict is inconsistent with its retrieved NLI predictions.",
            application_verdict=application_verdict,
        )

    attributions: list[tuple[str, str]] = []
    if subclaim_ids_by_text is None:
        attribution_status = "unavailable_no_evaluation_subclaim_id_mapping"
    else:
        if not isinstance(subclaim_ids_by_text, Mapping):
            raise VerificationAdapterError(
                "subclaim_ids_by_text must map application subclaim text to evaluation IDs.",
                application_verdict=application_verdict,
            )
        for text, subclaim_id in subclaim_ids_by_text.items():
            require_identifier(text, "subclaim mapping text")
            require_identifier(subclaim_id, f"subclaim ID for {text!r}")
        missing_text = sorted({text for _, text in evidence_subclaims} - subclaim_ids_by_text.keys())
        if missing_text:
            raise VerificationAdapterError(
                "No evaluation subclaim ID was supplied for application subclaim(s): "
                + ", ".join(repr(text) for text in missing_text),
                application_verdict=application_verdict,
            )
        attributions = [
            (subclaim_ids_by_text[text], evidence_id)
            for evidence_id, text in evidence_subclaims
        ]
        attribution_status = "mapped_from_explicit_evaluation_subclaim_ids"

    return AdaptedVerification(
        record=PredictionRecord(
            example_id=example_id,
            verdict=verdict,
            retrieved_evidence_ids=tuple(evidence_ids),
            # The application sees retrieved passages only; it has no gold-pair
            # annotation set from which to create these predictions.
            gold_pair_nli_predictions=(),
            retrieved_nli_predictions=tuple(retrieved_nli),
            subclaim_attributions=tuple(attributions),
        ),
        application_claim=claim,
        application_verdict=application_verdict,
        explanation=explanation,
        subclaim_attribution_status=attribution_status,
    )


def create_prediction_bundle_payload(
    predictions: Sequence[AdaptedVerification],
    *,
    manifest: DatasetManifest,
    split: EvaluationSplit | str,
    origin_declaration: str,
    producer_name: str,
    model_id: str | None = None,
    model_revision: str | None = None,
    seed: int | None = None,
    configuration: Mapping[str, Any] | None = None,
    snapshot_id: str | None = None,
    snapshot_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a version 1 or snapshot-bound version 2 bundle payload.

    Dataset identity is taken from a validated manifest. Unknown model IDs,
    revisions, and seeds stay ``None``; the origin declaration is required and
    is never guessed from the records.
    """
    if not isinstance(manifest, DatasetManifest):
        raise VerificationAdapterError("manifest must be a validated DatasetManifest.")
    try:
        selected_split = split if isinstance(split, EvaluationSplit) else EvaluationSplit(split)
    except (TypeError, ValueError) as exc:
        raise VerificationAdapterError("split must be a declared EvaluationSplit value.") from exc
    if not isinstance(origin_declaration, str) or origin_declaration not in {
        "synthetic_test",
        "benchmark_candidate",
    }:
        raise VerificationAdapterError(
            "origin_declaration must be explicitly 'synthetic_test' or 'benchmark_candidate'."
        )
    producer_name = _required_identifier(producer_name, "producer_name")
    if model_id is not None:
        model_id = _required_identifier(model_id, "model_id")
    if model_revision is not None:
        model_revision = _required_identifier(model_revision, "model_revision")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise VerificationAdapterError("seed must be an integer or None.")
    if (snapshot_id is None) != (snapshot_manifest_sha256 is None):
        raise VerificationAdapterError(
            "snapshot_id and snapshot_manifest_sha256 must be supplied together."
        )
    if snapshot_id is not None:
        if not isinstance(snapshot_id, str) or not re.fullmatch(
            r"sha256-[a-f0-9]{64}", snapshot_id
        ):
            raise VerificationAdapterError("snapshot_id must be a lowercase SHA-256 snapshot ID.")
        if not isinstance(snapshot_manifest_sha256, str) or not re.fullmatch(
            r"[a-f0-9]{64}", snapshot_manifest_sha256
        ):
            raise VerificationAdapterError(
                "snapshot_manifest_sha256 must be 64 lowercase hexadecimal characters."
            )
    if configuration is None:
        producer_configuration: dict[str, Any] = {}
    elif isinstance(configuration, Mapping):
        producer_configuration = dict(configuration)
    else:
        raise VerificationAdapterError("configuration must be a mapping or None.")
    reserved_key = "verification_result_adapter"
    if reserved_key in producer_configuration:
        raise VerificationAdapterError(
            f"configuration reserves the key {reserved_key!r} for adapter provenance."
        )

    records: list[AdaptedVerification] = list(predictions)
    if any(not isinstance(item, AdaptedVerification) for item in records):
        raise VerificationAdapterError("predictions must contain AdaptedVerification records.")
    example_ids = [item.record.example_id for item in records]
    if len(example_ids) != len(set(example_ids)):
        raise VerificationAdapterError("predictions contains duplicate example IDs.")
    for item in records:
        if (
            item.record.retrieved_evidence_ids
            and item.subclaim_attribution_status
            == "unavailable_no_evaluation_subclaim_id_mapping"
        ):
            raise VerificationAdapterError(
                f"Prediction {item.record.example_id!r} has retrieved evidence but no explicit "
                "evaluation subclaim ID mapping. The version 1 bundle cannot mark attribution "
                "unavailable separately from an empty prediction list."
            )
    producer_configuration[reserved_key] = {
        "adapter_version": 1,
        "application_verdicts": {
            item.record.example_id: item.application_verdict for item in records
        },
        "subclaim_attribution_status": {
            item.record.example_id: item.subclaim_attribution_status for item in records
        },
    }
    format_version = (
        SNAPSHOT_BOUND_PREDICTION_FORMAT_VERSION
        if snapshot_id is not None
        else PREDICTION_FORMAT_VERSION
    )
    payload = {
        "format_version": format_version,
        "dataset": {
            "dataset_id": manifest.dataset_id,
            "version": manifest.version,
            "family": manifest.family.value,
            "split": selected_split.value,
        },
        "origin_declaration": origin_declaration,
        "producer": {
            "name": producer_name,
            "model_id": model_id,
            "model_revision": model_revision,
            "seed": seed,
            "configuration": producer_configuration,
        },
        "predictions": [
            {
                "example_id": item.record.example_id,
                "verdict": item.record.verdict.value,
                "retrieved_evidence_ids": list(item.record.retrieved_evidence_ids),
                "gold_pair_nli_predictions": [
                    {"evidence_id": nli.evidence_id, "label": nli.label.value if nli.label else None}
                    for nli in item.record.gold_pair_nli_predictions
                ],
                "retrieved_nli_predictions": [
                    {"evidence_id": nli.evidence_id, "label": nli.label.value if nli.label else None}
                    for nli in item.record.retrieved_nli_predictions
                ],
                "subclaim_attributions": [
                    {"subclaim_id": subclaim_id, "evidence_id": evidence_id}
                    for subclaim_id, evidence_id in item.record.subclaim_attributions
                ],
            }
            for item in records
        ],
    }
    if snapshot_id is not None:
        payload["prediction_schema_version"] = PREDICTION_SCHEMA_VERSION
        payload["snapshot"] = {
            "snapshot_id": snapshot_id,
            "manifest_sha256": snapshot_manifest_sha256,
        }
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise VerificationAdapterError(
            f"prediction bundle metadata must be finite JSON-compatible values: {exc}"
        ) from exc
    return payload
