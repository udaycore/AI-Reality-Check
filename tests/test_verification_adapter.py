"""Synthetic unit and end-to-end tests for verification-result adaptation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.predictions import NliPrediction, load_prediction_bundle
from evaluation.testing import run_synthetic_evaluation_for_tests
from evaluation.schema import DatasetFamily, DatasetManifest, EvaluationSplit
from evaluation.verification_adapter import (
    AdaptedVerification,
    VerificationAdapterError,
    adapt_verification_result,
    create_prediction_bundle_payload,
)
from src.data_loader import Evidence
from src.evidence_retrieval import EvidenceHit
from src.nli_classifier import NLIResult
from src.verdict_engine import (
    ClassifiedEvidence,
    Verdict,
    VerificationResult,
)
from src.verification_engine import ClaimVerificationEngine


def _classified(
    evidence_id: str = "evidence-1",
    *,
    label: str = "entailment",
    subclaim: str = "Synthetic claim.",
) -> ClassifiedEvidence:
    evidence = Evidence(
        evidence_id,
        "Synthetic passage used only in an integration fixture.",
        "Synthetic fixture source",
        "https://example.org/synthetic-source",
    )
    probabilities = {
        "entailment": (0.9, 0.05, 0.05),
        "contradiction": (0.05, 0.9, 0.05),
        "neutral": (0.05, 0.05, 0.9),
    }[label]
    return ClassifiedEvidence(
        EvidenceHit(evidence, 0.9), NLIResult(label, *probabilities), subclaim
    )


def _result(verdict: Verdict, evidence=()) -> VerificationResult:
    return VerificationResult(
        "Synthetic claim.", verdict, tuple(evidence), "Synthetic test explanation."
    )


@pytest.mark.parametrize(
    ("application_verdict", "evaluation_verdict"),
    [
        (Verdict.SUPPORTED, "Supported"),
        (Verdict.CONTRADICTED, "Refuted"),
        (Verdict.INSUFFICIENT, "Not Enough Evidence"),
    ],
)
def test_explicit_verdict_mapping_preserves_original_and_evidence(
    application_verdict, evaluation_verdict
) -> None:
    if application_verdict == Verdict.INSUFFICIENT:
        evidence = ()
    elif application_verdict == Verdict.CONTRADICTED:
        evidence = (_classified(label="contradiction"),)
    else:
        evidence = (_classified(),)
    adapted = adapt_verification_result(
        _result(application_verdict, evidence), example_id="synthetic-example"
    )

    assert adapted.application_verdict == application_verdict.value
    assert adapted.record.example_id == "synthetic-example"
    assert adapted.record.verdict.value == evaluation_verdict
    assert adapted.record.retrieved_evidence_ids == tuple(
        item.hit.evidence.evidence_id for item in evidence
    )
    assert adapted.record.gold_pair_nli_predictions == ()
    assert adapted.record.retrieved_nli_predictions == tuple(
        NliPrediction(item.hit.evidence.evidence_id, item.classification.label)
        for item in evidence
    )


def test_unsupported_verdict_fails_and_retains_source_verdict() -> None:
    invalid = VerificationResult(
        "Synthetic claim.", "Ambiguous mixed evidence", (), "Synthetic fixture."
    )

    with pytest.raises(VerificationAdapterError, match="Unsupported or ambiguous") as caught:
        adapt_verification_result(invalid, example_id="synthetic-example")

    assert caught.value.application_verdict == "Ambiguous mixed evidence"


@pytest.mark.parametrize("example_id", [None, "", " \t "])
def test_missing_example_id_is_rejected(example_id) -> None:
    with pytest.raises(VerificationAdapterError, match="example_id") as caught:
        adapt_verification_result(_result(Verdict.INSUFFICIENT), example_id=example_id)
    assert caught.value.application_verdict == Verdict.INSUFFICIENT.value


def test_directional_verdict_without_retrieved_evidence_is_rejected() -> None:
    with pytest.raises(VerificationAdapterError, match="requires retrieved evidence"):
        adapt_verification_result(_result(Verdict.SUPPORTED), example_id="example-1")


def test_directional_verdict_inconsistent_with_classified_evidence_is_rejected() -> None:
    with pytest.raises(VerificationAdapterError, match="inconsistent") as caught:
        adapt_verification_result(
            _result(Verdict.SUPPORTED, (_classified(label="neutral"),)),
            example_id="example-1",
        )
    assert caught.value.application_verdict == Verdict.SUPPORTED.value


def test_uncertain_raw_directional_nli_output_is_exported_as_neutral() -> None:
    classified = _classified(label="entailment")
    object.__setattr__(classified.classification, "certainty_passed", False)
    adapted = adapt_verification_result(
        _result(Verdict.INSUFFICIENT, (classified,)), example_id="example-1"
    )

    assert adapted.record.verdict.value == "Not Enough Evidence"
    assert adapted.record.retrieved_nli_predictions[0].label.value == "neutral"


def test_mixed_evidence_is_not_mapped_to_conflicting_evidence() -> None:
    adapted = adapt_verification_result(
        _result(
            Verdict.INSUFFICIENT,
            (_classified("entailing", label="entailment"),
             _classified("contradicting", label="contradiction")),
        ),
        example_id="example-1",
    )

    assert adapted.record.verdict.value == "Not Enough Evidence"
    assert adapted.record.verdict.value != "Conflicting Evidence"


@pytest.mark.parametrize("evidence_id", [None, "", "  "])
def test_missing_evidence_id_is_rejected(evidence_id) -> None:
    classified = _classified()
    object.__setattr__(classified.hit.evidence, "evidence_id", evidence_id)
    with pytest.raises(VerificationAdapterError, match="evidence_id") as caught:
        adapt_verification_result(
            _result(Verdict.SUPPORTED, (classified,)), example_id="example-1"
        )
    assert caught.value.application_verdict == Verdict.SUPPORTED.value


def test_duplicate_evidence_ids_are_rejected_instead_of_silently_deduplicated() -> None:
    with pytest.raises(VerificationAdapterError, match="Duplicate retrieved evidence ID"):
        adapt_verification_result(
            _result(Verdict.SUPPORTED, (_classified(), _classified())),
            example_id="example-1",
        )


def test_unsupported_nli_label_is_rejected() -> None:
    classified = _classified()
    object.__setattr__(classified.classification, "label", "unknown")
    with pytest.raises(VerificationAdapterError, match="unsupported NLI prediction"):
        adapt_verification_result(
            _result(Verdict.SUPPORTED, (classified,)), example_id="example-1"
        )


def test_attribution_requires_explicit_evaluation_ids_and_preserves_them() -> None:
    classified = _classified(subclaim="Synthetic subclaim.")
    result = _result(Verdict.SUPPORTED, (classified,))

    unavailable = adapt_verification_result(result, example_id="example-1")
    mapped = adapt_verification_result(
        result,
        example_id="example-1",
        subclaim_ids_by_text={"Synthetic subclaim.": "gold-subclaim-1"},
    )

    assert unavailable.record.subclaim_attributions == ()
    assert unavailable.subclaim_attribution_status.startswith("unavailable_")
    assert mapped.record.subclaim_attributions == (("gold-subclaim-1", "evidence-1"),)
    assert mapped.subclaim_attribution_status.startswith("mapped_")


def test_bundle_creation_does_not_score_missing_subclaim_mapping_as_empty_prediction() -> None:
    adapted = adapt_verification_result(
        _result(Verdict.SUPPORTED, (_classified(),)), example_id="example-1"
    )
    with pytest.raises(VerificationAdapterError, match="cannot mark attribution unavailable"):
        create_prediction_bundle_payload(
            [adapted],
            manifest=_manifest(),
            split="test",
            origin_declaration="synthetic_test",
            producer_name="synthetic test producer",
        )


def test_incomplete_explicit_attribution_mapping_is_rejected() -> None:
    with pytest.raises(VerificationAdapterError, match="No evaluation subclaim ID"):
        adapt_verification_result(
            _result(Verdict.SUPPORTED, (_classified(subclaim="Unmapped claim."),)),
            example_id="example-1",
            subclaim_ids_by_text={},
        )


def _manifest() -> DatasetManifest:
    return DatasetManifest(
        dataset_id="synthetic-ai-fixture",
        family=DatasetFamily.AI_SPECIFIC,
        version="synthetic-v1",
        license="Synthetic test fixture only",
        citation="No external dataset; synthetic fixture.",
        source_url="https://example.org/synthetic-dataset",
    )


def test_bundle_payload_preserves_only_explicit_provenance_and_loads(tmp_path) -> None:
    adapted = adapt_verification_result(
        _result(Verdict.SUPPORTED, (_classified(),)),
        example_id="example-1",
        subclaim_ids_by_text={"Synthetic claim.": "subclaim-1"},
    )
    payload = create_prediction_bundle_payload(
        [adapted],
        manifest=_manifest(),
        split=EvaluationSplit.TEST,
        origin_declaration="synthetic_test",
        producer_name="synthetic pipeline test",
        configuration={"thresholds": {"test_fixture": True}},
    )
    bundle_path = tmp_path / "predictions.json"
    bundle_path.write_text(json.dumps(payload), encoding="utf-8")

    bundle = load_prediction_bundle(bundle_path)

    assert bundle.dataset_id == "synthetic-ai-fixture"
    assert bundle.dataset_version == "synthetic-v1"
    assert bundle.family == DatasetFamily.AI_SPECIFIC
    assert bundle.split == EvaluationSplit.TEST
    assert bundle.origin_declaration == "synthetic_test"
    assert bundle.format_version == 1
    assert bundle.model_id is None
    assert bundle.model_revision is None
    assert bundle.seed is None
    assert bundle.predictions[0].retrieved_evidence_ids == ("evidence-1",)
    assert bundle.configuration["verification_result_adapter"]["application_verdicts"] == {
        "example-1": Verdict.SUPPORTED.value
    }


def test_adapter_can_emit_snapshot_bound_v2_without_changing_default_v1(tmp_path) -> None:
    adapted = adapt_verification_result(
        _result(Verdict.SUPPORTED, (_classified(),)),
        example_id="example-1",
        subclaim_ids_by_text={"Synthetic claim.": "subclaim-1"},
    )
    payload = create_prediction_bundle_payload(
        [adapted],
        manifest=_manifest(),
        split=EvaluationSplit.TEST,
        origin_declaration="synthetic_test",
        producer_name="synthetic pipeline test",
        snapshot_id="sha256-" + "a" * 64,
        snapshot_manifest_sha256="b" * 64,
    )
    path = tmp_path / "snapshot-predictions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    bundle = load_prediction_bundle(path)

    assert payload["format_version"] == 2
    assert bundle.format_version == 2
    assert bundle.prediction_schema_version == 1
    assert bundle.snapshot_id == "sha256-" + "a" * 64
    assert bundle.snapshot_manifest_sha256 == "b" * 64


def test_adapter_requires_snapshot_binding_fields_together() -> None:
    adapted = adapt_verification_result(
        _result(Verdict.SUPPORTED, (_classified(),)),
        example_id="example-1",
        subclaim_ids_by_text={"Synthetic claim.": "subclaim-1"},
    )
    with pytest.raises(VerificationAdapterError, match="supplied together"):
        create_prediction_bundle_payload(
            [adapted],
            manifest=_manifest(),
            split=EvaluationSplit.TEST,
            origin_declaration="synthetic_test",
            producer_name="synthetic pipeline test",
            snapshot_id="sha256-" + "a" * 64,
        )


def test_bundle_builder_rejects_duplicate_example_ids() -> None:
    adapted = adapt_verification_result(
        _result(Verdict.SUPPORTED, (_classified(),)),
        example_id="example-1",
        subclaim_ids_by_text={"Synthetic claim.": "subclaim-1"},
    )
    with pytest.raises(VerificationAdapterError, match="duplicate example IDs"):
        create_prediction_bundle_payload(
            [adapted, adapted],
            manifest=_manifest(),
            split=EvaluationSplit.TEST,
            origin_declaration="synthetic_test",
            producer_name="synthetic test producer",
        )


class _FixtureEncoder:
    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class _FixtureClassifier:
    def classify(self, claim, evidence):
        return NLIResult("entailment", 0.9, 0.05, 0.05)


def test_end_to_end_synthetic_verification_adapter_and_evaluation_runner(tmp_path) -> None:
    claim = "Synthetic claim for an integration test."
    evidence_text = "Synthetic evidence passage for an integration test."
    evidence_id = "synthetic-evidence-1"
    source_id = "synthetic-source-1"
    subclaim_id = "synthetic-subclaim-1"

    engine = ClaimVerificationEngine(
        [Evidence(evidence_id, evidence_text, "Synthetic source", "https://example.org/source")],
        encoder=_FixtureEncoder(),
        classifier=_FixtureClassifier(),
    )
    verification = engine.verify(claim)
    adapted = adapt_verification_result(
        verification,
        example_id="synthetic-example-1",
        subclaim_ids_by_text={claim: subclaim_id},
    )
    manifest = _manifest()
    bundle = create_prediction_bundle_payload(
        [adapted],
        manifest=manifest,
        split=EvaluationSplit.TEST,
        origin_declaration="synthetic_test",
        producer_name="mocked deterministic integration fixture",
        configuration={"test_only": True},
    )

    dataset_record = {
        "example_id": "synthetic-example-1",
        "family": "ai_specific",
        "split": "test",
        "claim": claim,
        "domain": "generative_ai",
        "verdict": "Supported",
        "sources": [
            {
                "source_id": source_id,
                "source_name": "Synthetic fixture source",
                "url": "https://example.org/source",
                "license": "synthetic test fixture only",
                "document_id": "synthetic-document-1",
                "metadata": {"fixture_origin": "synthetic_test"},
            }
        ],
        "evidence": [
            {
                "evidence_id": evidence_id,
                "text": evidence_text,
                "source_id": source_id,
                "relevant_to_claim": True,
                "nli_label": "entailment",
            }
        ],
        "subclaims": [
            {
                "subclaim_id": subclaim_id,
                "text": claim,
                "verdict": "Supported",
                "evidence_ids": [evidence_id],
            }
        ],
        "annotations": [
            {
                "annotator_id": "synthetic-annotator-1",
                "verdict": "Supported",
                "justification": "Synthetic test annotation; no factual assertion.",
                "evidence_ids": [evidence_id],
                "subclaim_evidence": [[subclaim_id, evidence_id]],
            },
            {
                "annotator_id": "synthetic-annotator-2",
                "verdict": "Supported",
                "justification": "Synthetic test annotation; no factual assertion.",
                "evidence_ids": [evidence_id],
                "subclaim_evidence": [[subclaim_id, evidence_id]],
            },
        ],
    }
    dataset_path = tmp_path / "synthetic-evaluation.jsonl"
    dataset_path.write_text(json.dumps(dataset_record) + "\n", encoding="utf-8")
    prediction_path = tmp_path / "synthetic-predictions.json"
    prediction_path.write_text(json.dumps(bundle), encoding="utf-8")

    loaded_bundle = load_prediction_bundle(prediction_path)
    assert loaded_bundle.predictions[0].example_id == "synthetic-example-1"
    assert loaded_bundle.predictions[0].retrieved_evidence_ids == (evidence_id,)
    assert loaded_bundle.predictions[0].subclaim_attributions == ((subclaim_id, evidence_id),)

    evaluation_result = run_synthetic_evaluation_for_tests(
        dataset_path, manifest, prediction_path, split=EvaluationSplit.TEST
    )

    assert evaluation_result.run["evaluation_origin_declaration"] == "synthetic_test"
    assert evaluation_result.counts["selected_split_examples"] == 1
    assert evaluation_result.final_verdict.accuracy.value == 1.0
    assert evaluation_result.retrieval.recall_at_k.value == 1.0
    assert evaluation_result.retrieved_nli.scored_pair_count == 1
    assert evaluation_result.evidence_attribution.exact_assignment_accuracy.value == 1.0
