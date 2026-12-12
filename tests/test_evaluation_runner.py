"""Synthetic-only integration tests for the local evaluation runner."""

from __future__ import annotations

import hashlib
import json

import pytest

from evaluation.data_loader import load_evaluation_dataset
from evaluation.predictions import PredictionBundleError
from evaluation.testing import (
    run_synthetic_evaluation_for_tests,
    run_synthetic_snapshot_evaluation_for_tests,
)
import evaluation.runner as evaluation_runner
from evaluation.runner import (
    EvaluationRunError,
    MetricConfig,
    _validate_ai_specific_scoring_readiness,
    run_evaluation,
    run_snapshot_evaluation,
    write_evaluation_result,
)
from evaluation.schema import DatasetFamily, DatasetManifest
from evaluation.splits import SplitConfiguration, assign_reproducible_splits
from evaluation.snapshots import create_snapshot


def _source(source_id: str) -> dict:
    return {
        "source_id": source_id,
        "source_name": "Synthetic test fixture source",
        "url": "https://example.org/synthetic-source",
        "license": "test fixture only",
        "document_id": f"doc-{source_id}",
        "publication_date": "2025-01-01",
        "metadata": {"fixture": "synthetic", "fixture_origin": "synthetic_test"},
    }


def _example(example_id: str, verdict: str, evidence_id: str, label: str) -> dict:
    return {
        "example_id": example_id,
        "family": "averitec",
        "split": "test",
        "claim": f"Synthetic claim {example_id}.",
        "domain": None,
        "verdict": verdict,
        "original_label": verdict,
        "sources": [_source(f"source-{example_id}")],
        "evidence": [
            {
                "evidence_id": evidence_id,
                "text": f"Synthetic gold evidence for {example_id}.",
                "source_id": f"source-{example_id}",
                "relevant_to_claim": True,
                "nli_label": label,
            }
        ],
        "subclaims": [],
        "annotations": [],
    }


def _dataset_payload() -> list[dict]:
    return [
        _example("claim-supported", "Supported", "gold-supported", "entailment"),
        _example(
            "claim-insufficient",
            "Not Enough Evidence",
            "gold-insufficient",
            "contradiction",
        ),
    ]


def _prediction(example_id: str, verdict: str, retrieved: list[str], *, nli=(), gold_nli=()) -> dict:
    return {
        "example_id": example_id,
        "verdict": verdict,
        "retrieved_evidence_ids": retrieved,
        "gold_pair_nli_predictions": list(gold_nli),
        "retrieved_nli_predictions": list(nli),
        "subclaim_attributions": [],
    }


def _bundle_payload(*, split="test", predictions=None, family="averitec", version="pilot-1") -> dict:
    return {
        "format_version": 1,
        "dataset": {
            "dataset_id": "synthetic-av-test",
            "version": version,
            "family": family,
            "split": split,
        },
        "origin_declaration": "synthetic_test",
        "producer": {
            "name": "synthetic test producer",
            "model_id": None,
            "model_revision": None,
            "seed": 17,
            "configuration": {"fixture": True},
        },
        "predictions": predictions
        if predictions is not None
        else [
            _prediction(
                "claim-supported",
                "Supported",
                ["gold-supported", "retrieved-unannotated"],
                nli=[
                    {"evidence_id": "gold-supported", "label": "entailment"},
                    {"evidence_id": "retrieved-unannotated", "label": "neutral"},
                ],
                gold_nli=[{"evidence_id": "gold-supported", "label": "entailment"}],
            ),
            _prediction(
                "claim-insufficient",
                "Not Enough Evidence",
                ["gold-insufficient"],
                nli=[],
                gold_nli=[],
            ),
        ],
    }


def _write_inputs(tmp_path, *, examples=None, bundle=None, manifest_hash=None):
    dataset_path = tmp_path / "fixture.jsonl"
    records = _dataset_payload() if examples is None else examples
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    prediction_path = tmp_path / "fixture-predictions.json"
    prediction_path.write_text(
        json.dumps(_bundle_payload() if bundle is None else bundle), encoding="utf-8"
    )
    manifest = DatasetManifest(
        dataset_id="synthetic-av-test",
        family=DatasetFamily.AVERITEC,
        version="pilot-1",
        license="CC BY-NC 4.0",
        citation="Synthetic fixture; not a benchmark citation.",
        source_url="https://example.org/synthetic-dataset",
        sha256=manifest_hash,
    )
    return dataset_path, prediction_path, manifest, digest


def _run(tmp_path, **kwargs):
    dataset_path, prediction_path, manifest, digest = _write_inputs(tmp_path, **kwargs)
    result = run_synthetic_evaluation_for_tests(
        dataset_path,
        manifest,
        prediction_path,
        split="test",
        metric_config=MetricConfig(precision_k=2, recall_k=2, mrr_k=2),
    )
    return result, dataset_path, prediction_path, digest


def _snapshot_records(
    *, synthetic: bool = True, source_eligibility: str | None = None
) -> list[dict]:
    records = []
    for index, token in enumerate(("amber", "birch", "cobalt"), start=1):
        record = {
            "example_id": f"snapshot-fixture-{index}",
            "family": "ai_specific",
            "split": "train",
            "claim": f"Synthetic fixture claim {token} has a distinct topic and wording.",
            "domain": "generative_ai",
            "verdict": "Supported",
            "sources": [{
                "source_id": f"snapshot-source-{token}",
                "source_name": "Fixture-only source",
                "url": f"https://example.org/snapshot-{token}",
                "license": "synthetic fixture only",
                "document_id": f"snapshot-document-{token}",
                "eligibility_status": source_eligibility or ("approved" if not synthetic else "pending"),
                "metadata": {"fixture_origin": "synthetic_test"} if synthetic else {},
            }],
            "evidence": [{
                "evidence_id": f"snapshot-evidence-{token}",
                "text": f"Synthetic fixture passage for {token}, not a real source.",
                "source_id": f"snapshot-source-{token}",
                "relevant_to_claim": True,
                "nli_label": "entailment",
            }],
            "subclaims": [],
            "annotations": [],
        }
        records.append(record)
    return records


def _create_snapshot_prediction_inputs(
    tmp_path,
    *,
    synthetic: bool = True,
    dataset_eligibility: str = "pending",
    source_eligibility: str | None = None,
):
    manifest = DatasetManifest(
        dataset_id="snapshot-fixture-only",
        family=DatasetFamily.AI_SPECIFIC,
        version="fixture-v1",
        license="Synthetic test fixture only",
        citation="Synthetic fixture, not benchmark data",
        source_url="https://example.org/synthetic-fixture",
        eligibility_status=dataset_eligibility,
    )
    source = tmp_path / "snapshot-input.jsonl"
    records = _snapshot_records(
        synthetic=synthetic, source_eligibility=source_eligibility
    )
    source.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in records), encoding="utf-8")
    loaded = load_evaluation_dataset(source, manifest)
    config = SplitConfiguration(
        seed=23,
        train_fraction=1 / 3,
        validation_fraction=1 / 3,
        test_fraction=1 / 3,
    )
    assignments = {
        item.example_id: item.split.value
        for item in assign_reproducible_splits(
            loaded.examples,
            seed=config.seed,
            train_fraction=config.train_fraction,
            validation_fraction=config.validation_fraction,
            test_fraction=config.test_fraction,
            similarity_threshold=config.near_duplicate_threshold,
        )
    }
    for item in records:
        item["split"] = assignments[item["example_id"]]
    source.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in records), encoding="utf-8")
    snapshot_dir = tmp_path / "frozen-snapshot"
    snapshot = create_snapshot(
        snapshot_dir,
        {"records.jsonl": source},
        manifest,
        split_configuration=config,
    )
    selected_split = records[0]["split"]
    selected_records = [item for item in records if item["split"] == selected_split]
    payload = {
        "format_version": 2,
        "prediction_schema_version": 1,
        "snapshot": {
            "snapshot_id": snapshot["snapshot_id"],
            "manifest_sha256": snapshot["manifest_sha256"],
        },
        "dataset": {
            "dataset_id": manifest.dataset_id,
            "version": manifest.version,
            "family": manifest.family.value,
            "split": selected_split,
        },
        "origin_declaration": "synthetic_test" if synthetic else "benchmark_candidate",
        "producer": {"name": "synthetic fixture producer", "configuration": {"fixture": True}},
        "predictions": [
            {
                "example_id": item["example_id"],
                "verdict": "Supported",
                "retrieved_evidence_ids": [item["evidence"][0]["evidence_id"]],
                "gold_pair_nli_predictions": [],
                "retrieved_nli_predictions": [],
                "subclaim_attributions": [],
            }
            for item in selected_records
        ],
    }
    prediction_path = tmp_path / "snapshot-predictions.json"
    prediction_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return snapshot_dir, prediction_path, snapshot, manifest, payload, selected_split


def test_scores_existing_metrics_and_counts_unannotated_retrieval_separately(tmp_path) -> None:
    result, _, _, _ = _run(tmp_path)
    assert result.run["evaluation_origin_declaration"] == "synthetic_test"
    assert result.dataset["family"] == "averitec"
    assert result.dataset["split_validation"] == "official_splits_preserved_no_ai_specific_regrouping"
    assert result.retrieval.precision_at_k.value == pytest.approx(0.5)
    assert result.retrieval.recall_at_k.value == pytest.approx(1.0)
    assert result.retrieval.mean_reciprocal_rank_at_k.value == pytest.approx(1.0)
    assert result.gold_pair_nli.classification.accuracy.value == pytest.approx(1.0)
    assert result.counts["retrieved_evidence_without_gold_annotation"] == 1
    assert result.retrieved_nli.unannotated_retrieved_evidence_count == 1
    assert result.counts["retrieved_nli_unscored_no_gold_annotation"] == 1
    assert result.counts["retrieved_nli_predictions_unscored_without_gold"] == 1
    assert result.retrieved_nli.scored_pair_count == 1
    assert result.retrieved_nli.gold_pair_count == 2
    assert result.retrieved_nli.missing_prediction_count == 1


def test_missing_retrieved_nli_label_is_unavailable_in_insufficient_stratum(tmp_path) -> None:
    bundle = _bundle_payload()
    bundle["predictions"][1]["retrieved_nli_predictions"] = [
        {"evidence_id": "gold-insufficient", "label": None}
    ]
    result, *_ = _run(tmp_path, bundle=bundle)
    strata = {item.stratum: item for item in result.insufficient_evidence.evidence_strata}
    assert strata["nli_label_unavailable"].count == 1
    assert strata["relevant_conflicting_nli"].count == 0


def test_gold_pair_and_retrieved_nli_are_scored_as_distinct_populations(tmp_path) -> None:
    bundle = _bundle_payload()
    bundle["predictions"][0]["gold_pair_nli_predictions"] = []
    result, *_ = _run(tmp_path, bundle=bundle)
    assert result.gold_pair_nli.gold_pair_count == 2
    assert result.gold_pair_nli.scored_pair_count == 0
    assert result.gold_pair_nli.missing_prediction_count == 2
    assert result.retrieved_nli.scored_pair_count == 1


@pytest.mark.parametrize(
    ("bundle_mutation", "message"),
    [
        (lambda b: b["predictions"].pop(), "missing=.*claim-insufficient"),
        (
            lambda b: b["predictions"].append(
                _prediction("unexpected", "Not Enough Evidence", [])
            ),
            "unexpected=.*unexpected",
        ),
        (lambda b: b["dataset"].update(version="other"), "dataset version"),
        (lambda b: b["dataset"].update(family="ai_specific"), "family"),
        (lambda b: b["dataset"].update(split="train"), "prediction split"),
    ],
)
def test_rejects_bundle_mismatch_and_prediction_id_errors(tmp_path, bundle_mutation, message) -> None:
    bundle = _bundle_payload()
    bundle_mutation(bundle)
    dataset, predictions, manifest, _ = _write_inputs(tmp_path, bundle=bundle)
    with pytest.raises((EvaluationRunError, PredictionBundleError), match=message):
        run_synthetic_evaluation_for_tests(dataset, manifest, predictions, split="test")


def test_rejects_dataset_hash_mismatch(tmp_path) -> None:
    dataset_path, prediction_path, manifest, _ = _write_inputs(
        tmp_path, manifest_hash="0" * 64
    )
    with pytest.raises(EvaluationRunError, match="does not match"):
        run_synthetic_evaluation_for_tests(dataset_path, manifest, prediction_path, split="test")


def test_selected_split_is_explicit_and_empty_selection_fails(tmp_path) -> None:
    examples = _dataset_payload()
    examples[0]["split"] = "train"
    examples[1]["split"] = "train"
    bundle = _bundle_payload(split="test", predictions=[])
    dataset, predictions, manifest, _ = _write_inputs(
        tmp_path, examples=examples, bundle=bundle
    )
    with pytest.raises(EvaluationRunError, match="no examples for requested split"):
        run_synthetic_evaluation_for_tests(dataset, manifest, predictions, split="test")


def test_averitec_official_split_assignments_are_used_as_supplied(tmp_path) -> None:
    examples = _dataset_payload()
    train_record = _example("official-train", "Not Enough Evidence", "train-gold", "neutral")
    train_record["split"] = "train"
    examples.append(train_record)
    result, *_ = _run(tmp_path, examples=examples)
    assert result.counts["dataset_examples_total"] == 3
    assert result.counts["selected_split_examples"] == 2
    assert result.dataset["split_validation"] == "official_splits_preserved_no_ai_specific_regrouping"


def test_ai_specific_leakage_is_checked_before_requested_split_filtering(tmp_path) -> None:
    duplicated_claim = "Synthetic duplicated AI claim used only for a leakage test."

    def ai_example(example_id: str, split: str) -> dict:
        return {
            "example_id": example_id,
            "fixture_origin": "synthetic_test",
            "family": "ai_specific",
            "split": split,
            "claim": duplicated_claim,
            "domain": "generative_ai",
            "verdict": "Not Enough Evidence",
            "sources": [],
            "evidence": [],
            "subclaims": [],
            "annotations": [
                {
                    "annotator_id": annotator_id,
                    "verdict": "Not Enough Evidence",
                    "justification": "Synthetic test annotation; no factual label asserted.",
                    "evidence_ids": [],
                    "subclaim_evidence": [],
                }
                for annotator_id in ("synthetic-annotator-1", "synthetic-annotator-2")
            ],
        }

    dataset_path = tmp_path / "ai-leakage.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in (
                ai_example("train-claim", "train"),
                ai_example("test-claim", "test"),
            )
        ),
        encoding="utf-8",
    )
    manifest = DatasetManifest(
        dataset_id="synthetic-ai-leakage-fixture",
        family=DatasetFamily.AI_SPECIFIC,
        version="synthetic-1",
        license="Synthetic fixture only",
        citation="No external dataset; synthetic test fixture.",
        source_url="https://example.org/synthetic-ai-fixture",
    )
    bundle = _bundle_payload(
        family="ai_specific",
        version="synthetic-1",
        predictions=[_prediction("test-claim", "Not Enough Evidence", [])],
    )
    bundle["dataset"]["dataset_id"] = manifest.dataset_id
    bundle_path = tmp_path / "ai-predictions.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="AI-specific dataset leakage validation failed"):
        run_synthetic_evaluation_for_tests(dataset_path, manifest, bundle_path, split="test")


def _approved_ai_record(*, source_status="approved", source_metadata=None) -> dict:
    source = _source("source-ai-1")
    if source_status is not None:
        source["eligibility_status"] = source_status
    if source_metadata:
        source["metadata"].update(source_metadata)
    return {
        "example_id": "synthetic-ai-scoring-record",
        "family": "ai_specific",
        "split": "test",
        "claim": "Synthetic AI claim for eligibility gate tests only.",
        "domain": "generative_ai",
        "verdict": "Supported",
        "sources": [source],
        "evidence": [{
            "evidence_id": "evidence-ai-1",
            "text": "Synthetic evidence passage for eligibility gate tests only.",
            "source_id": "source-ai-1",
            "relevant_to_claim": True,
            "nli_label": "entailment",
        }],
        "subclaims": [],
        "annotations": [
            {
                "annotator_id": annotator,
                "verdict": "Supported",
                "justification": "Synthetic test judgment only.",
                "evidence_ids": ["evidence-ai-1"],
                "subclaim_evidence": [],
                "evidence_judgments": [{
                    "evidence_id": "evidence-ai-1",
                    "subclaim_id": None,
                    "relevant_to_claim": True,
                    "nli_label": "entailment",
                }],
            }
            for annotator in ("synthetic-annotator-a", "synthetic-annotator-b")
        ],
    }


def _write_ai_candidate_inputs(
    tmp_path, *, dataset_status="approved", source_status="approved", extra=None,
    source_metadata=None,
):
    record = _approved_ai_record(source_status=source_status, source_metadata=source_metadata)
    if extra:
        record.update(extra)
    dataset_path = tmp_path / "synthetic-ai-dataset.jsonl"
    dataset_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    bundle = _bundle_payload(
        family="ai_specific",
        version="synthetic-1",
        predictions=[_prediction(
            "synthetic-ai-scoring-record",
            "Supported",
            ["evidence-ai-1"],
            nli=[{"evidence_id": "evidence-ai-1", "label": "entailment"}],
            gold_nli=[{"evidence_id": "evidence-ai-1", "label": "entailment"}],
        )],
    )
    bundle["dataset"]["dataset_id"] = "synthetic-ai-governance-fixture"
    bundle["origin_declaration"] = "synthetic_test"
    prediction_path = tmp_path / "synthetic-ai-predictions.json"
    prediction_path.write_text(json.dumps(bundle), encoding="utf-8")
    manifest = DatasetManifest(
        dataset_id="synthetic-ai-governance-fixture",
        family=DatasetFamily.AI_SPECIFIC,
        version="synthetic-1",
        license="Synthetic fixture only",
        citation="Synthetic tests; no external source.",
        source_url="https://example.org/synthetic-ai-governance",
        eligibility_status=dataset_status,
    )
    return dataset_path, prediction_path, manifest


@pytest.mark.parametrize("status", ["pending", "rejected"])
def test_ai_specific_pending_or_rejected_dataset_cannot_be_scored(tmp_path, status) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(tmp_path, dataset_status=status)
    with pytest.raises(EvaluationRunError, match="dataset eligibility_status='approved'"):
        loaded = load_evaluation_dataset(dataset, manifest)
        _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


def test_unknown_record_metadata_cannot_bypass_pending_dataset_eligibility(tmp_path) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(
        tmp_path,
        dataset_status="pending",
        extra={"eligibility_status": "approved"},
    )
    with pytest.raises(EvaluationRunError, match="status is 'pending'"):
        loaded = load_evaluation_dataset(dataset, manifest)
        _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


@pytest.mark.parametrize("source_status", ["pending", "rejected"])
def test_pending_or_rejected_sources_cannot_be_scored(tmp_path, source_status) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(
        tmp_path, source_status=source_status
    )
    with pytest.raises(EvaluationRunError, match="pending or rejected source IDs: source-ai-1"):
        loaded = load_evaluation_dataset(dataset, manifest)
        _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


def test_unknown_source_metadata_cannot_override_missing_eligibility(tmp_path) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(
        tmp_path,
        source_status=None,
        source_metadata={"eligibility_status": "approved"},
    )
    with pytest.raises(EvaluationRunError, match="pending or rejected source IDs: source-ai-1"):
        loaded = load_evaluation_dataset(dataset, manifest)
        _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


def test_approved_ai_specific_records_pass_eligibility_gate(tmp_path) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(tmp_path)
    loaded = load_evaluation_dataset(dataset, manifest)
    _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


def test_synthetic_ai_fixture_stays_marked_and_is_not_an_eligibility_approval(tmp_path) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(
        tmp_path,
        dataset_status="pending",
        source_status="pending",
    )
    result = run_synthetic_evaluation_for_tests(dataset, manifest, predictions, split="test")

    assert result.run["evaluation_origin_declaration"] == "synthetic_test"
    assert result.dataset["eligibility_status"] == "pending"
    assert result.dataset["eligibility_status_is_user_attested"] is False


def test_test_only_path_requires_explicit_synthetic_dataset_marker(tmp_path) -> None:
    dataset, predictions, manifest, _ = _write_inputs(tmp_path)
    records = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    for record in records:
        for source in record["sources"]:
            source["metadata"].pop("fixture_origin", None)
    dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="requires every dataset record.*synthetic_test"):
        run_synthetic_evaluation_for_tests(
            dataset, manifest, predictions, split="test"
        )


@pytest.mark.parametrize(
    ("dataset_status", "source_status"),
    [("pending", "approved"), ("approved", "pending")],
)
def test_uploaded_synthetic_declaration_cannot_bypass_production_eligibility(
    tmp_path, dataset_status, source_status
) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(
        tmp_path, dataset_status=dataset_status, source_status=source_status
    )
    dataset_record = json.loads(dataset.read_text(encoding="utf-8"))
    dataset_record["sources"][0]["metadata"].pop("fixture_origin", None)
    dataset.write_text(json.dumps(dataset_record) + "\n", encoding="utf-8")
    with pytest.raises(EvaluationRunError, match="test-only evaluation path"):
        run_evaluation(dataset, manifest, predictions, split="test")

    bundle = json.loads(predictions.read_text(encoding="utf-8"))
    bundle["origin_declaration"] = "benchmark_candidate"
    predictions.write_text(json.dumps(bundle), encoding="utf-8")
    message = (
        "dataset eligibility_status='approved'"
        if dataset_status != "approved"
        else "pending or rejected source IDs"
    )
    with pytest.raises(EvaluationRunError, match=message):
        run_evaluation(dataset, manifest, predictions, split="test")


@pytest.mark.parametrize("marker_location", ["record", "source"])
def test_production_runner_rejects_synthetic_origin_dataset_metadata(
    tmp_path, marker_location
) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(tmp_path)
    record = json.loads(dataset.read_text(encoding="utf-8"))
    if marker_location == "record":
        record["origin_declaration"] = "synthetic_test"
    else:
        record["sources"][0]["metadata"]["fixture_origin"] = "synthetic_test"
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
    bundle = json.loads(predictions.read_text(encoding="utf-8"))
    bundle["origin_declaration"] = "benchmark_candidate"
    predictions.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="explicitly marked.*synthetic_test"):
        run_evaluation(dataset, manifest, predictions, split="test")


def test_approved_dataset_with_incomplete_annotation_cannot_be_scored(tmp_path) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(tmp_path)
    records = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    records[0]["annotations"][0]["evidence_judgments"][0]["nli_label"] = None
    dataset.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="not complete for scoring.*relevance/NLI missing"):
        loaded = load_evaluation_dataset(dataset, manifest)
        _validate_ai_specific_scoring_readiness(manifest, loaded.examples)


def test_rejects_prediction_files_for_wrong_selected_split(tmp_path) -> None:
    bundle = _bundle_payload(split="train")
    dataset, predictions, manifest, _ = _write_inputs(tmp_path, bundle=bundle)
    with pytest.raises(EvaluationRunError, match="prediction split"):
        run_synthetic_evaluation_for_tests(dataset, manifest, predictions, split="test")


def test_result_has_actual_utc_timestamp_stable_json_and_refuses_overwrite(tmp_path) -> None:
    result, _, _, _ = _run(tmp_path)
    timestamp = result.run["timestamp_utc"]
    assert timestamp.endswith("Z")
    assert result.to_json() == result.to_json()
    payload = json.loads(result.to_json())
    assert payload["run"]["timestamp_utc"] == timestamp
    assert payload["run"]["byte_for_byte_reproducibility_claimed"] is False

    output = tmp_path / "reports" / "evaluation.json"
    write_evaluation_result(result, output)
    assert json.loads(output.read_text(encoding="utf-8"))["dataset"]["sha256_computed"]
    with pytest.raises(EvaluationRunError, match="Refusing to overwrite"):
        write_evaluation_result(result, output)


def test_metric_config_rejects_invalid_cutoffs() -> None:
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            MetricConfig(precision_k=value)


def test_prediction_bundle_hash_is_recorded_and_timestamp_is_per_run(tmp_path) -> None:
    first, _, prediction_path, dataset_hash = _run(tmp_path)
    assert first.dataset["sha256_computed"] == dataset_hash
    assert first.predictions["sha256"] == hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    assert first.run["software"]["python"]
    assert first.run["software"]["packages"]
    # The timestamp is produced by each execution; tests do not require runs to
    # differ because the documented format has second-level resolution.
    second, *_ = _run(tmp_path)
    assert second.run["timestamp_utc"].endswith("Z")


def test_bundle_synthetic_declaration_is_preserved_as_self_reported(tmp_path) -> None:
    result, *_ = _run(tmp_path)
    assert result.run["origin_declaration_is_self_reported"] is True
    assert result.run["evaluation_origin_declaration"] == "synthetic_test"


def test_snapshot_bound_v2_runs_only_against_verified_snapshot_records(tmp_path) -> None:
    snapshot_dir, predictions, snapshot, _manifest_obj, _payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )

    result = run_synthetic_snapshot_evaluation_for_tests(
        snapshot_dir, predictions, split=split
    )

    assert result.run["snapshot"]["snapshot_id"] == snapshot["snapshot_id"]
    assert result.run["snapshot"]["manifest_sha256"] == snapshot["manifest_sha256"]
    assert result.predictions["format_version"] == 2
    assert result.dataset["sha256_computed"]
    assert result.counts["selected_split_examples"] == 1


def test_snapshot_runner_does_not_reopen_original_dataset_path(tmp_path) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, _payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )
    original_input = tmp_path / "snapshot-input.jsonl"
    original_input.write_text("unrelated replacement bytes", encoding="utf-8")

    result = run_synthetic_snapshot_evaluation_for_tests(
        snapshot_dir, predictions, split=split
    )

    assert result.counts["selected_split_examples"] == 1


def test_prediction_replacement_after_binding_cannot_change_scored_bundle(
    tmp_path, monkeypatch
) -> None:
    snapshot_dir, predictions, snapshot, _manifest_obj, original_payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )
    original_loader = evaluation_runner.load_prediction_bundle
    loaded_bundles = []

    def track_load(path):
        bundle = original_loader(path)
        loaded_bundles.append(bundle)
        return bundle

    original_core = evaluation_runner._run_evaluation_impl
    observed_scoring_bundles = []

    def replace_file_then_score(*args, **kwargs):
        scoring_bundle = kwargs["_prediction_bundle"]
        observed_scoring_bundles.append(scoring_bundle)
        replacement = json.loads(json.dumps(original_payload))
        replacement["snapshot"]["snapshot_id"] = "sha256-" + "0" * 64
        replacement["predictions"][0]["verdict"] = "Refuted"
        predictions.write_text(json.dumps(replacement), encoding="utf-8")
        return original_core(*args, **kwargs)

    monkeypatch.setattr(evaluation_runner, "load_prediction_bundle", track_load)
    monkeypatch.setattr(evaluation_runner, "_run_evaluation_impl", replace_file_then_score)

    result = run_synthetic_snapshot_evaluation_for_tests(
        snapshot_dir, predictions, split=split
    )

    assert len(loaded_bundles) == 1
    assert observed_scoring_bundles[0] is loaded_bundles[0]
    assert predictions.read_text(encoding="utf-8") != json.dumps(original_payload)
    assert result.predictions["sha256"] == loaded_bundles[0].sha256
    assert result.run["snapshot"]["snapshot_id"] == snapshot["snapshot_id"]
    assert result.final_verdict.accuracy.value == pytest.approx(1.0)


@pytest.mark.parametrize("field", ["snapshot_id", "manifest_sha256"])
def test_snapshot_runner_rejects_wrong_snapshot_binding(tmp_path, field) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(tmp_path, synthetic=False)
    )
    if field == "snapshot_id":
        payload["snapshot"][field] = "sha256-" + "0" * 64
    else:
        payload["snapshot"][field] = "0" * 64
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match=field):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p["dataset"].update(dataset_id="other"), "dataset_id"),
        (lambda p: p["dataset"].update(version="other"), "dataset version"),
        (lambda p: p["dataset"].update(family="averitec"), "dataset family"),
        (lambda p: p["dataset"].update(split="train"), "prediction split"),
    ],
)
def test_snapshot_runner_rejects_dataset_and_split_mismatches(tmp_path, mutate, message) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(tmp_path, synthetic=False)
    )
    mutate(payload)
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match=message):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


@pytest.mark.parametrize("case", ["missing", "duplicate", "unexpected"])
def test_snapshot_runner_rejects_non_exact_prediction_id_coverage(tmp_path, case) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )
    first = payload["predictions"][0]
    if case == "missing":
        payload["predictions"] = []
        expected_message = "exactly match"
    elif case == "duplicate":
        payload["predictions"].append(first)
        expected_message = "duplicate example_id"
    else:
        first["example_id"] = "not-in-snapshot"
        expected_message = "exactly match"
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((EvaluationRunError, PredictionBundleError), match=expected_message):
        run_synthetic_snapshot_evaluation_for_tests(snapshot_dir, predictions, split=split)


def test_snapshot_runner_rejects_synthetic_bundle_in_production(tmp_path) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, _payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )
    with pytest.raises(EvaluationRunError, match="Synthetic-origin"):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


def test_snapshot_runner_rejects_pending_ai_dataset_before_scoring(tmp_path) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(tmp_path, synthetic=False)
    )
    # The bundle's origin is not authorization. The fixture records have no
    # synthetic markers, so this exercises the actual pending-eligibility gate.
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="eligibility_status='approved'"):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


def test_snapshot_runner_rejects_pending_source_before_scoring(tmp_path) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(
            tmp_path,
            synthetic=False,
            dataset_eligibility="approved",
            source_eligibility="pending",
        )
    )
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="approved eligibility for every source"):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


def test_snapshot_runner_rejects_modified_snapshot_content(tmp_path) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, _payload, split = (
        _create_snapshot_prediction_inputs(tmp_path)
    )
    frozen_file = snapshot_dir / "data" / "records.jsonl"
    frozen_file.write_text(frozen_file.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="Snapshot verification failed"):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)


def test_raw_runner_rejects_v2_to_prevent_snapshot_binding_bypass(tmp_path) -> None:
    records = _dataset_payload()
    for record in records:
        for source in record["sources"]:
            source["metadata"] = {}
    dataset, predictions, manifest, _ = _write_inputs(tmp_path, examples=records)
    payload = _bundle_payload()
    payload["format_version"] = 2
    payload["prediction_schema_version"] = 1
    payload["snapshot"] = {
        "snapshot_id": "sha256-" + "a" * 64,
        "manifest_sha256": "b" * 64,
    }
    payload["origin_declaration"] = "benchmark_candidate"
    predictions.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunError, match="run_snapshot_evaluation"):
        run_evaluation(dataset, manifest, predictions, split="test")


def test_generic_snapshot_runner_rejects_averitec_partition_claims(tmp_path, monkeypatch) -> None:
    manifest = DatasetManifest(
        dataset_id="averitec-synthetic-snapshot-fixture",
        family=DatasetFamily.AVERITEC,
        version="fixture-v1",
        license="CC BY-NC 4.0",
        citation="Synthetic fixture only; no benchmark record.",
        source_url="https://example.org/averitec-snapshot-fixture",
    )
    record = {
        "example_id": "averitec-fixture-dev-1",
        "family": "averitec",
        "split": "validation",
        "claim": "Synthetic AVeriTeC-shaped record for test coverage only.",
        "domain": None,
        "verdict": "Not Enough Evidence",
        "original_label": "Not Enough Evidence",
        "sources": [],
        "evidence": [],
        "origin": "synthetic_test",
    }
    dataset_file = tmp_path / "averitec-fixture.jsonl"
    dataset_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    snapshot_dir = tmp_path / "averitec-snapshot"
    snapshot = create_snapshot(
        snapshot_dir,
        {"records.jsonl": dataset_file},
        manifest,
        split_assignment={
            "policy": "preserve synthetic test partition",
            "algorithm": "test fixture only",
            "seed": None,
            "parameters": {"official_partition": "dev", "test_only": True},
        },
    )
    prediction_file = tmp_path / "averitec-v2-predictions.json"
    prediction_file.write_text(json.dumps({
        "format_version": 2,
        "prediction_schema_version": 1,
        "snapshot": {
            "snapshot_id": snapshot["snapshot_id"],
            "manifest_sha256": snapshot["manifest_sha256"],
        },
        "dataset": {
            "dataset_id": manifest.dataset_id,
            "version": manifest.version,
            "family": "averitec",
            "split": "validation",
        },
        "origin_declaration": "synthetic_test",
        "producer": {"name": "synthetic fixture producer"},
        "predictions": [{
            "example_id": record["example_id"],
            "verdict": "Not Enough Evidence",
            "retrieved_evidence_ids": [],
            "gold_pair_nli_predictions": [],
            "retrieved_nli_predictions": [],
            "subclaim_attributions": [],
        }],
    }), encoding="utf-8")

    metric_calls = []

    def unexpected_metric_call(*_args, **_kwargs):
        metric_calls.append(True)
        raise AssertionError("generic AVeriTeC snapshot records must not be scored")

    monkeypatch.setattr(evaluation_runner, "classification_metrics", unexpected_metric_call)
    with pytest.raises(EvaluationRunError, match="official train/dev partition provenance"):
        run_snapshot_evaluation(snapshot_dir, prediction_file, split="validation")
    assert metric_calls == []


def test_public_raw_runner_blocks_v1_test_scoring(tmp_path, monkeypatch) -> None:
    dataset, predictions, manifest = _write_ai_candidate_inputs(tmp_path)
    record = json.loads(dataset.read_text(encoding="utf-8"))
    record["sources"][0]["metadata"].pop("fixture_origin", None)
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
    bundle = json.loads(predictions.read_text(encoding="utf-8"))
    bundle["origin_declaration"] = "benchmark_candidate"
    predictions.write_text(json.dumps(bundle), encoding="utf-8")
    metric_calls = []

    def unexpected_metrics(*_args, **_kwargs):
        metric_calls.append(True)
        raise AssertionError("ordinary test evaluation must not calculate metrics")

    monkeypatch.setattr(evaluation_runner, "retrieval_metrics", unexpected_metrics)
    with pytest.raises(EvaluationRunError, match="test split is protected"):
        run_evaluation(dataset, manifest, predictions, split="test")
    assert metric_calls == []
    with pytest.raises(EvaluationRunError, match="Test scoring requires a verified snapshot"):
        evaluation_runner._run_evaluation_impl(
            dataset, manifest, predictions, split="test"
        )
    with pytest.raises(TypeError, match="_allow_test_split"):
        evaluation_runner._run_evaluation_impl(
            dataset, manifest, predictions, split="test", _allow_test_split=True
        )
    with pytest.raises(TypeError, match="_before_scoring"):
        evaluation_runner._run_evaluation_impl(
            dataset, manifest, predictions, split="test",
            _before_scoring=lambda _context: {"single_use": True},
        )
    assert metric_calls == []


def test_public_snapshot_runner_blocks_test_scoring(tmp_path, monkeypatch) -> None:
    snapshot_dir, predictions, _snapshot, _manifest_obj, payload, split = (
        _create_snapshot_prediction_inputs(
            tmp_path,
            synthetic=False,
            dataset_eligibility="approved",
            source_eligibility="approved",
        )
    )
    split = "test"
    snapshot_records = [
        json.loads(line)
        for line in (snapshot_dir / "data" / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    selected_records = [item for item in snapshot_records if item["split"] == split]
    payload["dataset"]["split"] = split
    payload["predictions"] = [
        _prediction(item["example_id"], "Supported", [item["evidence"][0]["evidence_id"]])
        for item in selected_records
    ]
    predictions.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(evaluation_runner, "_validate_ai_specific_scoring_readiness", lambda *_a, **_k: None)
    metric_calls = []

    def unexpected_metrics(*_args, **_kwargs):
        metric_calls.append(True)
        raise AssertionError("ordinary snapshot test evaluation must not calculate metrics")

    monkeypatch.setattr(evaluation_runner, "retrieval_metrics", unexpected_metrics)
    with pytest.raises(EvaluationRunError, match="test split is protected"):
        run_snapshot_evaluation(snapshot_dir, predictions, split=split)
    assert metric_calls == []
    with pytest.raises(EvaluationRunError, match="test split is protected"):
        evaluation_runner._run_snapshot_evaluation_impl(
            snapshot_dir, predictions, split=split
        )
    with pytest.raises(TypeError, match="_allow_test_split"):
        evaluation_runner._run_snapshot_evaluation_impl(
            snapshot_dir, predictions, split=split, _allow_test_split=True
        )
    with pytest.raises(TypeError, match="_before_scoring"):
        evaluation_runner._run_snapshot_evaluation_impl(
            snapshot_dir, predictions, split=split,
            _before_scoring=lambda _context: {"single_use": True},
        )
    assert metric_calls == []
