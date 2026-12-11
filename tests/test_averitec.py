"""Synthetic coverage for AVeriTeC conversion and classification-only scoring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evaluation.averitec import (
    AVERITEC_CONVERSION_VERSION,
    AVERI_TEC_LABEL_MAP,
    AVeriTeCDataError,
    convert_averitec_dataset,
    run_averitec_classification,
)
from evaluation.runner import EvaluationRunError, PredictionAlignmentError
from evaluation.testing import run_synthetic_averitec_classification_for_tests
from evaluation.schema import (
    DatasetFamily,
    DatasetManifest,
    EvaluationSplit,
    FinalVerdict,
)


def _raw(claim: str, label: str, *, questions=None) -> dict:
    return {
        "claim": claim,
        "label": label,
        "justification": "Synthetic fixture rationale; not a benchmark annotation.",
        "questions": questions if questions is not None else [{
            "question": "Synthetic test question?",
            "answers": [{
                "answer": "Synthetic answer text.",
                "answer_type": "Abstractive",
                "source_url": "https://example.org/synthetic-source",
                "cached_source_url": "bad-cached-value",
                "source_medium": "Synthetic fixture",
            }],
        }],
        "claim_date": "2-1-2025",
        "custom_metadata": {"fixture": True},
    }


def _write_source(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


def _manifest(train_path: Path, dev_path: Path, **overrides) -> DatasetManifest:
    conversion = convert_averitec_dataset(train_path, dev_path)
    values = {
        "dataset_id": "averitec-synthetic-test-only",
        "family": DatasetFamily.AVERITEC,
        "version": conversion.dataset_version,
        "license": "CC BY-NC 4.0",
        "citation": "Synthetic fixture only; no external dataset citation.",
        "source_url": "https://example.org/synthetic-averitec-fixture",
        "sha256": None,
    }
    values.update(overrides)
    return DatasetManifest(**values)


def _prediction_bundle(
    dataset_id: str,
    version: str,
    split: str,
    records: list[tuple[str, str]],
) -> dict:
    return {
        "format_version": 1,
        "dataset": {
            "dataset_id": dataset_id,
            "version": version,
            "family": "averitec",
            "split": split,
        },
        "origin_declaration": "synthetic_test",
        "producer": {
            "name": "synthetic unit-test fixture",
            "model_id": None,
            "model_revision": None,
            "seed": None,
            "configuration": {"fixture_only": True, "model_inference_performed": False},
        },
        "predictions": [
            {
                "example_id": example_id,
                "verdict": verdict,
                "retrieved_evidence_ids": [],
                "gold_pair_nli_predictions": [],
                "retrieved_nli_predictions": [],
                "subclaim_attributions": [],
            }
            for example_id, verdict in records
        ],
    }


def test_preserves_exact_label_aliases_and_maps_to_project_verdicts() -> None:
    assert AVERI_TEC_LABEL_MAP["Conflicting Evidence/Cherrypicking"] == FinalVerdict.CONFLICTING_EVIDENCE
    assert AVERI_TEC_LABEL_MAP["Conflicting Evidence/Cherry-picking"] == FinalVerdict.CONFLICTING_EVIDENCE
    assert AVERI_TEC_LABEL_MAP["Supported"] == FinalVerdict.SUPPORTED
    assert AVERI_TEC_LABEL_MAP["Refuted"] == FinalVerdict.REFUTED
    assert AVERI_TEC_LABEL_MAP["Not Enough Evidence"] == FinalVerdict.NOT_ENOUGH_EVIDENCE


def test_conversion_uses_stable_ids_preserves_official_partitions_and_raw_fields(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [
        _raw("Synthetic train claim.", "Supported"),
        _raw("Second synthetic train claim.", "Refuted"),
    ])
    dev = _write_source(tmp_path / "dev.json", [_raw("Synthetic dev claim.", "Not Enough Evidence")])
    original_hashes = (hashlib.sha256(train.read_bytes()).hexdigest(), hashlib.sha256(dev.read_bytes()).hexdigest())

    first = convert_averitec_dataset(train, dev)
    second = convert_averitec_dataset(train, dev)

    assert [record.example_id for record in first.train.records] == [
        "averitec-train-000001", "averitec-train-000002"
    ]
    assert first.validation.records[0].example_id == "averitec-dev-000001"
    assert first.train.records[0].split == EvaluationSplit.TRAIN
    assert first.validation.records[0].split == EvaluationSplit.VALIDATION
    assert first.validation.records[0].official_partition == "dev"
    assert first.train.records[0].original_record["questions"] == json.loads(train.read_text())[0]["questions"]
    assert first.train.records[0].original_record["justification"].startswith("Synthetic")
    assert first.train.records[0].verdict == FinalVerdict.SUPPORTED
    assert first.train.records[0].to_dict()["evidence_annotations"] == {
        "relevant_to_claim": "unavailable_in_source_dataset",
        "nli_label": "unavailable_in_source_dataset",
    }
    assert [item.to_dict() for item in first.records] == [item.to_dict() for item in second.records]
    assert first.conversion_version == AVERITEC_CONVERSION_VERSION
    assert original_hashes == (hashlib.sha256(train.read_bytes()).hexdigest(), hashlib.sha256(dev.read_bytes()).hexdigest())


def test_empty_claim_is_quarantined_with_original_row_and_reason(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [
        _raw("Valid synthetic claim.", "Supported"),
        _raw("   ", "Refuted"),
    ])
    dev = _write_source(tmp_path / "dev.json", [])
    conversion = convert_averitec_dataset(train, dev)

    assert len(conversion.train.records) == 1
    assert len(conversion.train.quarantined) == 1
    excluded = conversion.train.quarantined[0]
    assert excluded.original_row_number == 2
    assert excluded.example_id == "averitec-train-000002"
    assert excluded.exclusion_reason == "empty_claim"
    assert excluded.original_record["claim"] == "   "
    assert conversion.train.exclusion_counts == {"empty_claim": 1}
    assert conversion.manifest_dict()["exclusion_counts"]["train"] == {"empty_claim": 1}


def test_invalid_and_missing_source_urls_are_audited_and_raw_values_preserved(tmp_path) -> None:
    row = _raw("Synthetic URL audit claim.", "Supported", questions=[{
        "question": "Where is the synthetic source?",
        "answers": [
            {"answer": "A", "answer_type": "Extractive", "source_url": "Metadata"},
            {"answer": "B", "answer_type": "Unanswerable", "source_url": "", "cached_source_url": "file:///C:/private.pdf"},
            {"answer": "C", "answer_type": "Boolean", "cached_source_url": "https://example.org/cached"},
        ],
    }])
    train = _write_source(tmp_path / "train.json", [row])
    dev = _write_source(tmp_path / "dev.json", [])
    converted = convert_averitec_dataset(train, dev).train

    assert converted.valid_source_url_count == 0
    assert converted.invalid_source_url_count == 1
    assert converted.missing_source_url_count == 2
    audit = converted.records[0].source_url_audit
    assert audit[0]["source_url"] == "Metadata"
    assert audit[0]["source_url_valid_http"] is False
    assert audit[1]["cached_source_url_valid_http"] is False
    assert audit[2]["cached_source_url_valid_http"] is True
    assert converted.records[0].original_record["questions"] == row["questions"]


def test_unknown_label_and_malformed_record_fail_with_context(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [_raw("Synthetic claim.", "Other")])
    dev = _write_source(tmp_path / "dev.json", [])
    with pytest.raises(AVeriTeCDataError, match="train.json:row 1.*unsupported original"):
        convert_averitec_dataset(train, dev)

    _write_source(train, [{"claim": "Missing fields"}])
    with pytest.raises(AVeriTeCDataError, match="missing required source fields"):
        convert_averitec_dataset(train, dev)


def test_conversion_writes_partition_and_quarantine_files_without_overwrite(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [_raw("Synthetic claim.", "Supported")])
    dev = _write_source(tmp_path / "dev.json", [_raw(" ", "Refuted")])
    output = tmp_path / "processed" / "averitec"

    converted = convert_averitec_dataset(train, dev, output_directory=output)
    normalized_train = json.loads((output / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    quarantined = json.loads((output / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()[0])
    provenance = json.loads((output / "conversion_manifest.json").read_text(encoding="utf-8"))

    assert normalized_train["family"] == "averitec"
    assert normalized_train["split"] == "train"
    assert normalized_train["original_record"]["label"] == "Supported"
    assert quarantined["original_row_number"] == 1
    assert provenance["input_files"]["train"]["sha256"] == converted.train.source_sha256
    assert provenance["exclusion_counts"]["dev"] == {"empty_claim": 1}
    with pytest.raises(AVeriTeCDataError, match="Refusing to overwrite"):
        converted.write(output)


def test_classification_only_runner_uses_existing_metrics_and_marks_other_groups_unavailable(tmp_path) -> None:
    labels = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"]
    train = _write_source(tmp_path / "train.json", [
        _raw("Synthetic claim supported.", labels[0]),
        _raw("Synthetic claim refuted.", labels[1]),
        _raw("Synthetic claim insufficient.", labels[2]),
        _raw("Synthetic claim conflict.", labels[3]),
    ])
    dev = _write_source(tmp_path / "dev.json", [_raw("Synthetic dev claim.", "Supported")])
    conversion = convert_averitec_dataset(train, dev)
    manifest = _manifest(train, dev, dataset_id="synthetic-averitec")
    predictions = _prediction_bundle(
        "synthetic-averitec", manifest.version, "train", [
            ("averitec-train-000001", "Supported"),
            ("averitec-train-000002", "Supported"),
            ("averitec-train-000003", "Not Enough Evidence"),
            ("averitec-train-000004", "Conflicting Evidence"),
        ],
    )
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(json.dumps(predictions), encoding="utf-8")
    manifest = _manifest(
        train, dev, dataset_id="synthetic-averitec", sha256=conversion.combined_sha256
    )

    result = run_synthetic_averitec_classification_for_tests(
        train, dev, manifest, prediction_path, split=EvaluationSplit.TRAIN
    )

    assert result.final_verdict.accuracy.value == pytest.approx(0.75)
    assert result.final_verdict.accuracy.denominator == 4
    assert result.final_verdict.confusion_matrix[1][0] == 1
    assert result.final_verdict.macro_f1.value == pytest.approx(2 / 3)
    assert result.run["official_partition"] == "train"
    assert result.run["evaluation_origin_declaration"] == "synthetic_test"
    assert result.dataset["input_sha256"]["train"] == conversion.train.source_sha256
    for metric_name in ("retrieval", "gold_pair_nli", "retrieved_nli", "insufficient_evidence", "evidence_attribution"):
        assert result.unavailable_metrics[metric_name]["status"] == "unavailable"
    exported = json.loads(result.to_json())
    assert exported["metrics"]["retrieval"]["status"] == "unavailable"
    assert exported["metrics"]["final_verdict"]["accuracy"]["value"] == pytest.approx(0.75)


def test_production_runner_rejects_synthetic_bundle_before_metric_calculation(
    tmp_path, monkeypatch
) -> None:
    import evaluation.averitec as averitec_module

    train = _write_source(tmp_path / "train.json", [_raw("Synthetic claim.", "Supported")])
    dev = _write_source(tmp_path / "dev.json", [_raw("Synthetic dev claim.", "Refuted")])
    manifest = _manifest(train, dev, dataset_id="synthetic-averitec")
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(
        json.dumps(_prediction_bundle(
            manifest.dataset_id,
            manifest.version,
            "train",
            [("averitec-train-000001", "Supported")],
        )),
        encoding="utf-8",
    )
    metric_calls = []

    def unexpected_metric_call(*_args, **_kwargs):
        metric_calls.append(True)
        raise AssertionError("classification metrics must not run for synthetic bundles")

    monkeypatch.setattr(averitec_module, "classification_metrics", unexpected_metric_call)
    with pytest.raises(EvaluationRunError, match="Synthetic-origin AVeriTeC bundles"):
        run_averitec_classification(
            train, dev, manifest, prediction_path, split=EvaluationSplit.TRAIN
        )
    assert metric_calls == []


def test_dev_records_are_evaluated_as_validation_without_reassignment(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [_raw("Synthetic train claim.", "Supported")])
    dev = _write_source(tmp_path / "dev.json", [_raw("Synthetic dev claim.", "Refuted")])
    manifest = _manifest(train, dev, dataset_id="synthetic-averitec")
    bundle = _prediction_bundle(
        "synthetic-averitec", manifest.version, "validation",
        [("averitec-dev-000001", "Refuted")],
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(bundle), encoding="utf-8")
    result = run_synthetic_averitec_classification_for_tests(
        train,
        dev,
        manifest,
        predictions,
        split="validation",
    )
    assert result.run["official_partition"] == "dev"
    assert result.counts["included_examples"] == 1
    assert result.final_verdict.accuracy.value == 1.0


def test_alignment_and_manifest_hash_mismatches_block_classification(tmp_path) -> None:
    train = _write_source(tmp_path / "train.json", [_raw("Synthetic train claim.", "Supported")])
    dev = _write_source(tmp_path / "dev.json", [_raw("Synthetic dev claim.", "Refuted")])
    manifest = _manifest(train, dev, dataset_id="synthetic-averitec")
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(_prediction_bundle(
        manifest.dataset_id, manifest.version, "train", [("wrong-id", "Supported")]
    )), encoding="utf-8")
    with pytest.raises(PredictionAlignmentError, match="Prediction IDs must exactly match"):
        run_synthetic_averitec_classification_for_tests(
            train, dev, manifest, predictions, split="train"
        )

    wrong_hash = _manifest(train, dev, dataset_id="synthetic-averitec", sha256="0" * 64)
    predictions.write_text(json.dumps(_prediction_bundle(
        wrong_hash.dataset_id, wrong_hash.version, "train", [("averitec-train-000001", "Supported")]
    )), encoding="utf-8")
    with pytest.raises(EvaluationRunError, match="combined train/dev input hash"):
        run_synthetic_averitec_classification_for_tests(
            train, dev, wrong_hash, predictions, split="train"
        )
