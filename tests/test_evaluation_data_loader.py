"""Synthetic format and schema-validation tests for evaluation data loading."""

import csv
import json

import pytest

from evaluation.data_loader import EvaluationDataError, load_evaluation_dataset
from evaluation.schema import DatasetFamily, DatasetManifest, EligibilityStatus


def manifest() -> DatasetManifest:
    return DatasetManifest(
        dataset_id="synthetic-test",
        family=DatasetFamily.AVERITEC,
        version="fixture-1",
        license="CC BY-NC 4.0",
        citation="Synthetic test fixture; not a dataset citation.",
        source_url="https://example.org/synthetic-fixture",
    )


def record(example_id: str = "claim-1") -> dict:
    return {
        "example_id": example_id,
        "family": "averitec",
        "split": "train",
        "claim": "Synthetic claim for loader tests.",
        "domain": None,
        "verdict": "Supported",
        "original_label": "Supported",
        "sources": [{
            "source_id": "source-1",
            "source_name": "Synthetic source",
            "url": "https://example.org/source",
            "license": "CC BY-NC 4.0",
            "document_id": "document-1",
        }],
        "evidence": [{
            "evidence_id": "evidence-1",
            "text": "Synthetic supporting evidence.",
            "source_id": "source-1",
            "relevant_to_claim": True,
            "nli_label": "entailment",
        }],
    }


def write_jsonl(tmp_path, records, text_suffix=""):
    path = tmp_path / "fixture.jsonl"
    path.write_text(
        "\n".join(json.dumps(item) for item in records) + text_suffix,
        encoding="utf-8",
    )
    return path


def test_load_jsonl_validates_schema_and_preserves_extra_metadata(tmp_path):
    item = record()
    item["question_id"] = 42
    loaded = load_evaluation_dataset(write_jsonl(tmp_path, [item]), manifest())

    assert loaded.manifest == manifest()
    assert len(loaded.examples) == 1
    assert loaded.examples[0].example_id == "claim-1"
    assert loaded.metadata_for("claim-1") == {"question_id": 42}


def test_load_csv_parses_nested_json_fields(tmp_path):
    item = record()
    path = tmp_path / "fixture.csv"
    columns = list(item)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow({
            key: json.dumps(value) if key in {"sources", "evidence"} else value
            for key, value in item.items()
        })

    loaded = load_evaluation_dataset(path, manifest())
    assert loaded.examples[0].evidence[0].source_id == "source-1"


def test_csv_extra_metadata_is_preserved(tmp_path):
    item = record()
    item["publisher_metadata"] = '{"organization":"Synthetic Lab"}'
    path = tmp_path / "metadata.csv"
    columns = list(item)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow({
            key: json.dumps(value) if key in {"sources", "evidence"} else value
            for key, value in item.items()
        })

    loaded = load_evaluation_dataset(path, manifest())
    assert loaded.metadata_for("claim-1")["publisher_metadata"] == item["publisher_metadata"]


@pytest.mark.parametrize("suffix", [".jsonl", ".ndjson"])
def test_jsonl_aliases_are_supported(tmp_path, suffix):
    path = tmp_path / f"fixture{suffix}"
    path.write_text(json.dumps(record()), encoding="utf-8")
    assert len(load_evaluation_dataset(path, manifest()).examples) == 1


def test_duplicate_identifier_is_reported_with_record_location(tmp_path):
    with pytest.raises(EvaluationDataError, match=r"line 2.*duplicate example_id"):
        load_evaluation_dataset(write_jsonl(tmp_path, [record(), record()]), manifest())


def _ai_manifest() -> DatasetManifest:
    return DatasetManifest(
        "synthetic-ai-loader-fixture", DatasetFamily.AI_SPECIFIC, "synthetic-1",
        "Synthetic test fixture only", "No external dataset", "https://example.org/synthetic-ai",
    )


def _ai_record() -> dict:
    item = record("synthetic-ai-record")
    item.update({
        "family": "ai_specific",
        "domain": "generative_ai",
        "verdict": "Supported",
    })
    item.pop("original_label")
    item["sources"][0]["eligibility_status"] = "approved"
    item["annotations"] = [
        {
            "annotator_id": "synthetic-a",
            "verdict": "Supported",
            "justification": "Synthetic loader test judgment.",
            "evidence_ids": ["evidence-1"],
            "subclaim_evidence": [],
            "evidence_judgments": [{
                "evidence_id": "evidence-1",
                "subclaim_id": None,
                "relevant_to_claim": True,
                "nli_label": "entailment",
            }],
        },
        {
            "annotator_id": "synthetic-b",
            "verdict": "Supported",
            "justification": "Synthetic loader test judgment.",
            "evidence_ids": ["evidence-1"],
            "subclaim_evidence": None,
            "evidence_judgments": [{
                "evidence_id": "evidence-1",
                "subclaim_id": None,
                "relevant_to_claim": None,
                "nli_label": None,
            }],
        },
    ]
    return item


def test_independent_evidence_judgments_round_trip_and_missing_values_stay_missing(tmp_path):
    loaded = load_evaluation_dataset(write_jsonl(tmp_path, [_ai_record()]), _ai_manifest())
    example = loaded.examples[0]

    assert example.sources[0].eligibility_status == EligibilityStatus.APPROVED
    assert example.annotations[0].evidence_judgments[0].relevant_to_claim is True
    assert example.annotations[0].evidence_judgments[0].nli_label.value == "entailment"
    assert example.annotations[1].evidence_judgments[0].relevant_to_claim is None
    assert example.annotations[1].evidence_judgments[0].nli_label is None
    assert example.annotations[0].subclaim_evidence == ()
    assert example.annotations[1].subclaim_evidence is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("relevant_to_claim", "true", "Python bool"),
        ("nli_label", "unknown", "nli_label must be one of"),
        ("evidence_id", "missing-evidence", "unknown evidence or sub-claims"),
    ],
)
def test_invalid_independent_evidence_judgments_fail_validation(tmp_path, field, value, message):
    item = _ai_record()
    item["annotations"][0]["evidence_judgments"][0][field] = value
    with pytest.raises(EvaluationDataError, match=message):
        load_evaluation_dataset(write_jsonl(tmp_path, [item]), _ai_manifest())


def test_incomplete_annotation_and_gold_judgments_load_without_coercion(tmp_path):
    item = _ai_record()
    item["verdict"] = None
    item["evidence"][0]["relevant_to_claim"] = None
    item["evidence"][0]["nli_label"] = None
    item["annotations"] = item["annotations"][:1]
    item["annotations"][0]["verdict"] = None
    loaded = load_evaluation_dataset(write_jsonl(tmp_path, [item]), _ai_manifest())

    assert loaded.examples[0].verdict is None
    assert loaded.examples[0].evidence[0].relevant_to_claim is None
    assert loaded.examples[0].evidence[0].nli_label is None
    assert len(loaded.examples[0].annotations) == 1


@pytest.mark.parametrize("field", ["example_id", "family", "split", "claim", "domain", "verdict", "sources", "evidence"])
def test_missing_required_json_field_is_actionable(tmp_path, field):
    item = record()
    del item[field]
    with pytest.raises(EvaluationDataError, match=rf"missing required fields:.*{field}"):
        load_evaluation_dataset(write_jsonl(tmp_path, [item]), manifest())


def test_invalid_schema_reference_is_reported_with_location(tmp_path):
    item = record()
    item["evidence"][0]["source_id"] = "unknown-source"
    with pytest.raises(EvaluationDataError, match=r"line 1: schema validation failed.*unknown source"):
        load_evaluation_dataset(write_jsonl(tmp_path, [item]), manifest())


def test_invalid_nested_boolean_is_not_coerced(tmp_path):
    item = record()
    item["evidence"][0]["relevant_to_claim"] = 1
    with pytest.raises(EvaluationDataError, match="Python bool"):
        load_evaluation_dataset(write_jsonl(tmp_path, [item]), manifest())


def test_family_must_match_manifest(tmp_path):
    with pytest.raises(EvaluationDataError, match="does not match manifest family"):
        load_evaluation_dataset(write_jsonl(tmp_path, [record()]), DatasetManifest(
            "ai-test", DatasetFamily.AI_SPECIFIC, "v1", "local-test",
            "Synthetic fixture.", "https://example.org/ai-fixture"
        ))


def test_csv_missing_headers_are_reported(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("example_id,claim\na,claim\n", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="missing required columns"):
        load_evaluation_dataset(path, manifest())


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("example_id,claim,,family,split,domain,verdict,sources,evidence\n", "empty column names"),
        ("example_id,claim,claim,family,split,domain,verdict,sources,evidence\n", "duplicate column names"),
        ("example_id,claim, claim ,family,split,domain,verdict,sources,evidence\n", "duplicate column names"),
    ],
)
def test_invalid_csv_headers_are_rejected_actionably(tmp_path, header, message):
    path = tmp_path / "invalid-header.csv"
    path.write_text(header, encoding="utf-8")
    with pytest.raises(EvaluationDataError, match=message):
        load_evaluation_dataset(path, manifest())


def test_malformed_json_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"example_id":\n', encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="line 1: invalid JSON"):
        load_evaluation_dataset(path, manifest())


def test_non_object_json_record_is_rejected(tmp_path):
    with pytest.raises(EvaluationDataError, match="record must be a JSON object"):
        load_evaluation_dataset(write_jsonl(tmp_path, [["not", "an", "object"]]), manifest())


def test_empty_file_and_unsupported_extension_are_rejected(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="contains no records"):
        load_evaluation_dataset(empty, manifest())
    unsupported = tmp_path / "fixture.txt"
    unsupported.write_text("data", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="Supported evaluation dataset formats"):
        load_evaluation_dataset(unsupported, manifest())


def test_missing_path_and_invalid_manifest_are_rejected(tmp_path):
    with pytest.raises(EvaluationDataError, match="was not found"):
        load_evaluation_dataset(tmp_path / "missing.jsonl", manifest())
    valid_path = write_jsonl(tmp_path, [record()])
    with pytest.raises(EvaluationDataError, match="validated DatasetManifest"):
        load_evaluation_dataset(valid_path, object())
