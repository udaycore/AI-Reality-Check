"""Synthetic-only tests for evaluation uploads and rendering."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from evaluation.runner import (
    EvaluationRunError,
    PredictionAlignmentError,
    run_evaluation,
)
from evaluation.testing import (
    run_synthetic_averitec_classification_for_tests,
    run_synthetic_evaluation_for_tests,
)
from evaluation.schema import DatasetFamily, DatasetManifest, EvaluationSplit
from src import evaluation_ui
from src.evaluation_ui import (
    MAX_UPLOAD_BYTES,
    EvaluationUIError,
    evaluate_averitec_uploaded_files,
    evaluate_uploaded_files,
)


class FakeUpload:
    def __init__(self, name: str, contents: bytes, *, reported_size: int | None = None):
        self.name = name
        self._contents = contents
        self.size = len(contents) if reported_size is None else reported_size
        self.read_calls = 0

    def getvalue(self) -> bytes:
        self.read_calls += 1
        return self._contents


def _dataset_records() -> list[dict]:
    return [
        {
            "example_id": "synthetic-claim-1",
            "fixture_origin": "synthetic_test",
            "family": "averitec",
            "split": "test",
            "claim": "Synthetic fixture claim.",
            "domain": None,
            "verdict": "Not Enough Evidence",
            "original_label": "Not Enough Evidence",
            "sources": [],
            "evidence": [],
            "subclaims": [],
            "annotations": [],
        }
    ]


def _prediction_bundle(predictions: list[dict] | None = None) -> dict:
    return {
        "format_version": 1,
        "dataset": {
            "dataset_id": "synthetic-ui-fixture",
            "version": "synthetic-1",
            "family": "averitec",
            "split": "test",
        },
        "origin_declaration": "synthetic_test",
        "producer": {
            "name": "synthetic test fixture",
            "model_id": None,
            "model_revision": None,
            "seed": 41,
            "configuration": {"fixture": True},
        },
        "predictions": predictions
        if predictions is not None
        else [
            {
                "example_id": "synthetic-claim-1",
                "verdict": "Not Enough Evidence",
                "retrieved_evidence_ids": [],
                "gold_pair_nli_predictions": [],
                "retrieved_nli_predictions": [],
                "subclaim_attributions": [],
            }
        ],
    }


def _uploads(*, records=None, bundle=None):
    dataset_bytes = "".join(
        json.dumps(record) + "\n" for record in (_dataset_records() if records is None else records)
    ).encode("utf-8")
    prediction_bytes = json.dumps(
        _prediction_bundle() if bundle is None else bundle
    ).encode("utf-8")
    return (
        FakeUpload("fixture.jsonl", dataset_bytes),
        FakeUpload("fixture-predictions.json", prediction_bytes),
    )


def _manifest_kwargs(**overrides) -> dict:
    values = {
        "dataset_id": "synthetic-ui-fixture",
        "family": DatasetFamily.AVERITEC,
        "version": "synthetic-1",
        "license": "CC BY-NC 4.0",
        "citation": "Synthetic unit-test fixture; no external source.",
        "source_url": "https://example.org/synthetic-unit-test-fixture",
        "sha256": None,
        "split": EvaluationSplit.TEST,
    }
    values.update(overrides)
    return values


def _evaluate_fixture(dataset_upload=None, prediction_upload=None, **overrides):
    if dataset_upload is None or prediction_upload is None:
        dataset_upload, prediction_upload = _uploads()
    # Explicit test harness: synthetic bytes reach the real runner core only
    # through its isolated test-only entry point. Production UI has no such flag.
    from unittest.mock import patch

    with patch.object(evaluation_ui, "run_evaluation", run_synthetic_evaluation_for_tests):
        return evaluate_uploaded_files(
            dataset_upload,
            prediction_upload,
            **_manifest_kwargs(**overrides),
        )


def _make_synthetic_result():
    """Build an actual runner result from local synthetic bytes for AppTest."""
    with __import__("tempfile").TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        dataset_path = root / "fixture.jsonl"
        prediction_path = root / "fixture.json"
        dataset_path.write_bytes(_uploads()[0].getvalue())
        prediction_path.write_bytes(_uploads()[1].getvalue())
        manifest = DatasetManifest(
            dataset_id="synthetic-ui-fixture",
            family=DatasetFamily.AVERITEC,
            version="synthetic-1",
            license="CC BY-NC 4.0",
            citation="Synthetic unit-test fixture; no external source.",
            source_url="https://example.org/synthetic-unit-test-fixture",
        )
        return run_synthetic_evaluation_for_tests(
            dataset_path, manifest, prediction_path, split=EvaluationSplit.TEST
        )


def test_valid_uploads_run_real_runner_and_temp_files_are_removed(monkeypatch) -> None:
    actual_runner = run_synthetic_evaluation_for_tests
    staged_paths: list[Path] = []

    def inspect_staging(dataset_path, manifest, prediction_path, *, split):
        assert dataset_path.is_file()
        assert prediction_path.is_file()
        assert dataset_path.name == "dataset.jsonl"
        assert prediction_path.name == "predictions.json"
        assert manifest.dataset_id == "synthetic-ui-fixture"
        assert split == EvaluationSplit.TEST
        staged_paths.append(dataset_path.parent)
        return actual_runner(dataset_path, manifest, prediction_path, split=split)

    monkeypatch.setattr(evaluation_ui, "run_evaluation", inspect_staging)
    dataset_upload, prediction_upload = _uploads()
    result = evaluate_uploaded_files(
        dataset_upload, prediction_upload, **_manifest_kwargs()
    )

    assert result.dataset["family"] == "averitec"
    assert result.run["evaluation_origin_declaration"] == "synthetic_test"
    assert staged_paths and all(not path.exists() for path in staged_paths)


@pytest.mark.parametrize("extension", [".csv", ".ndjson"])
def test_csv_and_ndjson_dataset_uploads_are_supported(extension: str) -> None:
    if extension == ".csv":
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer,
            fieldnames=(
                "example_id", "family", "split", "claim", "domain", "verdict",
                "fixture_origin",
                "sources", "evidence", "original_label",
            ),
        )
        writer.writeheader()
        writer.writerow({
            "example_id": "synthetic-claim-1",
            "fixture_origin": "synthetic_test",
            "family": "averitec",
            "split": "test",
            "claim": "Synthetic fixture claim.",
            "domain": "",
            "verdict": "Not Enough Evidence",
            "sources": "[]",
            "evidence": "[]",
            "original_label": "Not Enough Evidence",
        })
        contents = buffer.getvalue().encode("utf-8")
    else:
        contents = _uploads()[0].getvalue()
    dataset_upload = FakeUpload(f"fixture{extension}", contents)
    result = _evaluate_fixture(dataset_upload, _uploads()[1])
    assert result.counts["selected_split_examples"] == 1


def test_temp_files_are_removed_when_runner_raises(monkeypatch) -> None:
    staged_paths: list[Path] = []

    def fail_after_staging(dataset_path, *_args, **_kwargs):
        assert dataset_path.is_file()
        staged_paths.append(dataset_path.parent)
        raise EvaluationRunError("synthetic runner failure")

    monkeypatch.setattr(evaluation_ui, "run_evaluation", fail_after_staging)
    with pytest.raises(EvaluationRunError, match="synthetic runner failure"):
        dataset_upload, prediction_upload = _uploads()
        evaluate_uploaded_files(
            dataset_upload, prediction_upload, **_manifest_kwargs()
        )
    assert staged_paths and all(not path.exists() for path in staged_paths)


def test_size_limit_is_checked_before_upload_contents_are_read() -> None:
    oversized_dataset = FakeUpload("too-large.jsonl", b"", reported_size=MAX_UPLOAD_BYTES + 1)
    valid_prediction = FakeUpload("predictions.json", b"{}")
    with pytest.raises(EvaluationUIError, match="50 MiB upload limit"):
        evaluate_uploaded_files(oversized_dataset, valid_prediction, **_manifest_kwargs())
    assert oversized_dataset.read_calls == 0
    assert valid_prediction.read_calls == 0

    valid_dataset = FakeUpload("fixture.jsonl", b"{}")
    oversized_prediction = FakeUpload("too-large.json", b"", reported_size=MAX_UPLOAD_BYTES + 1)
    with pytest.raises(EvaluationUIError, match="50 MiB upload limit"):
        evaluate_uploaded_files(valid_dataset, oversized_prediction, **_manifest_kwargs())
    assert valid_dataset.read_calls == 0
    assert oversized_prediction.read_calls == 0


@pytest.mark.parametrize(
    ("dataset_name", "prediction_name", "message"),
    [
        ("fixture.txt", "predictions.json", "dataset file must use"),
        ("fixture.csv", "predictions.jsonl", "prediction bundle file must use"),
    ],
)
def test_unsupported_extensions_are_rejected_before_reading(
    dataset_name: str, prediction_name: str, message: str
) -> None:
    dataset_upload = FakeUpload(dataset_name, b"unused")
    prediction_upload = FakeUpload(prediction_name, b"unused")
    with pytest.raises(EvaluationUIError, match=message):
        evaluate_uploaded_files(dataset_upload, prediction_upload, **_manifest_kwargs())
    assert dataset_upload.read_calls == 0
    assert prediction_upload.read_calls == 0


def test_invalid_manifest_is_rejected_before_upload_contents_are_read() -> None:
    dataset_upload, prediction_upload = _uploads()
    with pytest.raises(EvaluationUIError, match="manifest or selection is invalid"):
        evaluate_uploaded_files(
            dataset_upload,
            prediction_upload,
            **_manifest_kwargs(license="unknown license"),
        )
    assert dataset_upload.read_calls == 0
    assert prediction_upload.read_calls == 0


@pytest.mark.parametrize(
    ("dataset_bytes", "prediction_bytes", "message"),
    [
        (b"{ malformed\n", json.dumps(_prediction_bundle()).encode(), "invalid JSON"),
        (
            "".join(json.dumps(record) + "\n" for record in _dataset_records()).encode(),
            b"{ malformed",
            "Could not read prediction JSON",
        ),
    ],
)
def test_malformed_uploads_fail_and_cleanup_temp_directories(
    monkeypatch, dataset_bytes: bytes, prediction_bytes: bytes, message: str
) -> None:
    if prediction_bytes == b"{ malformed":
        # Keep this case focused on prediction parsing, rather than the earlier
        # production guard for a fixture-origin dataset.
        records = [json.loads(line) for line in dataset_bytes.decode().splitlines()]
        for record in records:
            record.pop("fixture_origin", None)
        dataset_bytes = "".join(json.dumps(record) + "\n" for record in records).encode()
    actual_runner = evaluation_ui.run_evaluation
    staged_paths: list[Path] = []

    def track_runner(dataset_path, *args, **kwargs):
        staged_paths.append(dataset_path.parent)
        return actual_runner(dataset_path, *args, **kwargs)

    monkeypatch.setattr(evaluation_ui, "run_evaluation", track_runner)
    dataset = FakeUpload("fixture.jsonl", dataset_bytes)
    predictions = FakeUpload("predictions.json", prediction_bytes)
    with pytest.raises(ValueError, match=message):
        evaluate_uploaded_files(dataset, predictions, **_manifest_kwargs())
    assert staged_paths and all(not path.exists() for path in staged_paths)


def test_alignment_error_exposes_counts_ids_and_input_coverage(tmp_path) -> None:
    dataset_upload, _ = _uploads()
    bundle = _prediction_bundle(
        predictions=[{
            "example_id": "unexpected-claim",
            "verdict": "Not Enough Evidence",
            "retrieved_evidence_ids": [],
            "gold_pair_nli_predictions": [],
            "retrieved_nli_predictions": [],
            "subclaim_attributions": [],
        }]
    )
    prediction_upload = FakeUpload("predictions.json", json.dumps(bundle).encode())
    with pytest.raises(PredictionAlignmentError) as caught:
        _evaluate_fixture(dataset_upload, prediction_upload)

    error = caught.value
    assert error.expected_ids == ("synthetic-claim-1",)
    assert error.expected_count == 1
    assert error.matched_ids == ()
    assert error.matched_count == 0
    assert error.missing_ids == ("synthetic-claim-1",)
    assert error.unexpected_ids == ("unexpected-claim",)
    assert error.coverage == 0.0


def test_normal_upload_path_rejects_synthetic_origin_bundle() -> None:
    records = _dataset_records()
    records[0].pop("fixture_origin")
    dataset_upload, prediction_upload = _uploads(records=records)
    with pytest.raises(EvaluationRunError, match="test-only evaluation path"):
        evaluate_uploaded_files(
            dataset_upload, prediction_upload, **_manifest_kwargs()
        )


def test_alignment_error_display_labels_file_coverage_separately() -> None:
    script = """
from evaluation.runner import PredictionAlignmentError
from src.evaluation_ui import render_prediction_alignment_error
render_prediction_alignment_error(PredictionAlignmentError(
    expected_ids=('expected-1', 'expected-2'),
    matched_ids=('expected-1',),
    missing_ids=('expected-2',),
    unexpected_ids=('extra-1',),
))
"""
    app = AppTest.from_string(script).run()
    rendered = _rendered_text(app)
    assert not app.exception
    assert "Prediction-file coverage" in rendered
    assert "50.0%" in rendered
    assert "Missing IDs" in rendered
    assert "Unexpected IDs" in rendered
    assert "No metrics were calculated" in rendered


def test_result_view_shows_all_metric_sections_undefined_values_and_download(monkeypatch) -> None:
    import streamlit as st

    downloads: list[dict] = []
    monkeypatch.setattr(
        st,
        "download_button",
        lambda label, **kwargs: downloads.append({"label": label, **kwargs}),
    )
    script = """
from src.evaluation_ui import render_evaluation_result
from tests.test_evaluation_ui import _make_synthetic_result
render_evaluation_result(_make_synthetic_result())
"""
    app = AppTest.from_string(script, default_timeout=20).run()
    rendered = _rendered_text(app)
    assert not app.exception
    for section in (
        "Retrieval",
        "Final verdict",
        "NLI classification",
        "Insufficient-evidence behavior",
        "Evidence attribution",
        "Unavailable",
        "denominator=0",
        "Prediction-file coverage",
        "1/1 (100.0%)",
        "Insufficient-evidence coverage",
        "not benchmark results",
        "Confusion matrix",
        "gold support",
        "Precision@K",
    ):
        assert section in rendered
    assert len(downloads) == 1
    assert downloads[0]["file_name"] == "ai-reality-check-evaluation-results.json"
    assert downloads[0]["mime"] == "application/json"
    exported = json.loads(downloads[0]["data"])
    assert exported["run"]["evaluation_origin_declaration"] == "synthetic_test"


def _rendered_text(app: AppTest) -> str:
    values = []
    for element_type in (
        "title", "header", "subheader", "markdown", "caption", "text", "info",
        "warning", "error", "metric", "code", "table",
    ):
        values.extend(str(element.value) for element in getattr(app, element_type))
    values.extend(str(element.label) for element in app.metric)
    values.extend(str(element.label) for element in app.expander)
    return "\n".join(values)


def test_uploaded_content_over_reported_size_is_rejected_after_read_guard() -> None:
    oversized_contents = FakeUpload(
        "fixture.jsonl", b"x" * (MAX_UPLOAD_BYTES + 1), reported_size=1
    )
    prediction_upload = FakeUpload("predictions.json", b"{}")
    with pytest.raises(EvaluationUIError, match="50 MiB upload limit"):
        evaluate_uploaded_files(oversized_contents, prediction_upload, **_manifest_kwargs())
    assert oversized_contents.read_calls == 1
    assert prediction_upload.read_calls == 0


def _averitec_raw_record(claim: str, label: str) -> dict:
    return {
        "claim": claim,
        "label": label,
        "justification": "Synthetic UI integration fixture only.",
        "questions": [{
            "question": "Synthetic question?",
            "answers": [{
                "answer": "Synthetic answer.",
                "answer_type": "Abstractive",
                "source_url": "https://example.org/synthetic-source",
            }],
        }],
    }


def _averitec_uploads(train_rows=None, dev_rows=None):
    train_rows = train_rows if train_rows is not None else [
        _averitec_raw_record("Synthetic supported claim.", "Supported")
    ]
    dev_rows = dev_rows if dev_rows is not None else [
        _averitec_raw_record("Synthetic development claim.", "Refuted")
    ]
    return (
        FakeUpload("train.json", json.dumps(train_rows).encode()),
        FakeUpload("dev.json", json.dumps(dev_rows).encode()),
    )


def _averitec_version(train_upload=None, dev_upload=None):
    train_upload, dev_upload = train_upload or _averitec_uploads()[0], dev_upload or _averitec_uploads()[1]
    train_hash = hashlib.sha256(train_upload.getvalue()).hexdigest()[:12]
    dev_hash = hashlib.sha256(dev_upload.getvalue()).hexdigest()[:12]
    return f"local-{train_hash}-{dev_hash}"


def _averitec_bundle(dataset_id="synthetic-averitec-ui", version=None, split="train"):
    version = version or _averitec_version()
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
            "name": "synthetic UI test fixture",
            "model_id": None,
            "model_revision": None,
            "seed": None,
            "configuration": {"fixture_only": True, "model_inference_performed": False},
        },
        "predictions": [{
            "example_id": "averitec-train-000001",
            "verdict": "Supported",
            "retrieved_evidence_ids": [],
            "gold_pair_nli_predictions": [],
            "retrieved_nli_predictions": [],
            "subclaim_attributions": [],
        }],
    }


def _averitec_ui_kwargs(**overrides):
    values = {
        "dataset_id": "synthetic-averitec-ui",
        "version": _averitec_version(),
        "license": "CC BY-NC 4.0",
        "citation": "Synthetic UI test fixture; no external dataset.",
        "source_url": "https://example.org/synthetic-averitec-ui",
        "sha256": None,
        "split": EvaluationSplit.TRAIN,
    }
    values.update(overrides)
    return values


def test_averitec_upload_flow_scores_classification_only_and_cleans_temp_files(monkeypatch):
    train_upload, dev_upload = _averitec_uploads()
    bundle = _averitec_bundle()
    prediction_upload = FakeUpload("predictions.json", json.dumps(bundle).encode())
    actual_runner = run_synthetic_averitec_classification_for_tests
    staged_paths = []

    def inspect_staging(train_path, dev_path, manifest, prediction_path, *, split):
        assert train_path.name == "train.json" and train_path.is_file()
        assert dev_path.name == "dev.json" and dev_path.is_file()
        assert prediction_path.is_file()
        assert manifest.dataset_id == "synthetic-averitec-ui"
        staged_paths.extend((train_path.parent, dev_path.parent))
        return actual_runner(train_path, dev_path, manifest, prediction_path, split=split)

    monkeypatch.setattr(evaluation_ui, "run_averitec_classification", inspect_staging)
    result = evaluate_averitec_uploaded_files(
        train_upload,
        dev_upload,
        prediction_upload,
        **_averitec_ui_kwargs(),
    )
    assert result.final_verdict.accuracy.value == 1.0
    assert result.run["official_partition"] == "train"
    assert all(not path.exists() for path in staged_paths)


def test_averitec_synthetic_upload_is_rejected_before_metrics_and_cleans_temp_files(
    monkeypatch,
):
    import evaluation.averitec as averitec_module

    actual_runner = evaluation_ui.run_averitec_classification
    staged_directories = []

    def inspect_and_run(train_path, dev_path, manifest, prediction_path, *, split):
        assert train_path.is_file() and dev_path.is_file() and prediction_path.is_file()
        staged_directories.append(train_path.parent)
        return actual_runner(
            train_path, dev_path, manifest, prediction_path, split=split
        )

    metric_calls = []

    def unexpected_metric_call(*_args, **_kwargs):
        metric_calls.append(True)
        raise AssertionError("classification metrics must not run for synthetic bundles")

    monkeypatch.setattr(evaluation_ui, "run_averitec_classification", inspect_and_run)
    monkeypatch.setattr(averitec_module, "classification_metrics", unexpected_metric_call)
    train, dev = _averitec_uploads()
    predictions = FakeUpload("predictions.json", json.dumps(_averitec_bundle()).encode())

    with pytest.raises(EvaluationRunError, match="Synthetic-origin AVeriTeC bundles"):
        evaluate_averitec_uploaded_files(
            train, dev, predictions, **_averitec_ui_kwargs()
        )

    assert metric_calls == []
    assert staged_directories and all(not path.exists() for path in staged_directories)


def test_averitec_upload_size_is_checked_for_every_file_before_any_read():
    train, dev = _averitec_uploads()
    too_large_dev = FakeUpload("dev.json", b"", reported_size=MAX_UPLOAD_BYTES + 1)
    predictions = FakeUpload("predictions.json", b"{}")
    with pytest.raises(EvaluationUIError, match="50 MiB upload limit"):
        evaluate_averitec_uploaded_files(
            train, too_large_dev, predictions, **_averitec_ui_kwargs()
        )
    assert train.read_calls == dev.read_calls == too_large_dev.read_calls == predictions.read_calls == 0


def test_averitec_upload_rejects_misnamed_partitions_and_malformed_json():
    train, dev = _averitec_uploads()
    with pytest.raises(EvaluationUIError, match="named train.json"):
        evaluate_averitec_uploaded_files(
            FakeUpload("dev.json", train._contents), dev, FakeUpload("predictions.json", b"{}"),
            **_averitec_ui_kwargs(),
        )
    with pytest.raises(ValueError, match="Could not parse AVeriTeC train JSON"):
        evaluate_averitec_uploaded_files(
            FakeUpload("train.json", b"not json"), dev,
            FakeUpload("predictions.json", json.dumps(_averitec_bundle()).encode()),
            **_averitec_ui_kwargs(),
        )


def test_averitec_temp_files_are_removed_when_classification_runner_fails(monkeypatch):
    staged_directories = []

    def fail_after_staging(train_path, dev_path, _manifest, _predictions_path, **_kwargs):
        assert train_path.is_file() and dev_path.is_file()
        staged_directories.append(train_path.parent)
        raise EvaluationRunError("synthetic AVeriTeC runner failure")

    monkeypatch.setattr(evaluation_ui, "run_averitec_classification", fail_after_staging)
    train, dev = _averitec_uploads()
    with pytest.raises(EvaluationRunError, match="synthetic AVeriTeC runner failure"):
        evaluate_averitec_uploaded_files(
            train,
            dev,
            FakeUpload("predictions.json", json.dumps(_averitec_bundle()).encode()),
            **_averitec_ui_kwargs(),
        )
    assert staged_directories and all(not path.exists() for path in staged_directories)


def test_averitec_page_displays_classification_only_and_unavailable_groups(monkeypatch):
    import streamlit as st

    downloads = []
    monkeypatch.setattr(st, "download_button", lambda label, **kwargs: downloads.append(kwargs))
    script = """
from types import SimpleNamespace
from evaluation.metrics import classification_metrics
from evaluation.schema import FinalVerdict
from src.evaluation_ui import render_averitec_result
metrics = classification_metrics(
    [FinalVerdict.SUPPORTED], [FinalVerdict.SUPPORTED], labels=tuple(FinalVerdict)
)
unavailable = {name: {"status": "unavailable", "reason": "Synthetic fixture has no such annotation."}
    for name in ("retrieval", "gold_pair_nli", "retrieved_nli", "insufficient_evidence", "evidence_attribution")}
result = SimpleNamespace(
    run={"evaluation_origin_declaration": "synthetic_test", "official_partition": "train", "split": "train", "conversion_version": "1.0.0"},
    dataset={"official_partition": "train"},
    counts={"included_examples": 1, "quarantined_empty_claims": 0, "prediction_ids_matched": 1},
    final_verdict=metrics,
    unavailable_metrics=unavailable,
    to_json=lambda: "{\\"origin\\":\\"synthetic_test\\"}\\n",
)
render_averitec_result(result)
"""
    app = AppTest.from_string(script).run()
    rendered = _rendered_text(app)
    assert not app.exception
    assert "classification-only" in rendered.lower()
    assert "unavailable" in rendered.lower()
    assert "not benchmark results" in rendered.lower()
    assert len(downloads) == 1
    assert downloads[0]["file_name"] == "ai-reality-check-averitec-classification-results.json"


def _submit_averitec_evaluation_form(monkeypatch, *, version_override=None):
    """Submit the actual AVeriTeC Streamlit form with isolated synthetic inputs."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    calls = []

    def isolated_runner(train_path, dev_path, manifest, prediction_path, *, split):
        calls.append((train_path, dev_path, manifest, prediction_path, split))
        return run_synthetic_averitec_classification_for_tests(
            train_path, dev_path, manifest, prediction_path, split=split
        )

    monkeypatch.setattr(evaluation_ui, "run_averitec_classification", isolated_runner)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()
    app.radio[0].set_value("Evaluation")
    app.run()

    train_upload, dev_upload = _averitec_uploads()
    prediction_upload = FakeUpload(
        "predictions.json", json.dumps(_averitec_bundle()).encode()
    )
    app.file_uploader[0].set_value(
        (train_upload.name, train_upload.getvalue(), "application/json")
    )
    app.file_uploader[1].set_value(
        (dev_upload.name, dev_upload.getvalue(), "application/json")
    )
    app.file_uploader[2].set_value(
        (prediction_upload.name, prediction_upload.getvalue(), "application/json")
    )
    version = _averitec_version(train_upload, dev_upload)
    app.text_input[0].set_value("synthetic-averitec-ui")
    app.text_input[1].set_value(version_override or version)
    app.text_input[2].set_value("CC BY-NC 4.0")
    app.text_input[3].set_value("Synthetic UI test fixture; no external dataset.")
    app.text_input[4].set_value("https://example.org/synthetic-averitec-ui")
    app.text_input[5].set_value("")
    app.button[0].click()
    app.run()
    return app, calls


def test_averitec_streamlit_form_submission_reaches_handler_and_renders_success(monkeypatch):
    app, calls = _submit_averitec_evaluation_form(monkeypatch)

    assert not app.exception
    assert len(calls) == 1
    assert calls[0][2].dataset_id == "synthetic-averitec-ui"
    assert "AVeriTeC classification-only results" in _rendered_text(app)
    assert not app.error


def test_averitec_streamlit_form_renders_expected_handler_error(monkeypatch):
    app, calls = _submit_averitec_evaluation_form(
        monkeypatch, version_override="synthetic-wrong-version"
    )

    assert not app.exception
    assert len(calls) == 1
    assert any(
        "Dataset version does not match" in element.value for element in app.error
    )
    assert not any(
        "AVeriTeC classification-only results" in element.value
        for element in app.subheader
    )
