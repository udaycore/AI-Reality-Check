"""Tests for the versioned local prediction bundle parser."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from evaluation.predictions import PredictionBundleError, load_prediction_bundle


def _payload() -> dict:
    return {
        "format_version": 1,
        "dataset": {
            "dataset_id": "synthetic-av-test",
            "version": "fixture-1",
            "family": "averitec",
            "split": "test",
        },
        "origin_declaration": "synthetic_test",
        "producer": {
            "name": "unit-test fixture",
            "model_id": None,
            "model_revision": None,
            "seed": 23,
            "configuration": {"note": "synthetic only"},
        },
        "predictions": [
            {
                "example_id": "claim-1",
                "verdict": "Supported",
                "retrieved_evidence_ids": ["ev-1", "ev-unannotated"],
                "gold_pair_nli_predictions": [
                    {"evidence_id": "ev-1", "label": "entailment"}
                ],
                "retrieved_nli_predictions": [
                    {"evidence_id": "ev-1", "label": "entailment"},
                    {"evidence_id": "ev-unannotated", "label": None},
                ],
                "subclaim_attributions": [],
            }
        ],
    }


def _write(tmp_path, payload: dict) -> object:
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loads_valid_bundle_and_hashes_original_bytes(tmp_path) -> None:
    path = _write(tmp_path, _payload())
    bundle = load_prediction_bundle(path)
    assert bundle.dataset_id == "synthetic-av-test"
    assert bundle.family.value == "averitec"
    assert bundle.predictions[0].retrieved_nli_predictions[1].label is None
    assert len(bundle.sha256) == 64


@pytest.mark.parametrize("bad_version", [True, 1.0, "1", 3, None])
def test_rejects_non_integer_or_unsupported_version(tmp_path, bad_version) -> None:
    payload = _payload()
    payload["format_version"] = bad_version
    with pytest.raises(PredictionBundleError, match="format_version"):
        load_prediction_bundle(_write(tmp_path, payload))


def test_rejects_malformed_json_and_nonstandard_numbers(tmp_path) -> None:
    path = tmp_path / "predictions.json"
    path.write_text('{"format_version": NaN}', encoding="utf-8")
    with pytest.raises(PredictionBundleError, match="Non-standard JSON"):
        load_prediction_bundle(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(PredictionBundleError, match="Could not read prediction JSON"):
        load_prediction_bundle(path)

    path.write_text(json.dumps(_payload()).replace('"seed": 23', '"seed": 1e999'), encoding="utf-8")
    with pytest.raises(PredictionBundleError, match="non-finite number"):
        load_prediction_bundle(path)


def test_loads_snapshot_bound_v2_with_explicit_schema_and_identity(tmp_path) -> None:
    payload = _payload()
    payload["format_version"] = 2
    payload["prediction_schema_version"] = 1
    payload["snapshot"] = {
        "snapshot_id": "sha256-" + "a" * 64,
        "manifest_sha256": "b" * 64,
    }
    path = _write(tmp_path, payload)

    bundle = load_prediction_bundle(path)

    assert bundle.format_version == 2
    assert bundle.prediction_schema_version == 1
    assert bundle.snapshot_id == "sha256-" + "a" * 64
    assert bundle.snapshot_manifest_sha256 == "b" * 64


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload.pop("snapshot"), "missing required fields"),
        (lambda payload: payload["snapshot"].update(snapshot_id="bad"), "snapshot_id"),
        (lambda payload: payload["snapshot"].update(manifest_sha256="bad"), "manifest_sha256"),
        (lambda payload: payload.update(prediction_schema_version=2), "prediction_schema_version"),
    ],
)
def test_rejects_invalid_snapshot_bound_v2_identity(tmp_path, mutate, message) -> None:
    payload = _payload()
    payload["format_version"] = 2
    payload["prediction_schema_version"] = 1
    payload["snapshot"] = {
        "snapshot_id": "sha256-" + "a" * 64,
        "manifest_sha256": "b" * 64,
    }
    mutate(payload)
    with pytest.raises(PredictionBundleError, match=message):
        load_prediction_bundle(_write(tmp_path, payload))


@pytest.mark.parametrize(
    "raw_json",
    [
        '{"format_version": 1, "format_version": 1}',
        '{"dataset": {"version": "one", "version": "two"}}',
        '{"producer": {"configuration": {"seed": 1, "seed": 2}}}',
    ],
    ids=["top-level-key", "nested-dataset-key", "deep-nested-key"],
)
def test_rejects_duplicate_json_object_keys_at_any_depth(tmp_path, raw_json: str) -> None:
    path = tmp_path / "duplicate-key-predictions.json"
    path.write_text(raw_json, encoding="utf-8")
    with pytest.raises(PredictionBundleError, match="Duplicate JSON object key"):
        load_prediction_bundle(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p["predictions"].append(deepcopy(p["predictions"][0])), "duplicate example_id"),
        (lambda p: p["predictions"][0]["retrieved_evidence_ids"].append("ev-1"), "duplicate IDs"),
        (
            lambda p: p["predictions"][0]["gold_pair_nli_predictions"].append(
                {"evidence_id": "ev-1", "label": "neutral"}
            ),
            "duplicate evidence ID",
        ),
        (
            lambda p: p["predictions"][0]["retrieved_nli_predictions"].append(
                {"evidence_id": "not-retrieved", "label": "neutral"}
            ),
            "not present in retrieved_evidence_ids",
        ),
        (
            lambda p: p["predictions"][0].update(verdict="maybe"),
            r"predictions\[0\].verdict",
        ),
        (
            lambda p: p["predictions"][0].update(retrieved_evidence_ids="ev-1"),
            "JSON array",
        ),
        (
            lambda p: p["predictions"][0].update(unexpected="extra"),
            "unsupported fields",
        ),
        (
            lambda p: p.update(origin_declaration="benchmark"),
            "origin_declaration",
        ),
        (
            lambda p: p["predictions"][0].update(
                subclaim_attributions=[{"subclaim_id": "s1", "evidence_id": "e1"}] * 2
            ),
            "duplicate attribution pairs",
        ),
    ],
)
def test_rejects_invalid_bundle_records(tmp_path, mutate, message) -> None:
    payload = _payload()
    mutate(payload)
    with pytest.raises(PredictionBundleError, match=message):
        load_prediction_bundle(_write(tmp_path, payload))


def test_rejects_missing_required_fields_and_invalid_seed(tmp_path) -> None:
    payload = _payload()
    del payload["predictions"][0]["verdict"]
    with pytest.raises(PredictionBundleError, match="missing required fields"):
        load_prediction_bundle(_write(tmp_path, payload))

    payload = _payload()
    payload["producer"]["seed"] = True
    with pytest.raises(PredictionBundleError, match="seed must be an integer"):
        load_prediction_bundle(_write(tmp_path, payload))


def test_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(PredictionBundleError, match="not found"):
        load_prediction_bundle(tmp_path / "absent.json")
