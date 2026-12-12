"""Synthetic-only tests for the protected final-test workflow."""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import hashlib
import json
import inspect
from threading import Event

import pytest

import evaluation.runner as runner
import evaluation.final_test as final_test
from evaluation.final_test import (
    FINAL_TEST_EVALUATION_ENABLED,
    FinalTestAuthorization,
    FinalTestError,
    _run_final_test,
    create_final_test_authorization,
    run_final_test_evaluation,
    write_final_test_authorization,
)
from evaluation.run_ledger import (
    RunLedgerError,
    consume_authorization,
    initialize_ledger,
    verify_ledger,
)
from evaluation.runner import EvaluationRunError, MetricConfig, _synthetic_test_context
from evaluation.schema import DatasetFamily, DatasetManifest, EvaluationSplit
from evaluation.snapshots import create_snapshot
from evaluation.splits import SplitConfiguration, assign_reproducible_splits
from evaluation.testing import (
    create_synthetic_final_test_authorization_for_tests,
    run_synthetic_final_test_for_tests,
    run_synthetic_snapshot_evaluation_for_tests,
)
from evaluation.data_loader import load_evaluation_dataset


_REVISION = "a" * 40
_METRIC_CONFIG = MetricConfig(precision_k=3, recall_k=3, mrr_k=5)


def _bundle_payload(manifest, snapshot, split, examples):
    return {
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
            "split": split.value,
        },
        "origin_declaration": "synthetic_test",
        "producer": {
            "name": "synthetic producer",
            "model_id": "fixture/model",
            "model_revision": _REVISION,
            "seed": 19,
            "configuration": {
                "test_fixture": True,
                "inference_parameters": {"temperature": 0},
                "software_versions": {"python": "3.12.10", "test-fixture-runtime": "synthetic"},
            },
        },
        "predictions": [
            {
                "example_id": item["example_id"],
                "verdict": item["verdict"],
                "retrieved_evidence_ids": [ev["evidence_id"] for ev in item["evidence"]],
                "gold_pair_nli_predictions": [
                    {"evidence_id": ev["evidence_id"], "label": ev["nli_label"]}
                    for ev in item["evidence"]
                ],
                "retrieved_nli_predictions": [
                    {"evidence_id": ev["evidence_id"], "label": ev["nli_label"]}
                    for ev in item["evidence"]
                ],
                "subclaim_attributions": [],
            }
            for item in examples
        ],
    }


def _fixture(tmp_path):
    manifest = DatasetManifest(
        dataset_id="synthetic-final-test-fixture",
        family=DatasetFamily.AI_SPECIFIC,
        version="fixture-v1",
        license="Synthetic fixture only",
        citation="No real dataset or source.",
        source_url="https://example.org/synthetic-final-test",
        eligibility_status="pending",
    )
    rows = []
    claim_texts = (
        "A synthetic fixture describes an orbital greenhouse producing luminous moss.",
        "This test-only record concerns a ceramic library organized by tidal calendars.",
        "A fictional claim examines acoustic mapping of drifting mineral sculptures.",
        "Synthetic example four discusses reversible ink used in underwater observatories.",
        "This isolated fixture refers to a wind-powered archive beneath a glass desert.",
        "A made-up statement considers magnetic gardens on a slowly rotating moon.",
        "Synthetic record seven describes translating whale-shaped cloud formations.",
        "This invented fixture concerns a clockwork bridge crossing a violet canyon.",
        "A test-only claim explores paper kites that measure imaginary auroras.",
    )
    evidence_texts = (
        "In a wholly fictional note, the orbital greenhouse cultivar is described as glowing after dusk.",
        "The imaginary library catalog associates each ceramic volume with a lunar tide table.",
        "A made-up acoustic survey maps three mineral statues across a fog-covered valley.",
        "This invented passage says the observatory ink can be reversed with a warm salt solution.",
        "A synthetic archive report places its glass-roofed rooms below a painted sand plain.",
        "The fictional gardening manual describes iron filings arranged around moonlit seedlings.",
        "An imaginary weather log translates cetacean silhouettes into measurements of cloud height.",
        "This fabricated engineering memo specifies wooden gears for a bridge over purple stone.",
        "A pretend aurora notebook records wind speed using handmade paper gliders.",
    )
    for index, claim_text in enumerate(claim_texts, start=1):
        token = f"fixture-token-{index}"
        rows.append({
            "example_id": f"fixture-{index}",
            "family": "ai_specific",
            "split": "train",
            "claim": claim_text,
            "domain": "generative_ai",
            "verdict": "Supported",
            "fixture_origin": "synthetic_test",
            "sources": [{
                "source_id": f"source-{index}",
                "source_name": "Synthetic fixture source",
                "url": f"https://example.org/synthetic-source-{index}",
                "license": "Synthetic fixture only",
                "document_id": f"document-{index}",
                "eligibility_status": "pending",
                "metadata": {"fixture_origin": "synthetic_test"},
            }],
            "evidence": [{
                "evidence_id": f"evidence-{index}",
                "text": evidence_texts[index - 1],
                "source_id": f"source-{index}",
                "relevant_to_claim": True,
                "nli_label": "entailment",
            }],
            "subclaims": [],
            "annotations": [],
        })
    source_path = tmp_path / "source.jsonl"
    source_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    loaded = load_evaluation_dataset(source_path, manifest)
    config = SplitConfiguration(seed=23, train_fraction=1 / 3, validation_fraction=1 / 3, test_fraction=1 / 3)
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
    for row in rows:
        row["split"] = assignments[row["example_id"]]
    source_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    snapshot_dir = tmp_path / "snapshot"
    snapshot = create_snapshot(snapshot_dir, {"records.jsonl": source_path}, manifest, split_configuration=config)

    split_rows = {
        split: [row for row in rows if row["split"] == split.value]
        for split in (EvaluationSplit.VALIDATION, EvaluationSplit.TEST)
    }
    paths = {}
    for split, selected in split_rows.items():
        path = tmp_path / f"{split.value}-predictions.json"
        path.write_text(json.dumps(_bundle_payload(manifest, snapshot, split, selected), sort_keys=True), encoding="utf-8")
        paths[split] = path
    validation_result = run_synthetic_snapshot_evaluation_for_tests(
        snapshot_dir,
        paths[EvaluationSplit.VALIDATION],
        split=EvaluationSplit.VALIDATION,
        metric_config=_METRIC_CONFIG,
    )
    validation_path = tmp_path / "validation-result.json"
    validation_path.write_text(validation_result.to_json(), encoding="utf-8")
    authorization = create_synthetic_final_test_authorization_for_tests(
        snapshot_dir,
        paths[EvaluationSplit.TEST],
        validation_path,
        approved_by="synthetic test owner",
        purpose="Exercise test-only final-test flow.",
        approval_reason="Synthetic fixture test only.",
        validation_selection_rationale="The synthetic validation fixture was used to select this fixture configuration.",
        metric_config=_METRIC_CONFIG,
    )
    authorization_path = tmp_path / "authorization.json"
    write_final_test_authorization(authorization, authorization_path)
    return snapshot_dir, paths[EvaluationSplit.TEST], validation_path, authorization_path, tmp_path


def _run_fixture(tmp_path, **kwargs):
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    return run_synthetic_final_test_for_tests(
        snapshot_dir,
        predictions,
        authorization,
        validation,
        metric_config=kwargs.get("metric_config", _METRIC_CONFIG),
        ledger_path=root / "ledger.sqlite3",
        ledger_head_path=root / "ledger-head.json",
    )


def test_production_final_test_remains_disabled_until_governance_gate_is_enabled(tmp_path) -> None:
    assert FINAL_TEST_EVALUATION_ENABLED is False
    assert "ledger_path" not in inspect.signature(run_final_test_evaluation).parameters
    assert "ledger_head_path" not in inspect.signature(run_final_test_evaluation).parameters
    with pytest.raises(FinalTestError, match="remains disabled"):
        run_final_test_evaluation(
            tmp_path / "no-snapshot", tmp_path / "no-predictions",
            tmp_path / "no-auth", tmp_path / "no-validation",
        )
    with pytest.raises(FinalTestError, match="remains disabled"):
        _run_final_test(
            tmp_path / "no-snapshot", tmp_path / "no-predictions",
            tmp_path / "no-auth", tmp_path / "no-validation",
        )
    with pytest.raises(TypeError, match="ledger_path"):
        _run_final_test(
            tmp_path / "no-snapshot", tmp_path / "no-predictions",
            tmp_path / "no-auth", tmp_path / "no-validation",
            ledger_path=tmp_path / "fresh-ledger.sqlite3",
            ledger_head_path=tmp_path / "fresh-ledger-head.json",
        )
    assert not (tmp_path / "fresh-ledger.sqlite3").exists()


def test_synthetic_final_test_runs_and_records_provenance_and_ledger(tmp_path) -> None:
    result = _run_fixture(tmp_path)
    final_auth = result.run["final_test_authorization"]
    assert final_auth["single_use"] is True
    assert final_auth["purpose"] == "Exercise test-only final-test flow."
    assert final_auth["authorization_sha256"]
    assert final_auth["validation_result_sha256"]
    assert final_auth["validation_result_provenance"] == "schema_validated_owner_attestation"
    assert final_auth["validation_result_attested_by"]
    assert final_auth["validation_result_attestation"]
    assert verify_ledger(tmp_path / "ledger.sqlite3", tmp_path / "ledger-head.json")["event_count"] == 2
    import sqlite3
    with sqlite3.connect(tmp_path / "ledger.sqlite3") as connection:
        payload = json.loads(connection.execute(
            "SELECT payload_json FROM events WHERE event_type='consumed'"
        ).fetchone()[0])
    assert payload["provenance"]["snapshot_id"] == result.run["snapshot"]["snapshot_id"]
    assert payload["provenance"]["prediction_sha256"] == result.predictions["sha256"]
    assert payload["provenance"]["purpose"] == final_auth["purpose"]
    assert final_test._effective_final_test_ledger_paths() == (
        final_test.DEFAULT_FINAL_TEST_LEDGER,
        final_test.DEFAULT_FINAL_TEST_LEDGER_HEAD,
    )


def test_synthetic_ledger_override_is_thread_local_and_does_not_redirect_production(
    tmp_path, monkeypatch
) -> None:
    production_database = tmp_path / "production" / "ledger.sqlite3"
    production_head = tmp_path / "production" / "ledger-head.json"
    synthetic_database = tmp_path / "synthetic" / "ledger.sqlite3"
    synthetic_head = tmp_path / "synthetic" / "ledger-head.json"
    monkeypatch.setattr(final_test, "DEFAULT_FINAL_TEST_LEDGER", production_database)
    monkeypatch.setattr(final_test, "DEFAULT_FINAL_TEST_LEDGER_HEAD", production_head)
    synthetic_scope_active = Event()
    release_synthetic_scope = Event()

    def synthetic_helper_thread():
        with _synthetic_test_context():
            with final_test._synthetic_ledger_override(synthetic_database, synthetic_head):
                paths = final_test._effective_final_test_ledger_paths()
                initialize_ledger(*paths)
                consume_authorization(
                    *paths, authorization_id="synthetic-auth", run_id="synthetic-run"
                )
                synthetic_scope_active.set()
                if not release_synthetic_scope.wait(timeout=10):
                    raise AssertionError("Timed out waiting for the production-path check.")
                return final_test._effective_final_test_ledger_paths()

    def concurrent_production_attempt():
        if not synthetic_scope_active.wait(timeout=10):
            raise AssertionError("Synthetic test scope did not become active.")
        paths = final_test._effective_final_test_ledger_paths()
        initialize_ledger(*paths)
        consume_authorization(*paths, authorization_id="production-auth", run_id="production-run")
        return paths

    with ThreadPoolExecutor(max_workers=2) as pool:
        synthetic_future = pool.submit(synthetic_helper_thread)
        production_future = pool.submit(concurrent_production_attempt)
        try:
            assert production_future.result(timeout=15) == (production_database, production_head)
        finally:
            release_synthetic_scope.set()
        assert synthetic_future.result(timeout=15) == (synthetic_database, synthetic_head)

    assert verify_ledger(production_database, production_head)["event_count"] == 1
    assert verify_ledger(synthetic_database, synthetic_head)["event_count"] == 1
    assert final_test._effective_final_test_ledger_paths() == (
        production_database,
        production_head,
    )


def test_mismatched_metric_configuration_does_not_consume_authorization(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    with pytest.raises(FinalTestError, match="Metric configuration differs"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=MetricConfig(precision_k=1, recall_k=1, mrr_k=1),
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    assert not (root / "ledger.sqlite3").exists()


def test_changed_prediction_bytes_do_not_consume_authorization(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    payload["predictions"][0]["verdict"] = "Refuted"
    predictions.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="Prediction bytes differ"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    assert not (root / "ledger.sqlite3").exists()


def test_expired_authorization_does_not_consume(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization_path, root = _fixture(tmp_path)
    auth = FinalTestAuthorization.from_path(authorization_path)
    expired = replace(
        auth,
        issued_at_utc="2020-01-01T00:00:00Z",
        expires_at_utc="2020-01-02T00:00:00Z",
    )
    expired_path = root / "expired-auth.json"
    write_final_test_authorization(expired, expired_path)
    with pytest.raises(FinalTestError, match="expired"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, expired_path, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    assert not (root / "ledger.sqlite3").exists()


def test_authorization_is_single_use_even_after_success(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    kwargs = {
        "metric_config": _METRIC_CONFIG,
        "ledger_path": root / "ledger.sqlite3",
        "ledger_head_path": root / "ledger-head.json",
    }
    run_synthetic_final_test_for_tests(snapshot_dir, predictions, authorization, validation, **kwargs)
    with pytest.raises(RunLedgerError, match="already been consumed"):
        run_synthetic_final_test_for_tests(snapshot_dir, predictions, authorization, validation, **kwargs)
    assert verify_ledger(kwargs["ledger_path"], kwargs["ledger_head_path"])["event_count"] == 2


def test_scoring_failure_consumes_authorization_and_records_failure(tmp_path, monkeypatch) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    def fail_metric(*_args, **_kwargs):
        raise RuntimeError("synthetic scoring failure")
    monkeypatch.setattr(runner, "retrieval_metrics", fail_metric)
    with pytest.raises(RuntimeError, match="synthetic scoring failure"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    report = verify_ledger(root / "ledger.sqlite3", root / "ledger-head.json")
    assert report["event_count"] == 2


def test_scoring_interruption_consumes_authorization_and_records_interruption(tmp_path, monkeypatch) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)

    def interrupt_metric(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "retrieval_metrics", interrupt_metric)
    with pytest.raises(KeyboardInterrupt):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    report = verify_ledger(root / "ledger.sqlite3", root / "ledger-head.json")
    assert report["event_count"] == 2
    import sqlite3
    with sqlite3.connect(root / "ledger.sqlite3") as connection:
        assert connection.execute(
            "SELECT event_type FROM events ORDER BY sequence"
        ).fetchall() == [("consumed",), ("interrupted",)]


def test_production_authorization_rejects_synthetic_fixtures(tmp_path) -> None:
    snapshot_dir, predictions, validation, _authorization, _root = _fixture(tmp_path)
    with pytest.raises(FinalTestError, match="rejects synthetic-origin"):
        create_final_test_authorization(
            snapshot_dir, predictions, validation,
            approved_by="owner", purpose="test", approval_reason="test",
            validation_selection_rationale="Synthetic only.",
            validation_result_attested_by="synthetic reviewer",
            validation_result_attestation="This synthetic validation reference is only used to test the rejection path.",
            metric_config=_METRIC_CONFIG,
            operational_governance_verified=True,
            source_permissions_verified=True,
            governance_review_reference="synthetic reference",
        )


def test_wrong_snapshot_binding_does_not_consume_authorization(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization_path, root = _fixture(tmp_path)
    authorization = FinalTestAuthorization.from_path(authorization_path)
    tampered = replace(authorization, snapshot_id="sha256-" + "f" * 64)
    tampered_path = root / "wrong-snapshot-auth.json"
    write_final_test_authorization(tampered, tampered_path)
    with pytest.raises(FinalTestError, match="does not match the frozen snapshot"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, tampered_path, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    assert not (root / "ledger.sqlite3").exists()


def test_modified_validation_result_does_not_consume_authorization(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    validation.write_bytes(validation.read_bytes() + b" ")
    with pytest.raises(FinalTestError, match="Validation selection reference differs"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    assert not (root / "ledger.sqlite3").exists()


def test_minimal_validation_json_with_empty_predictions_and_no_metrics_is_rejected(tmp_path) -> None:
    snapshot_dir, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(validation.read_text(encoding="utf-8"))
    minimal = {
        "result_schema_version": 1,
        "run": {
            "run_id": payload["run"]["run_id"],
            "timestamp_utc": payload["run"]["timestamp_utc"],
            "split": "validation",
            "metric_configuration": {
                "precision_k": 3, "recall_k": 3, "mrr_k": 5,
            },
            "snapshot": payload["run"]["snapshot"],
            "producer": payload["run"]["producer"],
        },
        "dataset": {
            "family": "ai_specific",
            "dataset_id": payload["dataset"]["dataset_id"],
            "version": payload["dataset"]["version"],
        },
        "predictions": {},
        "counts": {},
        # Deliberately omit metrics to reproduce the reviewer's minimal forged result.
    }
    validation.write_text(json.dumps(minimal), encoding="utf-8")
    with pytest.raises(FinalTestError, match="complete evaluation-result schema"):
        create_synthetic_final_test_authorization_for_tests(
            snapshot_dir, predictions, validation,
            approved_by="synthetic test owner",
            purpose="Reject incomplete validation JSON.",
            approval_reason="Synthetic validation-schema regression test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )


def test_empty_validation_metric_groups_are_rejected(tmp_path) -> None:
    snapshot_dir, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["metrics"] = {}
    validation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="metrics is missing required fields"):
        create_synthetic_final_test_authorization_for_tests(
            snapshot_dir, predictions, validation,
            approved_by="synthetic test owner",
            purpose="Reject empty validation metrics.",
            approval_reason="Synthetic validation-schema regression test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )


def test_validation_result_requires_prediction_schema_and_consistent_metric_counts(tmp_path) -> None:
    snapshot_dir, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["predictions"].pop("prediction_schema_version")
    validation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="predictions is missing required fields"):
        create_synthetic_final_test_authorization_for_tests(
            snapshot_dir, predictions, validation,
            approved_by="synthetic test owner", purpose="Reject incomplete provenance.",
            approval_reason="Synthetic schema test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )
    second_root = tmp_path / "second"
    second_root.mkdir()
    second_snapshot, second_predictions, second_validation, _auth, _root2 = _fixture(second_root)
    payload = json.loads(second_validation.read_text(encoding="utf-8"))
    payload["metrics"]["final_verdict"]["sample_count"] -= 1
    second_validation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="confusion_matrix or sample_count is inconsistent"):
        create_synthetic_final_test_authorization_for_tests(
            second_snapshot, second_predictions, second_validation,
            approved_by="synthetic test owner", purpose="Reject inconsistent metrics.",
            approval_reason="Synthetic schema test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )


def test_validation_result_matching_producer_name_is_accepted(tmp_path) -> None:
    _snapshot, _predictions, _validation, authorization_path, _root = _fixture(tmp_path)
    authorization = FinalTestAuthorization.from_path(authorization_path)
    assert authorization.producer_name == "synthetic producer"


def test_validation_result_with_different_producer_name_is_rejected(tmp_path) -> None:
    snapshot, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["run"]["producer"]["name"] = "different producer"
    validation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="producer name does not match"):
        create_synthetic_final_test_authorization_for_tests(
            snapshot, predictions, validation,
            approved_by="synthetic test owner", purpose="Reject producer mismatch.",
            approval_reason="Synthetic provenance test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )


@pytest.mark.parametrize("producer_name", ["missing", "empty"])
def test_validation_result_missing_or_empty_producer_name_is_rejected(
    tmp_path, producer_name
) -> None:
    snapshot, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(validation.read_text(encoding="utf-8"))
    if producer_name == "missing":
        payload["run"]["producer"].pop("name")
        expected_error = "run.producer is missing required fields"
    else:
        payload["run"]["producer"]["name"] = ""
        expected_error = "run.producer.name must be a non-empty string"
    validation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match=expected_error):
        create_synthetic_final_test_authorization_for_tests(
            snapshot, predictions, validation,
            approved_by="synthetic test owner", purpose="Reject missing producer identity.",
            approval_reason="Synthetic provenance test.",
            validation_selection_rationale="No model selection is performed.",
            metric_config=_METRIC_CONFIG,
        )

def test_authorization_unknown_fields_and_duplicate_json_keys_fail_closed(tmp_path) -> None:
    snapshot_dir, predictions, validation, authorization, root = _fixture(tmp_path)
    payload = json.loads(authorization.read_text(encoding="utf-8"))
    payload["enable_final_test"] = True
    authorization.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="unsupported fields"):
        run_synthetic_final_test_for_tests(
            snapshot_dir, predictions, authorization, validation,
            metric_config=_METRIC_CONFIG,
            ledger_path=root / "ledger.sqlite3",
            ledger_head_path=root / "ledger-head.json",
        )
    duplicate_path = root / "duplicate-auth.json"
    duplicate_path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(FinalTestError, match="duplicate JSON key"):
        FinalTestAuthorization.from_path(duplicate_path)
    assert not (root / "ledger.sqlite3").exists()


def test_mutable_model_revision_is_not_accepted_without_artifact_digest(tmp_path) -> None:
    _snapshot, _predictions, _validation, authorization_path, _root = _fixture(tmp_path)
    authorization = FinalTestAuthorization.from_path(authorization_path)
    with pytest.raises(FinalTestError, match="immutable 40- or 64-digit commit ID"):
        replace(authorization, model_revision="main")


def test_unverified_declared_model_artifact_digest_is_not_accepted(tmp_path) -> None:
    snapshot_dir, predictions, validation, _authorization, _root = _fixture(tmp_path)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    payload["producer"]["configuration"]["model_artifact_sha256"] = "a" * 64
    predictions.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestError, match="no local artifact was supplied"):
        create_synthetic_final_test_authorization_for_tests(
            snapshot_dir, predictions, validation,
            approved_by="synthetic test owner",
            purpose="Check artifact provenance validation.",
            approval_reason="Synthetic test only.",
            validation_selection_rationale="Synthetic validation fixture.",
            metric_config=_METRIC_CONFIG,
        )
