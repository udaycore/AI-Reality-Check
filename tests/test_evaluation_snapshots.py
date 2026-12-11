"""Synthetic-only tests for immutable evaluation dataset snapshots."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.data_loader import load_evaluation_dataset
from evaluation.schema import DatasetFamily, DatasetManifest
from evaluation.snapshots import (
    _integrity_hash,
    _snapshot_id,
    _validated_relative_path,
    SNAPSHOT_MANIFEST_FILENAME,
    SnapshotError,
    compute_membership_digests,
    create_snapshot,
    load_snapshot_manifest,
    sha256_file,
    verify_membership,
    verify_snapshot,
)


def _record(example_id: str, split: str, token: str) -> dict:
    """A schema-valid test-only record; values are not evaluation observations."""
    return {
        "example_id": example_id,
        "family": "ai_specific",
        "split": split,
        "claim": f"Synthetic fixture claim {token} alpha gamma.",
        "domain": "generative_ai",
        "verdict": "Supported",
        "sources": [
            {
                "source_id": f"source-{token}",
                "source_name": "Synthetic fixture source",
                "url": f"https://example.org/{token}",
                "license": "test fixture only",
                "document_id": f"document-{token}",
                "metadata": {"fixture_origin": "synthetic_test"},
            }
        ],
        "evidence": [
            {
                "evidence_id": f"evidence-{token}",
                "text": f"Synthetic fixture evidence passage for {token} epsilon theta.",
                "source_id": f"source-{token}",
                "relevant_to_claim": True,
                "nli_label": "entailment",
            }
        ],
        "subclaims": [],
        "annotations": [],
    }


def _write_dataset(path: Path, records: list[dict] | None = None) -> Path:
    if records is None:
        records = [
            _record("fixture-001", "train", "one"),
            _record("fixture-002", "test", "two"),
        ]
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def _manifest() -> DatasetManifest:
    return DatasetManifest(
        dataset_id="snapshot-synthetic-test-only",
        family=DatasetFamily.AI_SPECIFIC,
        version="fixture-v1",
        license="Synthetic test fixture only",
        citation="Synthetic test fixture; not a real source",
        source_url="https://example.org/synthetic-test-fixture",
    )


def _create(destination: Path, dataset: Path, **kwargs):
    return create_snapshot(
        destination,
        {"records.jsonl": dataset},
        _manifest(),
        split_assignment={
            "policy": "synthetic fixture partitions",
            "algorithm": "fixed test assignment",
            "seed": None,
            "parameters": {"fixture_only": True},
        },
        **kwargs,
    )


def test_identical_snapshot_content_has_identical_content_id(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    first = _create(
        tmp_path / "first",
        dataset,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    second = _create(
        tmp_path / "second",
        dataset,
        created_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert first["snapshot_id"] == second["snapshot_id"]
    assert first["created_at_utc"] != second["created_at_utc"]
    assert first["manifest_sha256"] != second["manifest_sha256"]


def test_creation_timestamp_does_not_participate_in_snapshot_id(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    first = _create(tmp_path / "first", dataset)
    changed_time = dict(first, created_at_utc="2030-05-01T00:00:00.000000Z")
    assert first["snapshot_id"] == _snapshot_id(changed_time)


def test_changed_dataset_content_or_split_membership_changes_snapshot_id(tmp_path: Path) -> None:
    original_records = [
        _record("fixture-001", "train", "one"),
        _record("fixture-002", "test", "two"),
    ]
    original_file = _write_dataset(tmp_path / "original.jsonl", original_records)
    original_snapshot = _create(tmp_path / "original-snapshot", original_file)

    changed_content = [dict(record) for record in original_records]
    changed_content[0] = {**changed_content[0], "claim": "Changed synthetic fixture claim."}
    changed_content_file = _write_dataset(tmp_path / "changed-content.jsonl", changed_content)
    changed_content_snapshot = _create(tmp_path / "changed-content-snapshot", changed_content_file)
    assert original_snapshot["snapshot_id"] != changed_content_snapshot["snapshot_id"]

    changed_split = [dict(record) for record in original_records]
    changed_split[0] = {**changed_split[0], "split": "validation"}
    changed_split_file = _write_dataset(tmp_path / "changed-split.jsonl", changed_split)
    changed_split_snapshot = _create(tmp_path / "changed-split-snapshot", changed_split_file)
    assert original_snapshot["snapshot_id"] != changed_split_snapshot["snapshot_id"]


def test_changed_dataset_content_invalidates_verification(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, dataset)
    frozen_file = snapshot_dir / "data" / "records.jsonl"
    frozen_file.write_text(frozen_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(SnapshotError, match="hash or size changed"):
        verify_snapshot(snapshot_dir)


def test_missing_dataset_file_fails_verification(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    (snapshot_dir / "data" / "records.jsonl").unlink()

    with pytest.raises(SnapshotError, match="missing or not a regular file"):
        verify_snapshot(snapshot_dir)


def test_modified_snapshot_manifest_fails_verification(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    manifest_path = snapshot_dir / SNAPSHOT_MANIFEST_FILENAME
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["created_at_utc"] = "2030-01-01T00:00:00.000000Z"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SnapshotError, match="integrity hash"):
        verify_snapshot(snapshot_dir)


def test_changed_record_ids_or_split_assignment_fail_membership_check(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    loaded = load_evaluation_dataset(dataset, _manifest())
    expected = compute_membership_digests(loaded.examples)
    moved = list(loaded.examples)
    moved[0] = replace(moved[0], split="validation")
    with pytest.raises(SnapshotError, match="record IDs or split assignments"):
        verify_membership(moved, expected)

    replaced_id = [replace(loaded.examples[0], example_id="fixture-replaced"), loaded.examples[1]]
    with pytest.raises(SnapshotError, match="record IDs or split assignments"):
        verify_membership(replaced_id, expected)


def test_duplicate_record_ids_are_rejected(tmp_path: Path) -> None:
    duplicate = _record("fixture-same", "train", "one")
    dataset = _write_dataset(tmp_path / "records.jsonl", [duplicate, duplicate])

    with pytest.raises(SnapshotError, match="duplicate example_id"):
        _create(tmp_path / "snapshot", dataset)


def test_unsupported_snapshot_format_version_is_rejected(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    manifest_path = snapshot_dir / SNAPSHOT_MANIFEST_FILENAME
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["format_version"] = 999
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SnapshotError, match="Unsupported snapshot format version"):
        load_snapshot_manifest(snapshot_dir)


def test_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    destination = tmp_path / "snapshot"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("unchanged", encoding="utf-8")

    with pytest.raises(SnapshotError, match="Refusing to overwrite"):
        _create(destination, dataset)
    assert marker.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"split_assignment": {"algorithm": "missing policy"}}, "split_assignment must explicitly"),
        ({"limitations": [""]}, "limitations must contain"),
    ],
)
def test_incomplete_or_invalid_snapshot_inputs_fail_safely(
    tmp_path: Path, overrides: dict, message: str
) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    kwargs = {
        "split_assignment": {
            "policy": "fixture",
            "algorithm": "fixed",
            "seed": None,
            "parameters": {},
        }
    }
    kwargs.update(overrides)
    with pytest.raises(SnapshotError, match=message):
        create_snapshot(tmp_path / "snapshot", {"records.jsonl": dataset}, _manifest(), **kwargs)


def test_json_and_file_hashes_are_deterministic_and_inputs_are_recorded(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    original = tmp_path / "raw-input.json"
    original.write_text('{"synthetic_fixture": true}', encoding="utf-8")
    snapshot_dir = tmp_path / "snapshot"
    result = _create(snapshot_dir, dataset, original_input_paths={"synthetic input": original})

    assert result["original_input_files"][0]["sha256"] == sha256_file(original)
    assert result["processed_files"][0]["sha256"] == sha256_file(
        snapshot_dir / "data" / "records.jsonl"
    )
    loaded = load_snapshot_manifest(snapshot_dir)
    assert json.dumps(loaded, sort_keys=True, separators=(",", ":")) == json.dumps(
        result, sort_keys=True, separators=(",", ":")
    )


def test_temporary_staging_directory_is_cleaned_on_failure(tmp_path: Path) -> None:
    malformed = tmp_path / "bad.jsonl"
    malformed.write_text("not-json\n", encoding="utf-8")
    parent = tmp_path / "snapshots"

    with pytest.raises(SnapshotError):
        _create(parent / "bad-snapshot", malformed)

    assert not (parent / "bad-snapshot").exists()
    assert list(parent.iterdir()) == []


def test_temporary_staging_directory_is_cleaned_after_success(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    output_parent = tmp_path / "snapshots"
    destination = output_parent / "snapshot"

    _create(destination, dataset)

    assert [entry.name for entry in output_parent.iterdir()] == ["snapshot"]


def test_unmanifested_file_inside_snapshot_is_rejected(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    (snapshot_dir / "extra.jsonl").write_text("untracked\n", encoding="utf-8")

    with pytest.raises(SnapshotError, match="unmanifested file"):
        verify_snapshot(snapshot_dir)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "data/D:filename.jsonl",
        "D:filename.jsonl",
        "D:/filename.jsonl",
        r"D:\folder\filename.jsonl",
        r"\\server\share\filename.jsonl",
        "//server/share/filename.jsonl",
        "data/../filename.jsonl",
        r"data\\nested\\filename.jsonl",
        "data/CON.jsonl",
    ],
)
def test_unsafe_windows_and_traversal_paths_are_rejected(
    unsafe_path: str,
) -> None:
    with pytest.raises(SnapshotError, match="safe relative path"):
        _validated_relative_path(unsafe_path, "processed file path")


def _rewrite_manifest_path(snapshot_dir: Path, relative_path: str) -> None:
    manifest_path = snapshot_dir / SNAPSHOT_MANIFEST_FILENAME
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["processed_files"][0]["path"] = relative_path
    payload["snapshot_id"] = _snapshot_id(payload)
    payload["manifest_sha256"] = _integrity_hash(payload)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "data/D:filename.jsonl",
        "D:filename.jsonl",
        "D:/filename.jsonl",
        r"\\server\share\filename.jsonl",
        "data/../filename.jsonl",
    ],
)
def test_verifier_rejects_unsafe_paths_before_hashing_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_path: str
) -> None:
    import evaluation.snapshots as snapshots

    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    _rewrite_manifest_path(snapshot_dir, unsafe_path)
    monkeypatch.setattr(
        snapshots,
        "sha256_file",
        lambda _path: pytest.fail("Unsafe candidate was hashed before path validation."),
    )

    with pytest.raises(SnapshotError):
        verify_snapshot(snapshot_dir)


def test_valid_nested_relative_path_verifies(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    nested_directory = snapshot_dir / "data" / "nested"
    nested_directory.mkdir()
    (snapshot_dir / "data" / "records.jsonl").replace(nested_directory / "records.jsonl")
    _rewrite_manifest_path(snapshot_dir, "data/nested/records.jsonl")

    assert verify_snapshot(snapshot_dir)["record_count"] == 2


def test_symlink_escape_is_rejected_when_symlinks_are_available(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _create(snapshot_dir, _write_dataset(tmp_path / "records.jsonl"))
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("synthetic test content only\n", encoding="utf-8")
    frozen_file = snapshot_dir / "data" / "records.jsonl"
    frozen_file.unlink()
    try:
        frozen_file.symlink_to(outside_file)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"The test environment does not permit symlink creation: {exc}")

    with pytest.raises(SnapshotError, match="resolves outside"):
        verify_snapshot(snapshot_dir)


def test_snapshot_load_and_full_verification_preserve_synthetic_marker(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "records.jsonl")
    snapshot_dir = tmp_path / "snapshot"
    created = _create(
        snapshot_dir,
        dataset,
        quarantine_counts={"fixture_excluded": 0},
        conversion_version="test-fixture-1",
        provenance={"origin": "synthetic_test", "test_only": True},
        limitations=["Synthetic test fixture only; not benchmark data."],
    )

    verified = verify_snapshot(snapshot_dir)
    assert verified["snapshot_id"] == created["snapshot_id"]
    assert verified["provenance"]["origin"] == "synthetic_test"
    assert verified["dataset"]["eligibility_status"] == "pending"
