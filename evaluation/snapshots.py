"""Content-verified, write-once snapshots for local evaluation datasets.

Snapshot creation copies caller-supplied *processed evaluation files* into a new
directory. It does not download data, assign splits, approve data, run inference,
or score predictions. Dataset and source eligibility remain separate gates.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from evaluation.data_loader import (
    EvaluationDataError,
    LoadedEvaluationDataset,
    load_evaluation_dataset,
)
from evaluation.schema import (
    DatasetFamily,
    DatasetManifest,
    EvaluationExample,
    EvaluationSplit,
)
from evaluation.splits import (
    SplitConfiguration,
    SplitValidationError,
    validate_split_leakage,
    verify_split_assignment,
)


SNAPSHOT_FORMAT_VERSION = 2
LEGACY_SNAPSHOT_FORMAT_VERSION = 1
SNAPSHOT_MANIFEST_FILENAME = "snapshot_manifest.json"
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_V1_TOP_LEVEL_FIELDS = {
    "format_version",
    "snapshot_id",
    "dataset",
    "source_manifest_sha256",
    "source_manifest_file",
    "original_input_files",
    "processed_files",
    "record_count",
    "split_membership",
    "split_assignment",
    "quarantine_counts",
    "conversion_version",
    "provenance",
    "limitations",
    "created_at_utc",
    "manifest_sha256",
}
_V2_TOP_LEVEL_FIELDS = (_V1_TOP_LEVEL_FIELDS - {"split_assignment"}) | {
    "split_configuration",
    "split_verification",
}


class SnapshotError(ValueError):
    """Raised when a snapshot cannot be created or verified safely."""


@dataclass(frozen=True, slots=True)
class VerifiedSnapshotDataset:
    """Validated records loaded from byte copies rechecked against a snapshot."""

    snapshot_manifest: Mapping[str, Any]
    dataset: LoadedEvaluationDataset

    @property
    def snapshot_id(self) -> str:
        return str(self.snapshot_manifest["snapshot_id"])

    @property
    def manifest_sha256(self) -> str:
        return str(self.snapshot_manifest["manifest_sha256"])


def _canonical_json(value: Any) -> bytes:
    """Serialize JSON-compatible values with stable UTF-8 bytes and key order."""
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"Snapshot metadata must be finite JSON data: {exc}") from exc
    return text.encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest; no file contents are buffered in memory."""
    file_path = Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise SnapshotError(f"Snapshot input is not a regular file: {file_path}")
    digest = hashlib.sha256()
    try:
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise SnapshotError(f"Could not hash snapshot input {file_path}: {exc}") from exc
    return digest.hexdigest()


def _dataset_manifest_dict(manifest: DatasetManifest) -> dict[str, Any]:
    if not isinstance(manifest, DatasetManifest):
        raise SnapshotError("manifest must be a validated DatasetManifest instance.")
    eligibility = manifest.eligibility_status
    return {
        "dataset_id": manifest.dataset_id,
        "family": manifest.family.value,
        "version": manifest.version,
        "license": manifest.license,
        "citation": manifest.citation,
        "source_url": manifest.source_url,
        "sha256": manifest.sha256,
        "eligibility_status": eligibility.value if eligibility is not None else None,
    }


def _manifest_from_dict(value: object) -> DatasetManifest:
    if not isinstance(value, dict):
        raise SnapshotError("Snapshot dataset identity must be a JSON object.")
    required = {
        "dataset_id", "family", "version", "license", "citation", "source_url",
        "sha256", "eligibility_status",
    }
    if set(value) != required:
        raise SnapshotError("Snapshot dataset identity has missing or unsupported fields.")
    try:
        return DatasetManifest(
            dataset_id=value["dataset_id"],
            family=value["family"],
            version=value["version"],
            license=value["license"],
            citation=value["citation"],
            source_url=value["source_url"],
            sha256=value["sha256"],
            eligibility_status=value["eligibility_status"],
        )
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"Snapshot dataset identity is invalid: {exc}") from exc


def _snapshot_identity_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Fields defining stable snapshot identity; timestamp is deliberately excluded."""
    return {
        key: value
        for key, value in manifest.items()
        if key not in {"snapshot_id", "created_at_utc", "manifest_sha256"}
    }


def _snapshot_id(manifest: Mapping[str, Any]) -> str:
    return "sha256-" + _sha256_bytes(_canonical_json(_snapshot_identity_payload(manifest)))


def _integrity_hash(manifest: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        _canonical_json({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    )


def _membership_digest(ids: Iterable[str]) -> str:
    return _sha256_bytes(_canonical_json(sorted(ids)))


def compute_membership_digests(
    examples: Iterable[EvaluationExample],
) -> dict[str, dict[str, int | str]]:
    """Return stable record counts and sorted-ID SHA-256 digests for every split."""
    values = tuple(examples)
    if any(not isinstance(example, EvaluationExample) for example in values):
        raise SnapshotError("Membership hashing requires validated EvaluationExample records.")
    ids = [example.example_id for example in values]
    if len(ids) != len(set(ids)):
        raise SnapshotError("Duplicate example_id values are not allowed in a snapshot.")
    output: dict[str, dict[str, int | str]] = {}
    for split in EvaluationSplit:
        split_ids = [example.example_id for example in values if example.split == split]
        output[split.value] = {
            "record_count": len(split_ids),
            "record_ids_sha256": _membership_digest(split_ids),
        }
    return output


def verify_membership(
    examples: Iterable[EvaluationExample],
    expected: Mapping[str, Mapping[str, int | str]],
) -> None:
    """Raise if current split assignment or record membership differs from frozen values."""
    actual = compute_membership_digests(examples)
    if actual != expected:
        raise SnapshotError(
            "Evaluation record IDs or split assignments differ from frozen membership."
        )


def _validate_split_assignment(value: object) -> dict[str, Any]:
    required = {"policy", "algorithm", "seed", "parameters"}
    if not isinstance(value, Mapping) or set(value) != required:
        raise SnapshotError(
            "split_assignment must explicitly contain policy, algorithm, seed, and parameters."
        )
    policy, algorithm = value["policy"], value["algorithm"]
    seed, parameters = value["seed"], value["parameters"]
    if not isinstance(policy, str) or not policy.strip():
        raise SnapshotError("split_assignment.policy must be a non-empty string.")
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise SnapshotError("split_assignment.algorithm must be a non-empty string.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise SnapshotError("split_assignment.seed must be an integer or null when not applicable.")
    if not isinstance(parameters, Mapping):
        raise SnapshotError("split_assignment.parameters must be a JSON object.")
    return json.loads(_canonical_json(dict(value)))


def _validate_count_mapping(value: Mapping[str, int] | None, name: str) -> dict[str, int] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise SnapshotError(f"{name} must be an object or null.")
    result: dict[str, int] = {}
    for key, count in value.items():
        if not isinstance(key, str) or not key.strip():
            raise SnapshotError(f"{name} keys must be non-empty strings.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise SnapshotError(f"{name}[{key!r}] must be a non-negative integer.")
        result[key] = count
    return dict(sorted(result.items()))


def _safe_filename(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SnapshotError(f"{field} names must be non-empty strings.")
    path = PurePosixPath(value)
    if path.name != value or value in {".", ".."} or "\\" in value or ":" in value:
        raise SnapshotError(f"{field} name must be a plain filename without path components.")
    if Path(value).suffix.lower() not in {".csv", ".jsonl", ".ndjson"}:
        raise SnapshotError(f"{field} file {value!r} must use .csv, .jsonl, or .ndjson.")
    return value


def _load_combined_examples(
    root: Path,
    files: list[Mapping[str, Any]],
    manifest: DatasetManifest,
    *,
    similarity_threshold: float = 0.97,
) -> tuple[EvaluationExample, ...]:
    examples: list[EvaluationExample] = []
    seen_ids: set[str] = set()
    for file_record in files:
        relative = _validated_relative_path(file_record.get("path"), "processed file path")
        try:
            loaded = load_evaluation_dataset(root / Path(*relative.parts), manifest)
        except (EvaluationDataError, OSError) as exc:
            raise SnapshotError(
                f"Could not validate frozen dataset file {relative}: {exc}"
            ) from exc
        for example in loaded.examples:
            if example.example_id in seen_ids:
                raise SnapshotError(
                    f"Duplicate example_id {example.example_id!r} across snapshot files."
                )
            seen_ids.add(example.example_id)
            examples.append(example)
    if not examples:
        raise SnapshotError("A snapshot must contain at least one validated evaluation record.")
    if manifest.family == DatasetFamily.AI_SPECIFIC:
        try:
            validate_split_leakage(examples, similarity_threshold=similarity_threshold)
        except SplitValidationError as exc:
            raise SnapshotError(f"AI-specific split leakage validation failed: {exc}") from exc
    return tuple(examples)


def _validated_relative_path(value: object, field: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise SnapshotError(f"{field} must be a relative path string.")
    path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    components = value.split("/")
    unsafe_component_chars = set('<>:"|?*')
    reserved_windows_names = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
    invalid = (
        path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive or windows_path.root)
        or "\\" in value
        or "\x00" in value
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
        or not path.parts
        or any(component in {"", ".", ".."} for component in components)
        or any(any(character in unsafe_component_chars for character in component) for component in components)
        or any(component.endswith((".", " ")) for component in components)
        or any(
            component.split(".", 1)[0].upper() in reserved_windows_names
            for component in components
        )
    )
    if invalid:
        raise SnapshotError(
            f"{field} must be a safe relative path within the snapshot directory."
        )
    return path


def _resolve_within_snapshot(root: Path, relative: PurePosixPath, field: str) -> Path:
    """Resolve using host OS rules and reject candidates outside the snapshot root."""
    try:
        resolved_root = root.resolve(strict=True)
        candidate = resolved_root.joinpath(*relative.parts).resolve(strict=False)
        candidate.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SnapshotError(f"{field} resolves outside the snapshot directory.") from exc
    return candidate


def _copy_and_hash(source: Path, target: Path) -> tuple[str, int]:
    if source.is_symlink() or not source.is_file():
        raise SnapshotError(f"Snapshot input is not a regular file: {source}")
    before_hash = sha256_file(source)
    digest = hashlib.sha256()
    size = 0
    try:
        with source.open("rb") as source_handle, target.open("xb") as target_handle:
            for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
                target_handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            target_handle.flush()
            os.fsync(target_handle.fileno())
        copied_hash = digest.hexdigest()
        after_hash = sha256_file(source)
    except OSError as exc:
        raise SnapshotError(f"Could not copy snapshot input {source}: {exc}") from exc
    if before_hash != copied_hash or copied_hash != after_hash:
        raise SnapshotError(f"Snapshot input changed while it was being copied: {source}")
    return copied_hash, size


def _utc_timestamp(value: datetime | None) -> str:
    moment = datetime.now(UTC) if value is None else value
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        raise SnapshotError("created_at_utc must be a timezone-aware datetime.")
    return moment.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def create_snapshot(
    destination: str | Path,
    dataset_paths: Mapping[str, str | Path],
    manifest: DatasetManifest,
    *,
    split_assignment: Mapping[str, Any] | None = None,
    split_configuration: SplitConfiguration | Mapping[str, Any] | None = None,
    original_input_paths: Mapping[str, str | Path] | None = None,
    source_manifest_file: str | Path | None = None,
    quarantine_counts: Mapping[str, int] | None = None,
    conversion_version: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    limitations: Iterable[str] | None = None,
    created_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Create a write-once snapshot from validated local dataset files.

    ``dataset_paths`` are copied into ``<destination>/data``. Optional original
    inputs and a source-manifest file are hashed in place and are not copied.
    New AI-specific snapshots require a supported ``SplitConfiguration`` and
    store independently recomputed assignment results in format v2. AVeriTeC
    retains its official supplied partitions and the legacy v1 metadata path.
    """
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise SnapshotError(f"Refusing to overwrite existing snapshot destination: {target}")
    if not isinstance(dataset_paths, Mapping) or not dataset_paths:
        raise SnapshotError("dataset_paths must map at least one filename to a local dataset file.")
    if not isinstance(manifest, DatasetManifest):
        raise SnapshotError("manifest must be a validated DatasetManifest instance.")
    verified_config: SplitConfiguration | None = None
    if manifest.family == DatasetFamily.AI_SPECIFIC:
        if split_configuration is None:
            raise SnapshotError(
                "AI-specific snapshots require a versioned split_configuration."
            )
        if split_assignment is not None:
            raise SnapshotError(
                "AI-specific snapshots do not accept caller-supplied split_assignment metadata."
            )
        try:
            verified_config = (
                split_configuration
                if isinstance(split_configuration, SplitConfiguration)
                else SplitConfiguration.from_dict(dict(split_configuration))
            )
        except (TypeError, ValueError) as exc:
            raise SnapshotError(f"Invalid split_configuration: {exc}") from exc
        split_config: dict[str, Any] | None = None
    else:
        if split_configuration is not None:
            raise SnapshotError("AVeriTeC snapshots preserve official partitions and cannot use automatic split configuration.")
        if split_assignment is None:
            raise SnapshotError("AVeriTeC snapshots require explicit split_assignment provenance.")
        split_config = _validate_split_assignment(split_assignment)
    quarantine = _validate_count_mapping(quarantine_counts, "quarantine_counts")
    if conversion_version is not None and (
        not isinstance(conversion_version, str) or not conversion_version.strip()
    ):
        raise SnapshotError("conversion_version must be a non-empty string or null.")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise SnapshotError("provenance must be a JSON object or null.")
    if limitations is not None:
        if isinstance(limitations, (str, bytes)):
            raise SnapshotError("limitations must be an iterable of non-empty strings, not text.")
        limitations = tuple(limitations)
        if any(not isinstance(item, str) or not item.strip() for item in limitations):
            raise SnapshotError("limitations must contain only non-empty strings.")

    normalized_dataset_files: list[tuple[str, Path]] = []
    for name, path in dataset_paths.items():
        filename = _safe_filename(name, "dataset_paths")
        normalized_dataset_files.append((filename, Path(path)))
    if len({name for name, _ in normalized_dataset_files}) != len(normalized_dataset_files):
        raise SnapshotError("dataset_paths contains duplicate filenames.")
    if len({name.casefold() for name, _ in normalized_dataset_files}) != len(
        normalized_dataset_files
    ):
        raise SnapshotError(
            "dataset_paths contains filenames that collide on case-insensitive filesystems."
        )
    normalized_dataset_files.sort(key=lambda item: item[0])

    originals: list[tuple[str, Path]] = []
    if original_input_paths is not None and not isinstance(original_input_paths, Mapping):
        raise SnapshotError("original_input_paths must be a mapping or null.")
    for name, path in (original_input_paths or {}).items():
        if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name:
            raise SnapshotError("original_input_paths keys must be non-empty display names.")
        originals.append((name, Path(path)))
    originals.sort(key=lambda item: item[0])

    destination_parent = target.parent
    try:
        destination_parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SnapshotError(f"Could not prepare snapshot destination parent: {exc}") from exc

    dataset_identity = _dataset_manifest_dict(manifest)
    source_manifest_hash = _sha256_bytes(_canonical_json(dataset_identity))
    source_manifest_record: dict[str, Any] | None = None
    if source_manifest_file is not None:
        source_path = Path(source_manifest_file)
        if source_path.is_symlink() or not source_path.is_file():
            raise SnapshotError(f"Source manifest is not a regular file: {source_path}")
        source_manifest_record = {
            "filename": source_path.name,
            "size_bytes": source_path.stat().st_size,
            "sha256": sha256_file(source_path),
        }

    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}-", dir=destination_parent
        ) as temp_name:
            staging = Path(temp_name)
            data_dir = staging / "data"
            data_dir.mkdir()
            processed_records: list[dict[str, Any]] = []
            for filename, source in normalized_dataset_files:
                digest, size = _copy_and_hash(source, data_dir / filename)
                processed_records.append(
                    {"path": f"data/{filename}", "size_bytes": size, "sha256": digest}
                )

            original_records: list[dict[str, Any]] = []
            for name, source in originals:
                if source.is_symlink() or not source.is_file():
                    raise SnapshotError(f"Original input is not a regular file: {source}")
                original_records.append(
                    {
                        "name": name,
                        "size_bytes": source.stat().st_size,
                        "sha256": sha256_file(source),
                    }
                )

            examples = _load_combined_examples(
                staging,
                processed_records,
                manifest,
                similarity_threshold=(
                    verified_config.near_duplicate_threshold
                    if verified_config is not None
                    else 0.97
                ),
            )
            split_membership = compute_membership_digests(examples)
            split_verification = None
            if verified_config is not None:
                try:
                    split_verification = verify_split_assignment(examples, verified_config)
                except SplitValidationError as exc:
                    raise SnapshotError(f"Split assignment verification failed: {exc}") from exc
                if not split_verification.verified:
                    mismatched_ids = [item["example_id"] for item in split_verification.mismatches]
                    raise SnapshotError(
                        "Split assignment does not match the configured deterministic assignment; "
                        f"mismatched example IDs: {mismatched_ids}."
                    )
            version = SNAPSHOT_FORMAT_VERSION if verified_config is not None else LEGACY_SNAPSHOT_FORMAT_VERSION
            snapshot: dict[str, Any] = {
                "format_version": version,
                "snapshot_id": "",
                "dataset": dataset_identity,
                "source_manifest_sha256": source_manifest_hash,
                "source_manifest_file": source_manifest_record,
                "original_input_files": (
                    original_records if original_input_paths is not None else None
                ),
                "processed_files": processed_records,
                "record_count": len(examples),
                "split_membership": split_membership,
                "quarantine_counts": quarantine,
                "conversion_version": conversion_version,
                "provenance": (
                    json.loads(_canonical_json(dict(provenance)))
                    if provenance is not None
                    else None
                ),
                "limitations": list(limitations) if limitations is not None else None,
                "created_at_utc": _utc_timestamp(created_at_utc),
                "manifest_sha256": "",
            }
            if verified_config is None:
                snapshot["split_assignment"] = split_config
            else:
                snapshot["split_configuration"] = verified_config.to_dict()
                snapshot["split_verification"] = split_verification.to_dict()
            snapshot["snapshot_id"] = _snapshot_id(snapshot)
            snapshot["manifest_sha256"] = _integrity_hash(snapshot)
            (staging / SNAPSHOT_MANIFEST_FILENAME).write_bytes(
                json.dumps(
                    snapshot,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                ).encode("utf-8")
                + b"\n"
            )
            if target.exists() or target.is_symlink():
                raise SnapshotError(
                    f"Refusing to overwrite existing snapshot destination: {target}"
                )
            try:
                staging.rename(target)
            except OSError as exc:
                raise SnapshotError(
                    f"Could not atomically publish snapshot at {target}: {exc}"
                ) from exc
    except SnapshotError:
        raise
    except (OSError, ValueError) as exc:
        raise SnapshotError(f"Snapshot creation failed: {exc}") from exc
    return snapshot


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SnapshotError(f"Snapshot manifest contains duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _validate_manifest(snapshot: object) -> dict[str, Any]:
    if not isinstance(snapshot, dict):
        raise SnapshotError("Snapshot manifest must be a JSON object.")
    version = snapshot.get("format_version")
    if isinstance(version, bool) or not isinstance(version, int) or version not in {
        LEGACY_SNAPSHOT_FORMAT_VERSION, SNAPSHOT_FORMAT_VERSION
    }:
        raise SnapshotError(f"Unsupported snapshot format version: {version!r}.")
    expected_fields = _V1_TOP_LEVEL_FIELDS if version == LEGACY_SNAPSHOT_FORMAT_VERSION else _V2_TOP_LEVEL_FIELDS
    if set(snapshot) != expected_fields:
        raise SnapshotError("Snapshot manifest has missing or unsupported fields.")
    for field in ("snapshot_id", "source_manifest_sha256", "manifest_sha256"):
        value = snapshot.get(field)
        digest = (
            value.removeprefix("sha256-")
            if field == "snapshot_id" and isinstance(value, str)
            else value
        )
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise SnapshotError(f"Snapshot manifest field {field!r} must contain a SHA-256 digest.")
    dataset_manifest = _manifest_from_dict(snapshot.get("dataset"))
    dataset_identity_hash = _sha256_bytes(_canonical_json(_dataset_manifest_dict(dataset_manifest)))
    if dataset_identity_hash != snapshot["source_manifest_sha256"]:
        raise SnapshotError(
            "Snapshot source-manifest identity hash does not match its dataset metadata."
        )
    if _snapshot_id(snapshot) != snapshot["snapshot_id"]:
        raise SnapshotError("Snapshot content identity does not match snapshot_id.")
    if _integrity_hash(snapshot) != snapshot["manifest_sha256"]:
        raise SnapshotError("Snapshot manifest integrity hash does not match its contents.")
    if (
        isinstance(snapshot.get("record_count"), bool)
        or not isinstance(snapshot.get("record_count"), int)
        or snapshot["record_count"] < 1
    ):
        raise SnapshotError("Snapshot record_count must be a positive integer.")
    source_manifest_file = snapshot.get("source_manifest_file")
    if source_manifest_file is not None:
        if not isinstance(source_manifest_file, dict) or set(source_manifest_file) != {
            "filename", "size_bytes", "sha256"
        }:
            raise SnapshotError("Snapshot source_manifest_file metadata is malformed.")
        if (
            not isinstance(source_manifest_file["filename"], str)
            or not source_manifest_file["filename"].strip()
            or isinstance(source_manifest_file["size_bytes"], bool)
            or not isinstance(source_manifest_file["size_bytes"], int)
            or source_manifest_file["size_bytes"] < 0
            or not isinstance(source_manifest_file["sha256"], str)
            or not _SHA256.fullmatch(source_manifest_file["sha256"])
        ):
            raise SnapshotError("Snapshot source manifest filename, size, or hash is invalid.")
    original_files = snapshot.get("original_input_files")
    if original_files is not None:
        if not isinstance(original_files, list):
            raise SnapshotError("Snapshot original_input_files must be an array or null.")
        for entry in original_files:
            if not isinstance(entry, dict) or set(entry) != {"name", "size_bytes", "sha256"}:
                raise SnapshotError("Snapshot original input file metadata is malformed.")
            if (
                not isinstance(entry["name"], str)
                or not entry["name"].strip()
                or isinstance(entry["size_bytes"], bool)
                or not isinstance(entry["size_bytes"], int)
                or entry["size_bytes"] < 0
                or not isinstance(entry["sha256"], str)
                or not _SHA256.fullmatch(entry["sha256"])
            ):
                raise SnapshotError("Snapshot original input name, size, or hash is invalid.")
    quarantine = snapshot.get("quarantine_counts")
    if quarantine is not None:
        if not isinstance(quarantine, dict):
            raise SnapshotError("Snapshot quarantine_counts must be an object or null.")
        _validate_count_mapping(quarantine, "quarantine_counts")
    conversion_version = snapshot.get("conversion_version")
    if conversion_version is not None and (
        not isinstance(conversion_version, str) or not conversion_version.strip()
    ):
        raise SnapshotError("Snapshot conversion_version must be a non-empty string or null.")
    if snapshot.get("provenance") is not None and not isinstance(snapshot["provenance"], dict):
        raise SnapshotError("Snapshot provenance must be an object or null.")
    limitations = snapshot.get("limitations")
    if limitations is not None and (
        not isinstance(limitations, list)
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        raise SnapshotError("Snapshot limitations must be an array of non-empty strings or null.")
    if not isinstance(snapshot.get("processed_files"), list) or not snapshot["processed_files"]:
        raise SnapshotError("Snapshot processed_files must be a non-empty array.")
    for entry in snapshot["processed_files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise SnapshotError("Snapshot processed-file entries are malformed.")
        processed_path = _validated_relative_path(entry["path"], "processed file path")
        if processed_path.parts[0] != "data":
            raise SnapshotError("Snapshot processed files must be stored under the data directory.")
        if (
            isinstance(entry["size_bytes"], bool)
            or not isinstance(entry["size_bytes"], int)
            or entry["size_bytes"] < 0
        ):
            raise SnapshotError("Snapshot file size_bytes must be a non-negative integer.")
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise SnapshotError("Snapshot processed-file sha256 is invalid.")
    if len({entry["path"] for entry in snapshot["processed_files"]}) != len(
        snapshot["processed_files"]
    ):
        raise SnapshotError("Snapshot processed file paths must be unique.")
    if (
        not isinstance(snapshot.get("split_membership"), dict)
        or set(snapshot["split_membership"]) != {split.value for split in EvaluationSplit}
    ):
        raise SnapshotError(
            "Snapshot split_membership must record each supported split exactly once."
        )
    for split_record in snapshot["split_membership"].values():
        if (
            not isinstance(split_record, dict)
            or set(split_record) != {"record_count", "record_ids_sha256"}
            or isinstance(split_record.get("record_count"), bool)
            or not isinstance(split_record.get("record_count"), int)
            or split_record["record_count"] < 0
            or not isinstance(split_record.get("record_ids_sha256"), str)
            or not _SHA256.fullmatch(split_record["record_ids_sha256"])
        ):
            raise SnapshotError("Snapshot split membership entry is malformed.")
    split_total = sum(item["record_count"] for item in snapshot["split_membership"].values())
    if split_total != snapshot["record_count"]:
        raise SnapshotError("Snapshot split counts do not sum to record_count.")
    if version == LEGACY_SNAPSHOT_FORMAT_VERSION:
        if not isinstance(snapshot.get("split_assignment"), dict):
            raise SnapshotError("Snapshot split_assignment must be a JSON object.")
        _validate_split_assignment(snapshot["split_assignment"])
    else:
        dataset_family = dataset_manifest.family
        if dataset_family != DatasetFamily.AI_SPECIFIC:
            raise SnapshotError("Snapshot format v2 is reserved for verified AI-specific assignments.")
        try:
            SplitConfiguration.from_dict(snapshot.get("split_configuration"))
        except (TypeError, ValueError) as exc:
            raise SnapshotError(f"Snapshot split_configuration is invalid: {exc}") from exc
        verification = snapshot.get("split_verification")
        if not isinstance(verification, dict) or verification.get("verified") is not True:
            raise SnapshotError("Snapshot split_verification must contain a verified result.")
    timestamp = snapshot.get("created_at_utc")
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        raise SnapshotError("Snapshot created_at_utc must be an ISO UTC timestamp ending in Z.")
    try:
        datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exc:
        raise SnapshotError("Snapshot created_at_utc is not a valid ISO timestamp.") from exc
    return snapshot


def load_snapshot_manifest(snapshot_directory: str | Path) -> dict[str, Any]:
    """Load and validate a snapshot manifest, including stable and integrity hashes."""
    root = Path(snapshot_directory)
    if root.is_symlink() or not root.is_dir():
        raise SnapshotError(f"Snapshot directory is missing or not a regular directory: {root}")
    manifest_path = root / SNAPSHOT_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise SnapshotError(f"Snapshot manifest was not found: {manifest_path}")
    try:
        parsed = json.loads(
            manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_pairs
        )
    except SnapshotError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"Could not read snapshot manifest {manifest_path}: {exc}") from exc
    return _validate_manifest(parsed)


def verify_snapshot(snapshot_directory: str | Path) -> dict[str, Any]:
    """Verify file bytes, dataset schemas, record IDs, split membership, and leakage."""
    root = Path(snapshot_directory)
    snapshot = load_snapshot_manifest(root)
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SnapshotError(f"Could not resolve snapshot directory: {root}") from exc
    dataset_manifest = _manifest_from_dict(snapshot["dataset"])
    resolved_files: list[tuple[Mapping[str, Any], PurePosixPath, Path]] = []
    for item in snapshot["processed_files"]:
        relative = _validated_relative_path(item["path"], "processed file path")
        if relative.parts[0] != "data":
            raise SnapshotError("Snapshot processed files must be stored under the data directory.")
        resolved_path = _resolve_within_snapshot(resolved_root, relative, "Processed dataset path")
        resolved_files.append((item, relative, resolved_path))
    expected_files = {
        SNAPSHOT_MANIFEST_FILENAME,
        *(relative.as_posix() for _, relative, _ in resolved_files),
    }
    for entry in resolved_root.rglob("*"):
        if entry.is_symlink():
            raise SnapshotError(
                f"Snapshot contains a symbolic link: {entry.relative_to(resolved_root)}"
            )
        if entry.is_file() and entry.relative_to(resolved_root).as_posix() not in expected_files:
            raise SnapshotError(
                f"Snapshot contains an unmanifested file: {entry.relative_to(resolved_root)}"
            )
    for item, relative, path in resolved_files:
        if not path.is_file():
            raise SnapshotError(f"Frozen dataset file is missing or not a regular file: {relative}")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise SnapshotError(f"Could not inspect frozen dataset file {relative}: {exc}") from exc
        if size != item["size_bytes"] or sha256_file(path) != item["sha256"]:
            raise SnapshotError(f"Frozen dataset file hash or size changed: {relative}")
    config_for_loading = (
        SplitConfiguration.from_dict(snapshot["split_configuration"])
        if snapshot["format_version"] == SNAPSHOT_FORMAT_VERSION
        else None
    )
    examples = _load_combined_examples(
        resolved_root,
        snapshot["processed_files"],
        dataset_manifest,
        similarity_threshold=(
            config_for_loading.near_duplicate_threshold if config_for_loading else 0.97
        ),
    )
    if len(examples) != snapshot["record_count"]:
        raise SnapshotError("Frozen dataset record count does not match the snapshot manifest.")
    verify_membership(examples, snapshot["split_membership"])
    if snapshot["format_version"] == SNAPSHOT_FORMAT_VERSION:
        try:
            configuration = config_for_loading
            assert configuration is not None
            recomputed = verify_split_assignment(examples, configuration).to_dict()
        except (SplitValidationError, TypeError, ValueError) as exc:
            raise SnapshotError(f"Frozen split assignment could not be verified: {exc}") from exc
        if not recomputed.get("verified"):
            raise SnapshotError("Frozen dataset split assignments do not match the recorded configuration.")
        if recomputed != snapshot["split_verification"]:
            raise SnapshotError("Frozen split verification results do not match independent recomputation.")
    return snapshot


def load_verified_snapshot(snapshot_directory: str | Path) -> VerifiedSnapshotDataset:
    """Verify a snapshot, then load hash-checked copies of its exact data files.

    The runner consumes records from temporary copies whose hashes are checked
    against the verified manifest. This avoids reopening snapshot paths as
    evaluation inputs after verification and prevents substitution through an
    unrelated caller-provided dataset path. Hash checks detect changed content,
    but this local workflow does not defend fully against a hostile process
    concurrently replacing snapshot paths or filesystem reparse points. Keep
    snapshot directories quiescent and access-controlled during verification.
    """
    root = Path(snapshot_directory)
    snapshot = verify_snapshot(root)
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SnapshotError(f"Could not resolve snapshot directory: {root}") from exc
    dataset_manifest = _manifest_from_dict(snapshot["dataset"])
    examples: list[EvaluationExample] = []
    extra_metadata: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    seen_ids: set[str] = set()

    try:
        with tempfile.TemporaryDirectory(prefix="ai-reality-check-verified-snapshot-") as temp_name:
            staging = Path(temp_name)
            for index, item in enumerate(snapshot["processed_files"]):
                relative = _validated_relative_path(item["path"], "processed file path")
                source = _resolve_within_snapshot(resolved_root, relative, "Processed dataset path")
                target = staging / f"part-{index:06d}{Path(relative.name).suffix.lower()}"
                digest, size = _copy_and_hash(source, target)
                if digest != item["sha256"] or size != item["size_bytes"]:
                    raise SnapshotError(
                        f"Frozen dataset file changed while loading verified snapshot: {relative}"
                    )
                loaded = load_evaluation_dataset(target, dataset_manifest)
                for example in loaded.examples:
                    if example.example_id in seen_ids:
                        raise SnapshotError(
                            f"Duplicate example_id {example.example_id!r} across snapshot files."
                        )
                    seen_ids.add(example.example_id)
                    examples.append(example)
                    metadata = loaded.metadata_for(example.example_id)
                    if metadata:
                        extra_metadata.append(
                            (example.example_id, tuple(sorted(metadata.items())))
                        )
            combined = LoadedEvaluationDataset(
                manifest=dataset_manifest,
                examples=tuple(examples),
                extra_metadata=tuple(extra_metadata),
            )
            if not combined.examples:
                raise SnapshotError("A verified snapshot must contain evaluation records.")
            if len(combined.examples) != snapshot["record_count"]:
                raise SnapshotError("Verified snapshot record count changed while loading.")
            verify_membership(combined.examples, snapshot["split_membership"])
            return VerifiedSnapshotDataset(snapshot, combined)
    except SnapshotError:
        raise
    except (EvaluationDataError, OSError) as exc:
        raise SnapshotError(f"Could not load verified snapshot records: {exc}") from exc
