"""Load locally supplied evidence records while preserving their provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

MAX_EVIDENCE_FILE_BYTES = 50 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024


class EvidenceDataError(ValueError):
    """Raised when an evidence file is missing or does not meet the schema."""


@dataclass(frozen=True, slots=True)
class Evidence:
    """Evidence text and its original source attribution."""

    evidence_id: str
    text: str
    source: str
    url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvidenceCorpusSnapshot:
    """Parsed evidence records and the digest of the exact captured file bytes."""

    sha256: str
    records: tuple[Evidence, ...]


def _as_evidence(row: dict[str, Any], *, row_number: int) -> Evidence:
    text = row.get("text")
    source = row.get("source")
    if not isinstance(text, str) or not text.strip():
        raise EvidenceDataError(f"Evidence row {row_number} must have non-empty text.")
    if not isinstance(source, str) or not source.strip():
        raise EvidenceDataError(f"Evidence row {row_number} must have a non-empty source.")

    if "id" in row:
        raw_evidence_id = row["id"]
    elif "evidence_id" in row:
        raw_evidence_id = row["evidence_id"]
    else:
        raw_evidence_id = f"row-{row_number}"
    if isinstance(raw_evidence_id, bool) or not isinstance(raw_evidence_id, (str, int)):
        raise EvidenceDataError(f"Evidence row {row_number} has an invalid evidence ID.")
    evidence_id = str(raw_evidence_id)
    if not evidence_id.strip():
        raise EvidenceDataError(f"Evidence row {row_number} must have a non-empty evidence ID.")

    url = row.get("url")
    if url is not None and not isinstance(url, str):
        raise EvidenceDataError(f"Evidence row {row_number} has an invalid URL value.")
    normalized_url = url.strip() if isinstance(url, str) else ""
    if normalized_url:
        try:
            parsed_url = urlparse(normalized_url)
            hostname = parsed_url.hostname
            # Accessing port validates its syntax and range when one is present.
            parsed_url.port
            if (
                parsed_url.scheme.lower() not in {"http", "https"}
                or not hostname
                or parsed_url.username is not None
                or parsed_url.password is not None
                or any(char.isspace() for char in hostname)
                or any(ord(char) < 32 for char in normalized_url)
            ):
                raise ValueError("URL must be an absolute HTTP or HTTPS URL with a valid host")
        except ValueError as exc:
            raise EvidenceDataError(
                f"Evidence row {row_number} has an invalid URL; expected an absolute HTTP or "
                "HTTPS URL with a valid host."
            ) from exc
    metadata = {
        key: value
        for key, value in row.items()
        if key not in {"id", "evidence_id", "text", "source", "url"}
        and value not in (None, "")
    }
    return Evidence(
        evidence_id=evidence_id,
        text=text.strip(),
        source=source.strip(),
        url=normalized_url or None,
        metadata=metadata,
    )


def _check_file_size(evidence_path: Path) -> int:
    if not evidence_path.is_file():
        raise EvidenceDataError(f"Evidence file was not found: {evidence_path}")
    try:
        size = evidence_path.stat().st_size
    except OSError as exc:
        raise EvidenceDataError(f"Could not inspect evidence file {evidence_path}: {exc}") from exc
    if size > MAX_EVIDENCE_FILE_BYTES:
        raise EvidenceDataError(
            f"Evidence file exceeds the 50 MiB limit ({size} bytes): {evidence_path}"
        )
    return size


def evidence_file_sha256(path: str | Path) -> str:
    """Return a size-bounded SHA-256 fingerprint without buffering the full file."""
    evidence_path = Path(path)
    _check_file_size(evidence_path)
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with evidence_path.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > MAX_EVIDENCE_FILE_BYTES:
                    raise EvidenceDataError(
                        f"Evidence file exceeds the 50 MiB limit: {evidence_path}"
                    )
                digest.update(chunk)
    except EvidenceDataError:
        raise
    except OSError as exc:
        raise EvidenceDataError(f"Could not read evidence file {evidence_path}: {exc}") from exc
    return digest.hexdigest()


def _open_evidence_text(
    evidence_path: Path,
    *,
    content: bytes | None,
    encoding: str,
    newline: str | None = None,
):
    if content is None:
        return evidence_path.open("r", encoding=encoding, newline=newline)
    return io.TextIOWrapper(io.BytesIO(content), encoding=encoding, newline=newline)


def _iter_evidence_rows(evidence_path: Path, *, content: bytes | None = None):
    suffix = evidence_path.suffix.lower()
    if suffix == ".csv":
        with _open_evidence_text(
            evidence_path, content=content, encoding="utf-8-sig", newline=""
        ) as handle:
            try:
                reader = csv.DictReader(handle, strict=True)
                if reader.fieldnames is None:
                    raise EvidenceDataError(f"{evidence_path.name}: CSV header row is missing.")
            except csv.Error as exc:
                raise EvidenceDataError(
                    f"{evidence_path.name}: CSV row {reader.line_num} is malformed: {exc}"
                ) from exc

            row_number = 0
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise EvidenceDataError(
                        f"{evidence_path.name}: CSV row {row_number + 1} is malformed: {exc}"
                    ) from exc
                row_number += 1
                if None in row:
                    raise EvidenceDataError(
                        f"{evidence_path.name}: CSV row {row_number} has unexpected "
                        "extra field(s) beyond the header columns."
                    )
                yield row, row_number
        return

    if suffix in {".jsonl", ".ndjson"}:
        with _open_evidence_text(evidence_path, content=content, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise EvidenceDataError(
                        f"{evidence_path.name}: line {line_number}: invalid JSON: {exc.msg}."
                    ) from exc
                if not isinstance(row, dict):
                    raise EvidenceDataError(
                        f"{evidence_path.name}: line {line_number}: each evidence record must "
                        "be a JSON object."
                    )
                yield row, line_number
        return

    raise EvidenceDataError("Supported evidence formats are .csv, .jsonl, and .ndjson.")


def _records_from_rows(evidence_path: Path, rows) -> list[Evidence]:
    records: list[Evidence] = []
    seen_ids: set[str] = set()
    try:
        for row, row_number in rows:
            if not isinstance(row, dict):
                raise EvidenceDataError(
                    f"Evidence row {row_number} must be a CSV row or JSON object."
                )
            record = _as_evidence(row, row_number=row_number)
            if record.evidence_id in seen_ids:
                raise EvidenceDataError(
                    f"Evidence row {row_number} has duplicate evidence ID "
                    f"{record.evidence_id!r}."
                )
            seen_ids.add(record.evidence_id)
            records.append(record)
    except EvidenceDataError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvidenceDataError(f"Could not read evidence file {evidence_path}: {exc}") from exc

    if not records:
        raise EvidenceDataError(f"Evidence file contains no records: {evidence_path}")
    return records


def load_evidence(path: str | Path) -> list[Evidence]:
    """Stream and validate a bounded CSV or JSONL corpus into evidence records."""
    evidence_path = Path(path)
    _check_file_size(evidence_path)
    return _records_from_rows(evidence_path, _iter_evidence_rows(evidence_path))


def load_evidence_bytes(content: bytes, *, filename: str) -> list[Evidence]:
    """Parse and validate one bounded in-memory evidence corpus snapshot."""
    if not isinstance(content, bytes):
        raise EvidenceDataError("Evidence snapshot content must be bytes.")
    if len(content) > MAX_EVIDENCE_FILE_BYTES:
        raise EvidenceDataError(
            f"Evidence file exceeds the 50 MiB limit ({len(content)} bytes): {filename}"
        )
    evidence_path = Path(filename)
    return _records_from_rows(
        evidence_path,
        _iter_evidence_rows(evidence_path, content=content),
    )


def load_evidence_snapshot(path: str | Path) -> EvidenceCorpusSnapshot:
    """Capture, hash, and parse the same size-bounded evidence file bytes."""
    evidence_path = Path(path)
    _check_file_size(evidence_path)
    captured = bytearray()
    try:
        with evidence_path.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_BYTES):
                if len(captured) + len(chunk) > MAX_EVIDENCE_FILE_BYTES:
                    raise EvidenceDataError(
                        f"Evidence file exceeds the 50 MiB limit: {evidence_path}"
                    )
                captured.extend(chunk)
    except EvidenceDataError:
        raise
    except OSError as exc:
        raise EvidenceDataError(f"Could not read evidence file {evidence_path}: {exc}") from exc

    content = bytes(captured)
    records = load_evidence_bytes(content, filename=evidence_path.name)
    return EvidenceCorpusSnapshot(
        sha256=hashlib.sha256(content).hexdigest(),
        records=tuple(records),
    )
