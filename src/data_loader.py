"""Load locally supplied evidence records while preserving their provenance."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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


def _as_evidence(row: dict[str, Any], *, row_number: int) -> Evidence:
    text = row.get("text")
    source = row.get("source")
    if not isinstance(text, str) or not text.strip():
        raise EvidenceDataError(f"Evidence row {row_number} must have non-empty text.")
    if not isinstance(source, str) or not source.strip():
        raise EvidenceDataError(f"Evidence row {row_number} must have a non-empty source.")

    evidence_id = row.get("id", row.get("evidence_id", f"row-{row_number}"))
    url = row.get("url")
    if url is not None and not isinstance(url, str):
        raise EvidenceDataError(f"Evidence row {row_number} has an invalid URL value.")
    metadata = {
        key: value
        for key, value in row.items()
        if key not in {"id", "evidence_id", "text", "source", "url"}
        and value not in (None, "")
    }
    return Evidence(
        evidence_id=str(evidence_id),
        text=text.strip(),
        source=source.strip(),
        url=url.strip() or None if isinstance(url, str) else None,
        metadata=metadata,
    )


def load_evidence(path: str | Path) -> list[Evidence]:
    """Load evidence rows from CSV or JSONL with ``text`` and ``source`` fields."""
    evidence_path = Path(path)
    if not evidence_path.is_file():
        raise EvidenceDataError(f"Evidence file was not found: {evidence_path}")
    suffix = evidence_path.suffix.lower()
    try:
        if suffix == ".csv":
            with evidence_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        elif suffix in {".jsonl", ".ndjson"}:
            with evidence_path.open("r", encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        else:
            raise EvidenceDataError("Supported evidence formats are .csv and .jsonl.")
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as exc:
        raise EvidenceDataError(f"Could not read evidence file {evidence_path}: {exc}") from exc

    if not rows:
        raise EvidenceDataError(f"Evidence file contains no records: {evidence_path}")
    if any(not isinstance(row, dict) for row in rows):
        raise EvidenceDataError("Each evidence record must be a JSON object or CSV row.")
    return [_as_evidence(row, row_number=index) for index, row in enumerate(rows, start=1)]
