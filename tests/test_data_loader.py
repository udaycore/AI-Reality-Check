"""Tests for evidence loading and provenance validation."""

import json

import pytest

from src.data_loader import EvidenceDataError, load_evidence


def test_load_jsonl_preserves_source_url_and_metadata(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(
        json.dumps(
            {
                "id": "doc-7",
                "text": "An evidence passage.",
                "source": "Research group",
                "url": "https://example.org/report",
                "published": "2024-01-01",
            }
        ),
        encoding="utf-8",
    )

    [record] = load_evidence(evidence_file)

    assert record.evidence_id == "doc-7"
    assert record.text == "An evidence passage."
    assert record.source == "Research group"
    assert record.url == "https://example.org/report"
    assert record.metadata == {"published": "2024-01-01"}


def test_load_csv_uses_row_id_when_id_is_absent(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.csv"
    evidence_file.write_text(
        "text,source,url\n\"A passage, with punctuation.\",Dataset,https://example.org\n",
        encoding="utf-8",
    )

    [record] = load_evidence(evidence_file)

    assert record.evidence_id == "row-1"
    assert record.text == "A passage, with punctuation."
    assert record.source == "Dataset"
    assert record.url == "https://example.org"


@pytest.mark.parametrize(
    "row, message",
    [
        ({"text": "", "source": "Source"}, "non-empty text"),
        ({"text": "Text", "source": " "}, "non-empty source"),
        ({"text": "Text", "source": "Source", "url": 42}, "invalid URL"),
    ],
)
def test_load_jsonl_rejects_invalid_records(tmp_path, row, message) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(json.dumps(row), encoding="utf-8")

    with pytest.raises(EvidenceDataError, match=message):
        load_evidence(evidence_file)


def test_load_evidence_reports_missing_file(tmp_path) -> None:
    with pytest.raises(EvidenceDataError, match="not found"):
        load_evidence(tmp_path / "absent.jsonl")


def test_load_evidence_reports_unsupported_format(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.txt"
    evidence_file.write_text("text", encoding="utf-8")

    with pytest.raises(EvidenceDataError, match="Supported evidence formats"):
        load_evidence(evidence_file)
