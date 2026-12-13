"""Tests for evidence loading and provenance validation."""

import json
import hashlib

import pytest

import src.data_loader as evidence_loader
from src.data_loader import EvidenceDataError, load_evidence, load_evidence_snapshot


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


def test_load_csv_preserves_escaped_quotes_in_quoted_fields(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.csv"
    evidence_file.write_text(
        'text,source\n"The model said ""hello"".",Research group\n',
        encoding="utf-8",
    )

    [record] = load_evidence(evidence_file)

    assert record.text == 'The model said "hello".'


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


def test_malformed_jsonl_reports_physical_line_number(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text('\n{"text":"valid","source":"Source"}\n{broken json}\n', encoding="utf-8")

    with pytest.raises(EvidenceDataError, match=r"line 3: invalid JSON"):
        load_evidence(evidence_file)


def test_load_csv_rejects_extra_field_with_row_number(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.csv"
    evidence_file.write_text(
        "text,source\nFirst passage,First source\nSecond passage,Second source,unexpected\n",
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match=r"CSV row 2 has unexpected extra field"):
        load_evidence(evidence_file)


@pytest.mark.parametrize(
    "csv_contents, expected_row",
    [
        ('text,source\n"invalid"junk,Source\n', 1),
        ('text,source\n"unterminated,Source\n', 1),
    ],
)
def test_load_csv_rejects_malformed_quotes_with_row_number(
    tmp_path, csv_contents, expected_row
) -> None:
    evidence_file = tmp_path / "malformed.csv"
    evidence_file.write_text(csv_contents, encoding="utf-8")

    with pytest.raises(EvidenceDataError, match=rf"CSV row {expected_row} is malformed"):
        load_evidence(evidence_file)


def test_load_csv_missing_required_field_reports_row_number(tmp_path) -> None:
    evidence_file = tmp_path / "missing-field.csv"
    evidence_file.write_text(
        "text,source\nValid passage,Source\n,Missing text\n",
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match=r"Evidence row 2 must have non-empty text"):
        load_evidence(evidence_file)


@pytest.mark.parametrize("evidence_id", [None, "", " \t ", True, [], {}])
def test_load_evidence_rejects_empty_or_invalid_explicit_ids(
    tmp_path, evidence_id
) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(
        json.dumps({"id": evidence_id, "text": "Text", "source": "Source"}),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match="evidence ID"):
        load_evidence(evidence_file)


def test_load_evidence_rejects_duplicate_normalized_ids(tmp_path) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(
        "\n".join(
            [
                json.dumps({"id": 7, "text": "First", "source": "Source"}),
                json.dumps({"evidence_id": "7", "text": "Second", "source": "Source"}),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match=r"row 2 has duplicate evidence ID '7'"):
        load_evidence(evidence_file)


def test_load_evidence_rejects_oversize_file_before_parsing(tmp_path, monkeypatch) -> None:
    assert evidence_loader.MAX_EVIDENCE_FILE_BYTES == 50 * 1024 * 1024
    evidence_file = tmp_path / "too-large.jsonl"
    with evidence_file.open("wb") as handle:
        handle.truncate(evidence_loader.MAX_EVIDENCE_FILE_BYTES + 1)
    monkeypatch.setattr(
        evidence_loader,
        "_iter_evidence_rows",
        lambda *_args, **_kwargs: pytest.fail("oversized content must not be parsed"),
    )

    with pytest.raises(EvidenceDataError, match="50 MiB limit"):
        load_evidence(evidence_file)


def test_load_evidence_accepts_file_exactly_at_size_limit(tmp_path, monkeypatch) -> None:
    row = json.dumps({"text": "Text", "source": "Source"})
    limit = len(row.encode("utf-8")) + 9
    monkeypatch.setattr(evidence_loader, "MAX_EVIDENCE_FILE_BYTES", limit)
    evidence_file = tmp_path / "at-limit.jsonl"
    evidence_file.write_bytes(row.encode("utf-8") + b" " * (limit - len(row)))

    [record] = load_evidence(evidence_file)

    assert evidence_file.stat().st_size == limit
    assert record.text == "Text"


@pytest.mark.parametrize("mutation", ["replace", "modify"])
def test_evidence_snapshot_preserves_captured_bytes_after_path_changes(tmp_path, mutation) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    original = b'{"text":"Captured passage","source":"Source"}\n'
    evidence_file.write_bytes(original)

    snapshot = load_evidence_snapshot(evidence_file)
    if mutation == "replace":
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_text(
            '{"text":"Replacement passage","source":"Source"}\n', encoding="utf-8"
        )
        replacement.replace(evidence_file)
    else:
        evidence_file.write_text(
            '{"text":"In-place modification","source":"Source"}\n', encoding="utf-8"
        )

    assert snapshot.sha256 == hashlib.sha256(original).hexdigest()
    assert [record.text for record in snapshot.records] == ["Captured passage"]


def test_evidence_snapshot_size_boundary_is_enforced_before_parsing(tmp_path, monkeypatch) -> None:
    row = json.dumps({"text": "Text", "source": "Source"}).encode("utf-8")
    limit = len(row) + 4
    monkeypatch.setattr(evidence_loader, "MAX_EVIDENCE_FILE_BYTES", limit)
    evidence_file = tmp_path / "at-limit.jsonl"
    evidence_file.write_bytes(row + b" " * (limit - len(row)))

    [record] = load_evidence_snapshot(evidence_file).records
    assert record.text == "Text"

    evidence_file.write_bytes(row + b" " * (limit - len(row) + 1))
    with pytest.raises(EvidenceDataError, match="50 MiB limit"):
        load_evidence_snapshot(evidence_file)


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "   ",
        "https://publisher.example/report",
        "http://publisher.example/report",
    ],
)
def test_load_evidence_accepts_optional_or_valid_http_source_urls(tmp_path, url) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    row = {"text": "Text", "source": "Source", "url": url}
    evidence_file.write_text(json.dumps(row), encoding="utf-8")

    [record] = load_evidence(evidence_file)

    assert record.url == (url.strip() or None if isinstance(url, str) else None)


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "file:///tmp/source",
        "https:///missing-host",
        "https://bad host.example/page",
        "https://publisher.example:invalid/page",
    ],
)
def test_load_evidence_rejects_invalid_source_urls(tmp_path, url) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(
        json.dumps({"text": "Text", "source": "Source", "url": url}),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match="invalid URL"):
        load_evidence(evidence_file)


@pytest.mark.parametrize(
    "url",
    [
        "https://user@publisher.example/report",
        "https://:password@publisher.example/report",
        "https://user:password@publisher.example/report",
        "http://user@publisher.example/report",
        "http://:password@publisher.example/report",
        "http://user:password@publisher.example/report",
    ],
)
def test_load_evidence_rejects_urls_with_embedded_user_information(tmp_path, url) -> None:
    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text(
        json.dumps({"text": "Text", "source": "Source", "url": url}),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceDataError, match="invalid URL") as error:
        load_evidence(evidence_file)

    assert "password" not in str(error.value).lower()
    assert "user@" not in str(error.value).lower()
