"""Tests for user-facing claim validation and submission behavior."""

import pytest

from src.ui_logic import MAX_CLAIM_LENGTH, submission_message, validate_claim


@pytest.mark.parametrize("claim", [None, 12, [], object()])
def test_validate_claim_rejects_non_strings(claim: object) -> None:
    assert validate_claim(claim) == "Enter your claim as text."


@pytest.mark.parametrize("claim", ["", " ", "\t\n"])
def test_validate_claim_rejects_empty_or_whitespace(claim: str) -> None:
    assert validate_claim(claim) == "Enter a claim before requesting an analysis."


def test_validate_claim_accepts_non_empty_claim() -> None:
    assert validate_claim("AI systems can make mistakes.") is None


def test_validate_claim_enforces_maximum_length() -> None:
    error = validate_claim("x" * (MAX_CLAIM_LENGTH + 1))

    assert error is not None
    assert f"{MAX_CLAIM_LENGTH:,}" in error


def test_submission_message_discloses_engine_is_unavailable() -> None:
    message = submission_message("AI systems can make mistakes.")

    assert "not implemented" in message
    assert "no evidence was retrieved" in message
    assert "no verdict was produced" in message


def test_submission_message_rejects_invalid_claim() -> None:
    with pytest.raises(ValueError, match="claim as text"):
        submission_message(None)


def test_submission_message_rejects_overly_long_claim() -> None:
    with pytest.raises(ValueError, match="characters or fewer"):
        submission_message("x" * (MAX_CLAIM_LENGTH + 1))
