"""Normalize claim text and split multi-sentence submissions into claims."""

from __future__ import annotations

import re

from src.ui_logic import MAX_CLAIM_LENGTH

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_NON_TERMINAL_ABBREVIATIONS = {
    "dr.",
    "e.g.",
    "etc.",
    "i.e.",
    "jr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "vs.",
}


class ClaimProcessingError(ValueError):
    """Raised when claim text cannot be processed safely."""


def normalize_text(text: str) -> str:
    """Collapse whitespace and trim text without changing its wording."""
    if not isinstance(text, str):
        raise ClaimProcessingError("Claim text must be a string.")
    normalized = " ".join(text.split())
    if not normalized:
        raise ClaimProcessingError("Enter a claim before requesting an analysis.")
    if len(normalized) > MAX_CLAIM_LENGTH:
        raise ClaimProcessingError(f"Claims must be {MAX_CLAIM_LENGTH:,} characters or fewer.")
    return normalized


def extract_claims(text: str) -> list[str]:
    """Split a claim submission into sentence-sized checkable statements."""
    normalized = normalize_text(text)
    pieces: list[str] = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(normalized):
        prefix = normalized[start : boundary.start()].rstrip()
        last_word = prefix.rsplit(maxsplit=1)[-1].lower() if prefix else ""
        next_token = normalized[boundary.end() :].split(maxsplit=1)[0]
        initial = next_token[0] if next_token else ""
        acronym = re.fullmatch(r"(?:[a-z]\.){2,}", last_word)
        if (
            last_word in _NON_TERMINAL_ABBREVIATIONS
            or re.fullmatch(r"[a-z]\.", last_word)
            or (acronym and initial.islower())
        ):
            continue
        pieces.append(prefix)
        start = boundary.end()
    pieces.append(normalized[start:].strip())
    claims = [part.strip(" \t\r\n\"'“”‘’()") for part in pieces]
    return [claim for claim in claims if claim]
