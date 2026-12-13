"""Prepare transparent display data from a completed verification result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from src.verdict_engine import VerificationResult


@dataclass(frozen=True, slots=True)
class EvidenceReportItem:
    """A displayed NLI assessment with the original source attribution."""

    text: str
    relation: str
    source: str
    url: str | None
    metadata: dict[str, Any]
    subclaim: str = ""


@dataclass(frozen=True, slots=True)
class SubclaimReport:
    claim: str
    verdict: str
    explanation: str
    evidence: tuple[EvidenceReportItem, ...]


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Display-ready result containing no generated or inferred citations."""

    claim: str
    verdict: str
    explanation: str
    evidence: tuple[EvidenceReportItem, ...]
    subclaims: tuple[SubclaimReport, ...] = ()


def is_safe_source_url(url: str | None) -> bool:
    """Only allow absolute HTTP(S) URLs with a host to become clickable links."""
    if not isinstance(url, str) or not url or any(ord(char) < 32 for char in url):
        return False
    try:
        parsed = urlparse(url)
        return (
            parsed.scheme.lower() in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False


def create_report(result: VerificationResult) -> VerificationReport:
    """Create a presentation model solely from retrieved, classified records."""
    items = tuple(
        EvidenceReportItem(
            text=classified.hit.evidence.text,
            relation=classified.classification.label,
            source=classified.hit.evidence.source,
            url=classified.hit.evidence.url,
            metadata=dict(classified.hit.evidence.metadata),
            subclaim=classified.subclaim,
        )
        for classified in result.evidence
    )
    subclaims = tuple(
        SubclaimReport(
            claim=subclaim.claim,
            verdict=str(subclaim.verdict),
            explanation=subclaim.explanation,
            evidence=tuple(
                EvidenceReportItem(
                    text=classified.hit.evidence.text,
                    relation=classified.classification.label,
                    source=classified.hit.evidence.source,
                    url=classified.hit.evidence.url,
                    metadata=dict(classified.hit.evidence.metadata),
                    subclaim=classified.subclaim,
                )
                for classified in subclaim.evidence
            ),
        )
        for subclaim in result.subclaims
    )
    return VerificationReport(
        claim=result.claim,
        verdict=str(result.verdict),
        explanation=result.explanation,
        evidence=items,
        subclaims=subclaims,
    )
