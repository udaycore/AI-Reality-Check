"""Evidence-based verdict aggregation with conservative conflict handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

from src.evidence_retrieval import EvidenceHit
from src.nli_classifier import NLIClassifierProtocol, NLIError, NLIResult


class Verdict(StrEnum):
    SUPPORTED = "Supported by retrieved evidence"
    CONTRADICTED = "Contradicted by retrieved evidence"
    INSUFFICIENT = "Insufficient evidence"


@dataclass(frozen=True, slots=True)
class ClassifiedEvidence:
    hit: EvidenceHit
    classification: NLIResult
    subclaim: str = ""


@dataclass(frozen=True, slots=True)
class SubclaimResult:
    claim: str
    verdict: Verdict
    explanation: str
    evidence: tuple[ClassifiedEvidence, ...]


@dataclass(frozen=True, slots=True)
class VerificationResult:
    claim: str
    verdict: Verdict
    evidence: tuple[ClassifiedEvidence, ...]
    explanation: str
    subclaims: tuple[SubclaimResult, ...] = ()


class VerdictEngine:
    """Classify retrieved evidence and produce no result unsupported by sources."""

    def __init__(self, classifier: NLIClassifierProtocol) -> None:
        self.classifier = classifier

    def aggregate(self, claim: str, hits: Sequence[EvidenceHit]) -> VerificationResult:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("A non-empty claim is required.")
        if not hits:
            return VerificationResult(
                claim=claim,
                verdict=Verdict.INSUFFICIENT,
                evidence=(),
                explanation="No evidence was retrieved, so a verdict cannot be produced.",
            )

        classified = []
        try:
            for hit in hits:
                outcome = self.classifier.classify(claim, hit.evidence.text)
                classified.append(ClassifiedEvidence(hit, outcome, claim))
        except NLIError:
            raise
        except Exception as exc:
            raise NLIError("Could not classify retrieved evidence; no verdict was produced.") from exc

        labels = {
            item.classification.label if item.classification.certainty_passed else "neutral"
            for item in classified
        }
        if labels == {"entailment"}:
            verdict = Verdict.SUPPORTED
            explanation = "Retrieved evidence was classified as entailing the claim."
        elif labels == {"contradiction"}:
            verdict = Verdict.CONTRADICTED
            explanation = "Retrieved evidence was classified as contradicting the claim."
        else:
            verdict = Verdict.INSUFFICIENT
            directional = labels & {"entailment", "contradiction"}
            if directional == {"entailment", "contradiction"}:
                explanation = "Retrieved evidence conflicts; the result is inconclusive."
            elif any(not item.classification.certainty_passed for item in classified):
                explanation = "NLI prediction certainty was inadequate; the result is inconclusive."
            else:
                explanation = "Retrieved evidence was neutral or inconclusive for this claim."

        return VerificationResult(claim, verdict, tuple(classified), explanation)
