"""Coordinate local evidence retrieval and NLI into an auditable result."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.data_loader import Evidence, load_evidence
from src.embeddings import SentenceTransformerEncoder, TextEncoder
from src.evidence_retrieval import EvidenceHit, EvidenceRetriever
from src.nli_classifier import HuggingFaceNLIClassifier, NLIClassifierProtocol
from src.preprocessing import extract_claims, normalize_text
from src.verdict_engine import (
    ClassifiedEvidence,
    SubclaimResult,
    Verdict,
    VerdictEngine,
    VerificationResult,
)


class ClaimVerificationEngine:
    """Index a supplied evidence collection and verify claims against it."""

    def __init__(
        self,
        evidence: Sequence[Evidence],
        *,
        encoder: TextEncoder | None = None,
        classifier: NLIClassifierProtocol | None = None,
        top_k: int = 5,
        min_similarity: float = 0.35,
        nli_min_probability: float = 0.60,
        nli_min_margin: float = 0.15,
    ) -> None:
        if not evidence:
            raise ValueError("No evidence records are available. Add sourced records before analysis.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        self.evidence = list(evidence)
        self.retriever = EvidenceRetriever(
            encoder if encoder is not None else SentenceTransformerEncoder(),
            min_similarity=min_similarity,
        )
        self.retriever.build(self.evidence)
        self.verdict_engine = VerdictEngine(
            classifier
            if classifier is not None
            else HuggingFaceNLIClassifier(
                min_probability=nli_min_probability,
                min_margin=nli_min_margin,
            )
        )
        self.top_k = top_k

    @classmethod
    def from_file(
        cls,
        evidence_path: str | Path,
        *,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        top_k: int = 5,
        min_similarity: float = 0.35,
        nli_min_probability: float = 0.60,
        nli_min_margin: float = 0.15,
    ) -> ClaimVerificationEngine:
        records = load_evidence(evidence_path)
        return cls.from_records(
            records,
            embedding_model=embedding_model,
            nli_model=nli_model,
            top_k=top_k,
            min_similarity=min_similarity,
            nli_min_probability=nli_min_probability,
            nli_min_margin=nli_min_margin,
        )

    @classmethod
    def from_records(
        cls,
        records: Sequence[Evidence],
        *,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        top_k: int = 5,
        min_similarity: float = 0.35,
        nli_min_probability: float = 0.60,
        nli_min_margin: float = 0.15,
    ) -> ClaimVerificationEngine:
        """Build an engine from already validated records without reopening a file."""
        return cls(
            records,
            encoder=SentenceTransformerEncoder(embedding_model),
            classifier=HuggingFaceNLIClassifier(
                nli_model,
                min_probability=nli_min_probability,
                min_margin=nli_min_margin,
            ),
            top_k=top_k,
            min_similarity=min_similarity,
            nli_min_probability=nli_min_probability,
            nli_min_margin=nli_min_margin,
        )

    def verify(self, claim: str) -> VerificationResult:
        """Retrieve and classify evidence for each extracted claim statement."""
        normalized = normalize_text(claim)
        claim_parts = extract_claims(normalized)
        outcomes: list[VerificationResult] = []
        for claim_part in claim_parts:
            hits: list[EvidenceHit] = self.retriever.search(claim_part, top_k=self.top_k)
            outcomes.append(self.verdict_engine.aggregate(claim_part, hits))

        all_evidence: list[ClassifiedEvidence] = [
            item for outcome in outcomes for item in outcome.evidence
        ]
        if not all_evidence:
            verdict = Verdict.INSUFFICIENT
            explanation = "No evidence was retrieved, so a verdict cannot be produced."
        elif all(outcome.verdict == Verdict.SUPPORTED for outcome in outcomes):
            verdict = Verdict.SUPPORTED
            explanation = "Retrieved evidence was classified as entailing each extracted claim."
        elif all(outcome.verdict == Verdict.CONTRADICTED for outcome in outcomes):
            verdict = Verdict.CONTRADICTED
            explanation = "Retrieved evidence was classified as contradicting each extracted claim."
        else:
            verdict = Verdict.INSUFFICIENT
            explanation = (
                "At least one extracted claim had neutral, conflicting, or inconclusive evidence; "
                "the overall result is insufficient."
            )

        subclaim_results = tuple(
            SubclaimResult(
                claim=outcome.claim,
                verdict=outcome.verdict,
                explanation=outcome.explanation,
                evidence=outcome.evidence,
            )
            for outcome in outcomes
        )
        return VerificationResult(
            normalized,
            verdict,
            tuple(all_evidence),
            explanation,
            subclaims=subclaim_results,
        )
