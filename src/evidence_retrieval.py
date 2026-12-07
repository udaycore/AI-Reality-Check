"""FAISS-backed semantic retrieval over explicitly loaded evidence records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np

from src.data_loader import Evidence
from src.embeddings import ModelLoadError, TextEncoder


class EvidenceRetrievalError(RuntimeError):
    """Raised when the evidence index cannot be built or queried."""


@dataclass(frozen=True, slots=True)
class EvidenceHit:
    """Retrieved source record and cosine similarity used for ranking only."""

    evidence: Evidence
    similarity: float


class EvidenceRetriever:
    """Build an in-memory FAISS inner-product index over normalized vectors."""

    def __init__(self, encoder: TextEncoder, *, min_similarity: float = 0.35) -> None:
        self._validate_threshold(min_similarity)
        self.encoder = encoder
        self.min_similarity = min_similarity
        self._index: faiss.IndexFlatIP | None = None
        self._evidence: list[Evidence] = []

    @staticmethod
    def _validate_threshold(threshold: float) -> None:
        if not np.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("Retrieval similarity threshold must be between -1.0 and 1.0.")

    @property
    def is_ready(self) -> bool:
        return self._index is not None and bool(self._evidence)

    def build(self, evidence: Sequence[Evidence]) -> None:
        if not evidence:
            raise EvidenceRetrievalError("No evidence records are available to index.")
        evidence_ids = [str(record.evidence_id) for record in evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise EvidenceRetrievalError("Evidence IDs must be unique before indexing.")
        vectors = self.encoder.encode([record.text for record in evidence])
        if vectors.ndim != 2 or vectors.shape[0] != len(evidence) or vectors.shape[1] == 0:
            raise EvidenceRetrievalError("The embedding model returned an invalid evidence matrix.")
        if not np.isfinite(vectors).all():
            raise EvidenceRetrievalError("The embedding model returned non-finite evidence vectors.")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._index = index
        self._evidence = list(evidence)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_similarity: float | None = None,
    ) -> list[EvidenceHit]:
        if not self.is_ready or self._index is None:
            raise EvidenceRetrievalError("Evidence has not been indexed.")
        if not isinstance(query, str) or not query.strip():
            raise EvidenceRetrievalError("A non-empty search query is required.")
        if top_k < 1:
            raise EvidenceRetrievalError("top_k must be at least 1.")
        threshold = self.min_similarity if min_similarity is None else min_similarity
        try:
            self._validate_threshold(threshold)
        except ValueError as exc:
            raise EvidenceRetrievalError(str(exc)) from exc
        try:
            vector = self.encoder.encode([query])
        except ModelLoadError:
            raise
        except Exception as exc:
            raise EvidenceRetrievalError("Could not encode the evidence search query.") from exc
        if vector.ndim != 2 or vector.shape != (1, self._index.d):
            raise EvidenceRetrievalError("The embedding model returned an invalid query vector.")
        if not np.isfinite(vector).all():
            raise EvidenceRetrievalError("The embedding model returned a non-finite query vector.")
        faiss.normalize_L2(vector)
        scores, indexes = self._index.search(vector, min(top_k, len(self._evidence)))
        hits = []
        for score, position in zip(scores[0], indexes[0], strict=True):
            if position < 0:
                continue
            score = float(score)
            if score >= threshold:
                hits.append(EvidenceHit(self._evidence[int(position)], score))
        return hits
