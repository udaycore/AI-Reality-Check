"""Environment-backed runtime settings for the local verification pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class VerificationSettings:
    evidence_file: str
    embedding_model: str
    nli_model: str
    top_k: int = 5
    min_similarity: float = 0.35
    nli_min_probability: float = 0.60
    nli_min_margin: float = 0.15

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> VerificationSettings:
        values = os.environ if environ is None else environ
        try:
            top_k = int(values.get("AI_RC_TOP_K", "5"))
            min_similarity = float(values.get("AI_RC_MIN_SIMILARITY", "0.35"))
            nli_min_probability = float(values.get("AI_RC_NLI_MIN_PROBABILITY", "0.60"))
            nli_min_margin = float(values.get("AI_RC_NLI_MIN_MARGIN", "0.15"))
        except ValueError as exc:
            raise ValueError("Verification threshold settings must be valid numbers.") from exc
        if top_k < 1:
            raise ValueError("AI_RC_TOP_K must be at least 1.")
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError("AI_RC_MIN_SIMILARITY must be between -1 and 1.")
        if not 0.0 <= nli_min_probability <= 1.0:
            raise ValueError("AI_RC_NLI_MIN_PROBABILITY must be between 0 and 1.")
        if not 0.0 <= nli_min_margin <= 1.0:
            raise ValueError("AI_RC_NLI_MIN_MARGIN must be between 0 and 1.")
        return cls(
            evidence_file=values.get("AI_RC_EVIDENCE_FILE", "data/processed/evidence.jsonl"),
            embedding_model=values.get(
                "AI_RC_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            nli_model=values.get(
                "AI_RC_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
            ),
            top_k=top_k,
            min_similarity=min_similarity,
            nli_min_probability=nli_min_probability,
            nli_min_margin=nli_min_margin,
        )
