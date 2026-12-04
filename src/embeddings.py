"""Lazy Sentence Transformers embedding adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class TextEncoder(Protocol):
    """Minimal interface used by the evidence index and its tests."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class ModelLoadError(RuntimeError):
    """Raised when an open-source model cannot be loaded or run."""


class SentenceTransformerEncoder:
    """Load a Sentence Transformer on first use to avoid startup downloads."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        cache_folder: str | None = "models/cache/huggingface",
    ) -> None:
        self.model_name = model_name
        self.cache_folder = cache_folder
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, cache_folder=self.cache_folder)
            except Exception as exc:
                raise ModelLoadError(
                    f"Could not load embedding model '{self.model_name}'. Check network access "
                    "or the local Hugging Face model cache."
                ) from exc
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        try:
            vectors = self._get_model().encode(
                list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vectors, dtype=np.float32)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Embedding model '{self.model_name}' failed to encode text.") from exc
