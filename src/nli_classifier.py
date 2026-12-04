"""Open-source Hugging Face natural language inference classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class NLIError(RuntimeError):
    """Raised when an NLI model cannot be loaded or run reliably."""


@dataclass(frozen=True, slots=True)
class NLIResult:
    """Three-way NLI probabilities for an evidence premise and claim hypothesis."""

    label: str
    entailment: float
    contradiction: float
    neutral: float
    raw_label: str | None = None
    certainty_passed: bool = True
    prediction_margin: float = 1.0


class NLIClassifierProtocol(Protocol):
    def classify(self, claim: str, evidence: str) -> NLIResult: ...


class HuggingFaceNLIClassifier:
    """Run a local/open Hugging Face sequence classifier, loading weights lazily."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        *,
        predictor=None,
        min_probability: float = 0.60,
        min_margin: float = 0.15,
        cache_dir: str | None = "models/cache/huggingface",
    ) -> None:
        if not 0.0 <= min_probability <= 1.0:
            raise ValueError("NLI minimum probability must be between 0 and 1.")
        if not 0.0 <= min_margin <= 1.0:
            raise ValueError("NLI minimum prediction margin must be between 0 and 1.")
        self.model_name = model_name
        self.min_probability = min_probability
        self.min_margin = min_margin
        self.cache_dir = cache_dir
        self._tokenizer = None
        self._model = None
        self._predictor = predictor

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
            self._model.eval()
        except Exception as exc:
            raise NLIError(
                f"Could not load NLI model '{self.model_name}'. Check network access or the local "
                "Hugging Face model cache."
            ) from exc

    @staticmethod
    def _canonical_label(label: str) -> str:
        normalized = label.lower().replace("label_", "").strip()
        if "entail" in normalized:
            return "entailment"
        if "contradict" in normalized:
            return "contradiction"
        if "neutral" in normalized:
            return "neutral"
        raise NLIError(f"NLI model returned an unsupported class label: {label!r}")

    def classify(self, claim: str, evidence: str) -> NLIResult:
        """Classify evidence as premise relative to the claim as hypothesis."""
        if not isinstance(claim, str) or not claim.strip():
            raise NLIError("A non-empty claim is required for NLI classification.")
        if not isinstance(evidence, str) or not evidence.strip():
            raise NLIError("A non-empty evidence passage is required for NLI classification.")
        try:
            if self._predictor is not None:
                probabilities = self._predictor(evidence, claim)
            else:
                self._load()
                import torch

                inputs = self._tokenizer(
                    evidence,
                    claim,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                with torch.inference_mode():
                    logits = self._model(**inputs).logits[0]
                    values = torch.softmax(logits, dim=-1).cpu().tolist()
                id2label = self._model.config.id2label
                probabilities = {
                    self._canonical_label(id2label[index]): float(score)
                    for index, score in enumerate(values)
                }
            scores = {
                self._canonical_label(label): float(value)
                for label, value in probabilities.items()
            }
            required = {"entailment", "contradiction", "neutral"}
            if scores.keys() != required:
                raise NLIError("NLI model must return entailment, contradiction, and neutral scores.")
            if any(not 0.0 <= score <= 1.0 for score in scores.values()):
                raise NLIError("NLI model returned probabilities outside the [0, 1] range.")
            if abs(sum(scores.values()) - 1.0) > 0.02:
                raise NLIError("NLI model returned probabilities that do not sum to one.")
            ranked_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            raw_label, highest = ranked_scores[0]
            margin = highest - ranked_scores[1][1]
            certainty_passed = highest >= self.min_probability and margin >= self.min_margin
            label = raw_label if certainty_passed else "neutral"
            return NLIResult(
                label=label,
                raw_label=raw_label,
                certainty_passed=certainty_passed,
                prediction_margin=margin,
                **scores,
            )
        except NLIError:
            raise
        except Exception as exc:
            raise NLIError(f"NLI model '{self.model_name}' failed during inference.") from exc
