"""Offline tests for NLI label normalization and verdict aggregation."""

import pytest
import torch
from types import SimpleNamespace

from src.data_loader import Evidence
from src.config import VerificationSettings
from src.evidence_retrieval import EvidenceHit
from src.nli_classifier import HuggingFaceNLIClassifier, NLIError, NLIResult
from src.verdict_engine import ClassifiedEvidence, Verdict, VerdictEngine, VerificationResult
from src.verification_engine import ClaimVerificationEngine
from src.report_generator import create_report
from src.preprocessing import extract_claims


def hit(text: str, identifier: str) -> EvidenceHit:
    return EvidenceHit(Evidence(identifier, text, "Test source", f"https://example.org/{identifier}"), 0.8)


def result(label: str) -> NLIResult:
    scores = {
        "entailment": (0.9, 0.05, 0.05),
        "contradiction": (0.05, 0.9, 0.05),
        "neutral": (0.05, 0.05, 0.9),
    }
    entailment, contradiction, neutral = scores[label]
    return NLIResult(label, entailment, contradiction, neutral)


@pytest.mark.parametrize(
    "raw_label, expected",
    [("ENTAILMENT", "entailment"), ("CONTRADICTION", "contradiction"), ("neutral", "neutral")],
)
def test_hugging_face_classifier_returns_canonical_nli_labels(raw_label, expected) -> None:
    base_scores = {"entailment": 0.1, "contradiction": 0.1, "neutral": 0.1}
    base_scores[expected] = 0.8
    scores_with_raw_key = {raw_label: base_scores[expected]}
    scores_with_raw_key.update(
        {name: score for name, score in base_scores.items() if name != expected}
    )
    classifier = HuggingFaceNLIClassifier(
        predictor=lambda premise, hypothesis: scores_with_raw_key
    )

    output = classifier.classify("Claim", "Evidence")

    assert output.label == expected
    assert output.raw_label == expected


def test_low_certainty_prediction_is_downgraded_to_neutral() -> None:
    classifier = HuggingFaceNLIClassifier(
        predictor=lambda *_: {"entailment": 0.34, "contradiction": 0.33, "neutral": 0.33}
    )

    output = classifier.classify("Claim", "Evidence")

    assert output.label == "neutral"
    assert output.raw_label == "entailment"
    assert not output.certainty_passed


def test_small_prediction_margin_is_downgraded_to_neutral() -> None:
    classifier = HuggingFaceNLIClassifier(
        predictor=lambda *_: {"entailment": 0.55, "contradiction": 0.40, "neutral": 0.05},
        min_probability=0.5,
        min_margin=0.2,
    )

    output = classifier.classify("Claim", "Evidence")

    assert output.label == "neutral"
    assert output.prediction_margin == pytest.approx(0.15)
    assert not output.certainty_passed


def test_classifier_certainty_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="minimum probability"):
        HuggingFaceNLIClassifier(min_probability=1.1)
    with pytest.raises(ValueError, match="prediction margin"):
        HuggingFaceNLIClassifier(min_margin=-0.1)


def test_transformers_torch_inference_path_with_mocked_components(monkeypatch) -> None:
    import transformers

    calls = []

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(("tokenizer-load", model_name))
            return cls()

        def __call__(self, premise, hypothesis, **kwargs):
            calls.append(("tokenize", premise, hypothesis, kwargs))
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }

    class Model:
        config = SimpleNamespace(id2label={0: "entailment", 1: "contradiction", 2: "neutral"})

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(("model-load", model_name))
            return cls()

        def eval(self):
            calls.append(("eval",))
            return self

        def __call__(self, **inputs):
            calls.append(("inference", tuple(inputs)))
            return SimpleNamespace(logits=torch.tensor([[3.0, 0.0, 0.0]]))

    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizer)
    monkeypatch.setattr(transformers, "AutoModelForSequenceClassification", Model)
    classifier = HuggingFaceNLIClassifier("local-mock-model")

    output = classifier.classify("Claim hypothesis", "Evidence premise")

    assert output.label == "entailment"
    assert output.certainty_passed
    assert ("tokenizer-load", "local-mock-model") in calls
    assert ("model-load", "local-mock-model") in calls
    assert any(call[0] == "inference" for call in calls)


def test_verification_settings_thresholds_can_be_overridden() -> None:
    settings = VerificationSettings.from_environment(
        {
            "AI_RC_EVIDENCE_FILE": "local.jsonl",
            "AI_RC_MIN_SIMILARITY": "0.48",
            "AI_RC_NLI_MIN_PROBABILITY": "0.72",
            "AI_RC_NLI_MIN_MARGIN": "0.22",
            "AI_RC_TOP_K": "3",
        }
    )

    assert settings.evidence_file == "local.jsonl"
    assert settings.min_similarity == pytest.approx(0.48)
    assert settings.nli_min_probability == pytest.approx(0.72)
    assert settings.nli_min_margin == pytest.approx(0.22)
    assert settings.top_k == 3


def test_classifier_requires_all_three_probabilities() -> None:
    classifier = HuggingFaceNLIClassifier(predictor=lambda *_: {"entailment": 1.0})
    with pytest.raises(NLIError, match="must return"):
        classifier.classify("Claim", "Evidence")


def test_classifier_rejects_invalid_probability_values() -> None:
    classifier = HuggingFaceNLIClassifier(
        predictor=lambda *_: {"entailment": 1.2, "contradiction": -0.1, "neutral": -0.1}
    )
    with pytest.raises(NLIError, match="outside"):
        classifier.classify("Claim", "Evidence")


def test_classifier_handles_predictor_failure() -> None:
    def fail(*_):
        raise OSError("unavailable")

    classifier = HuggingFaceNLIClassifier(predictor=fail)
    with pytest.raises(NLIError, match="failed during inference"):
        classifier.classify("Claim", "Evidence")


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["entailment"], Verdict.SUPPORTED),
        (["contradiction"], Verdict.CONTRADICTED),
        (["neutral"], Verdict.INSUFFICIENT),
        (["entailment", "contradiction"], Verdict.INSUFFICIENT),
        (["entailment", "neutral"], Verdict.INSUFFICIENT),
    ],
)
def test_verdict_requires_retrieved_evidence_and_handles_conflict(labels, expected) -> None:
    class SequenceClassifier:
        def __init__(self):
            self.labels = iter(labels)

        def classify(self, claim, evidence):
            return result(next(self.labels))

    evidence_hits = [hit(f"Passage {index}", str(index)) for index in range(len(labels))]
    output = VerdictEngine(SequenceClassifier()).aggregate("Claim", evidence_hits)

    assert output.verdict == expected
    assert len(output.evidence) == len(labels)
    assert all(item.hit.evidence.url for item in output.evidence)


def test_verdict_with_no_retrieved_evidence_is_insufficient() -> None:
    output = VerdictEngine(HuggingFaceNLIClassifier(predictor=lambda *_: {})).aggregate("Claim", [])

    assert output.verdict == Verdict.INSUFFICIENT
    assert output.evidence == ()
    assert "No evidence was retrieved" in output.explanation


def test_uncertain_directional_prediction_cannot_support_verdict() -> None:
    class UncertainClassifier:
        def classify(self, claim, evidence):
            return NLIResult("entailment", 0.4, 0.3, 0.3, certainty_passed=False)

    output = VerdictEngine(UncertainClassifier()).aggregate("Claim", [hit("Passage", "one")])

    assert output.verdict == Verdict.INSUFFICIENT
    assert "certainty was inadequate" in output.explanation


def test_verdict_does_not_return_result_when_classifier_fails() -> None:
    class BrokenClassifier:
        def classify(self, claim, evidence):
            raise RuntimeError("model unavailable")

    with pytest.raises(NLIError, match="Could not classify"):
        VerdictEngine(BrokenClassifier()).aggregate("Claim", [hit("Passage", "one")])


def test_integrated_engine_retrieves_classifies_and_preserves_citation() -> None:
    import numpy as np

    class Encoder:
        def encode(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class Classifier:
        def classify(self, claim, evidence):
            return result("entailment")

    evidence_record = Evidence(
        "real-record", "Evidence passage for this claim.", "Test source", "https://example.org/source"
    )
    engine = ClaimVerificationEngine([evidence_record], encoder=Encoder(), classifier=Classifier())

    output = engine.verify("  A specific claim.  ")

    assert output.verdict == Verdict.SUPPORTED
    assert output.claim == "A specific claim."
    assert output.evidence[0].hit.evidence.url == "https://example.org/source"


def test_integrated_engine_requires_a_nonempty_evidence_corpus() -> None:
    with pytest.raises(ValueError, match="No evidence records"):
        ClaimVerificationEngine([], encoder=object(), classifier=object())


def test_integrated_engine_requires_valid_claim() -> None:
    import numpy as np

    class Encoder:
        def encode(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    engine = ClaimVerificationEngine(
        [Evidence("one", "Passage", "Source")],
        encoder=Encoder(),
        classifier=HuggingFaceNLIClassifier(predictor=lambda *_: {}),
    )
    with pytest.raises(ValueError, match="Enter a claim"):
        engine.verify(" \t ")


def test_report_generator_preserves_retrieved_source_metadata() -> None:
    evidence_hit = EvidenceHit(
        Evidence("source-id", "Passage", "Publisher", "https://example.org/page", {"date": "2024"}),
        0.77,
    )
    verification = VerificationResult(
        "Claim", Verdict.SUPPORTED, (ClassifiedEvidence(evidence_hit, result("entailment")),), "Supported."
    )

    report = create_report(verification)

    assert report.verdict == str(Verdict.SUPPORTED)
    assert report.evidence[0].url == "https://example.org/page"
    assert report.evidence[0].source == "Publisher"
    assert report.evidence[0].metadata == {"date": "2024"}


def test_claim_splitting_handles_abbreviations_and_decimal_numbers() -> None:
    claims = extract_claims(
        "Dr. Lee measured 3.14 units. A second statement cites the U.S. report. A third follows."
    )

    assert claims == [
        "Dr. Lee measured 3.14 units.",
        "A second statement cites the U.S. report.",
        "A third follows.",
    ]


def test_multi_sentence_claims_keep_independent_evidence_attribution() -> None:
    import numpy as np

    class Encoder:
        vectors = {
            "First record supports first claim.": [1.0, 0.0],
            "Second record contradicts second claim.": [0.0, 1.0],
            "First claim.": [1.0, 0.0],
            "Second claim.": [0.0, 1.0],
        }

        def encode(self, texts):
            return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)

    class ClaimAwareClassifier:
        def classify(self, claim, evidence):
            return result("entailment" if claim == "First claim." else "contradiction")

    corpus = [
        Evidence("first", "First record supports first claim.", "Source A", "https://a.example"),
        Evidence("second", "Second record contradicts second claim.", "Source B", "https://b.example"),
    ]
    engine = ClaimVerificationEngine(
        corpus,
        encoder=Encoder(),
        classifier=ClaimAwareClassifier(),
        min_similarity=0.5,
    )

    output = engine.verify("First claim. Second claim.")

    assert output.verdict == Verdict.INSUFFICIENT
    assert [item.claim for item in output.subclaims] == ["First claim.", "Second claim."]
    assert [item.verdict for item in output.subclaims] == [Verdict.SUPPORTED, Verdict.CONTRADICTED]
    assert [item.evidence[0].hit.evidence.evidence_id for item in output.subclaims] == [
        "first",
        "second",
    ]
    assert [item.evidence[0].subclaim for item in output.subclaims] == [
        "First claim.",
        "Second claim.",
    ]


def test_no_retrieved_evidence_for_any_subclaim_is_insufficient() -> None:
    import numpy as np

    class Encoder:
        def encode(self, texts):
            vectors = {
                "Unrelated passage.": [0.0, 1.0],
                "A claim without matching evidence.": [1.0, 0.0],
            }
            return np.asarray([vectors[text] for text in texts], dtype=np.float32)

    class NeverCalled:
        def classify(self, claim, evidence):
            raise AssertionError("Classifier must not receive filtered-out evidence")

    engine = ClaimVerificationEngine(
        [Evidence("other", "Unrelated passage.", "Source")],
        encoder=Encoder(),
        classifier=NeverCalled(),
        min_similarity=0.9,
    )

    output = engine.verify("A claim without matching evidence.")

    assert output.verdict == Verdict.INSUFFICIENT
    assert output.evidence == ()
    assert "No evidence was retrieved" in output.explanation
