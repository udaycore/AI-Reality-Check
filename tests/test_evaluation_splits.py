"""Synthetic tests for reproducible and leakage-safe evaluation splits."""

from dataclasses import replace

import pytest

from evaluation.schema import (
    AnnotationJudgment,
    DatasetFamily,
    EvaluationExample,
    EvaluationSplit,
    FinalVerdict,
    AIDomain,
    EvidenceSource,
    GoldEvidence,
    NliLabel,
)
from evaluation.splits import (
    SplitValidationError,
    assign_reproducible_splits,
    normalize_claim,
    validate_split_leakage,
)
import evaluation.splits as split_module


def example(
    example_id: str,
    split: EvaluationSplit = EvaluationSplit.TRAIN,
    *,
    claim: str | None = None,
    source_id: str | None = None,
    document_id: str | None = None,
) -> EvaluationExample:
    annotations = (
        AnnotationJudgment("annotator-a", FinalVerdict.NOT_ENOUGH_EVIDENCE, "Synthetic fixture."),
        AnnotationJudgment("annotator-b", FinalVerdict.NOT_ENOUGH_EVIDENCE, "Synthetic fixture."),
    )
    sources = () if source_id is None else (
        EvidenceSource(source_id, "Synthetic source", f"https://example.org/{source_id}",
                       "synthetic-test", document_id=document_id),
    )
    return EvaluationExample(
        example_id=example_id,
        family=DatasetFamily.AI_SPECIFIC,
        split=split,
        claim=claim or f"Synthetic independent claim {example_id}.",
        domain=AIDomain.GENERATIVE_AI,
        verdict=FinalVerdict.NOT_ENOUGH_EVIDENCE,
        sources=sources,
        evidence=(),
        annotations=annotations,
    )


def test_normalized_claim_identity_handles_unicode_case_and_whitespace():
    assert normalize_claim("  Ａ Claim\n about AI ") == "a claim about ai"


@pytest.mark.parametrize(
    ("left", "right", "kind"),
    [
        (example("a", claim="Claim   about AI"), example("b", EvaluationSplit.TEST, claim="claim about ai"), "claim"),
        (example("a", source_id="source-x"), example("b", EvaluationSplit.TEST, source_id="SOURCE-X"), "source"),
        (example("a", source_id="source-a", document_id="doc-x"),
         example("b", EvaluationSplit.TEST, source_id="source-b", document_id="DOC-X"), "document"),
    ],
)
def test_cross_split_claim_document_or_source_overlap_is_rejected(left, right, kind):
    with pytest.raises(SplitValidationError, match=rf"leakage detected:.*{kind}"):
        validate_split_leakage([left, right])


def _with_evidence(item, *, source_id, evidence_id, text):
    return replace(
        item,
        sources=(EvidenceSource(
            source_id, "Synthetic source", f"https://example.org/{source_id}", "test"
        ),),
        evidence=(GoldEvidence(
            evidence_id, text, source_id, False, NliLabel.NEUTRAL
        ),),
    )


def test_cross_split_duplicate_evidence_identifiers_are_rejected():
    left = _with_evidence(
        example("evidence-left", claim="A claim about one synthetic subject."),
        source_id="source-left", evidence_id="shared-evidence-id", text="Left text.",
    )
    right = _with_evidence(
        example("evidence-right", EvaluationSplit.TEST,
                claim="A different assertion about another subject."),
        source_id="source-right", evidence_id="shared-evidence-id", text="Right text.",
    )
    with pytest.raises(SplitValidationError, match="evidence_id.*multiple splits"):
        validate_split_leakage([left, right])


def test_cross_split_exact_duplicate_evidence_text_is_rejected():
    text = "A synthetic evidence passage used only as a test fixture."
    left = _with_evidence(
        example("exact-left", claim="First unrelated synthetic claim."),
        source_id="source-left", evidence_id="evidence-left", text=text,
    )
    right = _with_evidence(
        example("exact-right", EvaluationSplit.TEST,
                claim="Second unrelated fictional claim."),
        source_id="source-right", evidence_id="evidence-right", text=text,
    )
    with pytest.raises(SplitValidationError, match="evidence_text.*multiple splits"):
        validate_split_leakage([left, right])


def test_near_duplicate_claims_and_evidence_are_rejected_across_splits():
    left = example("a", EvaluationSplit.TRAIN, claim="A model achieved 90 percent accuracy.")
    right = example("b", EvaluationSplit.TEST, claim="A model achieved 91 percent accuracy.")
    with pytest.raises(SplitValidationError, match="near-duplicate claim text"):
        validate_split_leakage([left, right])

    # Evidence IDs and sources are distinct, so text similarity is the detecting signal.
    from dataclasses import replace

    from evaluation.schema import GoldEvidence, NliLabel

    left = replace(
        left,
        evidence=(GoldEvidence("ev-a", "Published result was 90 percent accuracy.", "src-a", True,
                               NliLabel.ENTAILMENT),),
        sources=(EvidenceSource("src-a", "Synthetic A", "https://example.org/a", "test"),),
    )
    right = replace(
        right,
        evidence=(GoldEvidence("ev-b", "Published result was 91 percent accuracy.", "src-b", True,
                               NliLabel.ENTAILMENT),),
        sources=(EvidenceSource("src-b", "Synthetic B", "https://example.org/b", "test"),),
    )
    with pytest.raises(SplitValidationError, match="near-duplicate evidence text"):
        validate_split_leakage([left, right])


def test_same_group_within_one_split_is_allowed():
    validate_split_leakage([
        example("a", source_id="shared"),
        example("b", source_id="shared", claim="A different synthetic claim."),
    ])


def test_duplicate_example_identifiers_are_rejected():
    with pytest.raises(SplitValidationError, match="Duplicate example_id"):
        validate_split_leakage([example("same"), example("same", EvaluationSplit.TEST)])


def test_assignment_is_reproducible_and_populates_all_splits():
    values = [example(f"id-{index}", source_id=f"source-{index}") for index in range(12)]
    first = assign_reproducible_splits(values, seed=19)
    second = assign_reproducible_splits(values, seed=19)

    assert [item.split for item in first] == [item.split for item in second]
    assert {item.split for item in first} == set(EvaluationSplit)
    validate_split_leakage(first)


def test_assignment_is_independent_of_input_record_order():
    claims = [
        "Quantum chip benchmarks use a cryogenic resonator.",
        "Medical image models classify retinal scans.",
        "Robot arms manipulate warehouse packages.",
        "Language systems summarize court filings.",
        "Weather networks forecast tropical cyclones.",
        "AI tools translate endangered dialects.",
        "Vision software detects defects in steel.",
        "Neural controllers stabilize underwater drones.",
        "Speech models transcribe noisy train stations.",
        "Protein systems estimate molecular binding.",
        "Satellites classify agricultural field changes.",
        "Search assistants rank archival manuscripts.",
        "Autonomous cars navigate winter mountain roads.",
        "Factory sensors anticipate turbine maintenance.",
        "Digital tutors adapt geometry exercises.",
    ]
    values = [
        example(
            f"stable-{index}", source_id=f"stable-source-{index}", claim=claim
        )
        for index, claim in enumerate(claims)
    ]
    forward = assign_reproducible_splits(values, seed=2026)
    reversed_input = assign_reproducible_splits(list(reversed(values)), seed=2026)

    forward_map = {item.example_id: item.split for item in forward}
    reversed_map = {item.example_id: item.split for item in reversed_input}
    assert forward_map == reversed_map


def test_connected_claim_and_document_groups_never_cross_splits():
    values = [
        example("a", source_id="shared-source", claim="First synthetic claim."),
        example("b", source_id="shared-source", claim="Second synthetic claim."),
        example("c", source_id="source-c"),
        example("d", source_id="source-d"),
        example("e", source_id="source-e"),
    ]
    assigned = assign_reproducible_splits(values, seed=7)
    by_id = {item.example_id: item.split for item in assigned}
    assert by_id["a"] == by_id["b"]
    validate_split_leakage(assigned)


def test_assignment_keeps_near_duplicate_claims_in_one_split():
    values = [
        example("a", claim="A system achieved 90 percent accuracy.", source_id="s-a"),
        example("b", claim="A system achieved 91 percent accuracy.", source_id="s-b"),
        example("c", source_id="s-c"),
        example("d", source_id="s-d"),
    ]
    assigned = assign_reproducible_splits(values, seed=3)
    by_id = {item.example_id: item.split for item in assigned}
    assert by_id["a"] == by_id["b"]
    validate_split_leakage(assigned)


def test_assignment_rejects_averitec_and_invalid_seed_or_fractions():
    averitec = EvaluationExample(
        "av-1", DatasetFamily.AVERITEC, EvaluationSplit.TRAIN, "Synthetic claim.", None,
        FinalVerdict.NOT_ENOUGH_EVIDENCE, (), (), original_label="Not Enough Evidence",
    )
    with pytest.raises(SplitValidationError, match="only for AI-specific"):
        assign_reproducible_splits([averitec], seed=1)

    values = [example(f"id-{index}", source_id=f"s-{index}") for index in range(3)]
    with pytest.raises(SplitValidationError, match="seed must be an integer"):
        assign_reproducible_splits(values, seed=True)
    with pytest.raises(SplitValidationError, match="fractions must be positive and sum to 1"):
        assign_reproducible_splits(values, seed=1, train_fraction=0.8,
                                   validation_fraction=0.1, test_fraction=0.2)
    with pytest.raises(SplitValidationError, match="fractions must be finite"):
        assign_reproducible_splits(values, seed=1, train_fraction=float("nan"))
    with pytest.raises(SplitValidationError, match="similarity_threshold"):
        assign_reproducible_splits(values, seed=1, similarity_threshold=float("nan"))


def test_assignment_rejects_too_few_independent_groups():
    values = [example("a", source_id="shared"), example("b", source_id="shared")]
    with pytest.raises(SplitValidationError, match="At least three independent"):
        assign_reproducible_splits(values, seed=1)


def test_near_duplicate_candidate_filter_scales_on_synthetic_records(monkeypatch):
    original_matcher = split_module.SequenceMatcher
    ratio_checks = 0

    class CountingMatcher:
        def __init__(self, *args, **kwargs):
            nonlocal ratio_checks
            ratio_checks += 1
            self._matcher = original_matcher(*args, **kwargs)

        def quick_ratio(self):
            return self._matcher.quick_ratio()

        def ratio(self):
            return self._matcher.ratio()

    monkeypatch.setattr(split_module, "SequenceMatcher", CountingMatcher)
    values = [
        example(
            f"performance-{index}",
            EvaluationSplit.TRAIN if index % 2 else EvaluationSplit.TEST,
            claim=f"Synthetic item {index} " + chr(65 + index % 26) * (index * 15 + 1),
        )
        for index in range(240)
    ]

    validate_split_leakage(values)
    assert ratio_checks < len(values) * 10
