"""Synthetic hand-calculated tests for annotation-quality reporting."""

import pytest

from evaluation.annotation_quality import AnnotationQualityError, annotation_quality_report
from evaluation.schema import (
    AIDomain,
    AnnotationAdjudication,
    AnnotationJudgment,
    DatasetFamily,
    EvaluationExample,
    EvaluationSplit,
    EvidenceJudgment,
    EvidenceSource,
    FinalVerdict,
    GoldEvidence,
    SubclaimAnnotation,
)


def _source() -> EvidenceSource:
    return EvidenceSource(
        "source-1", "Synthetic source", "https://example.org/synthetic", "test fixture"
    )


def _example(example_id: str, left, right, **overrides) -> EvaluationExample:
    values = {
        "example_id": example_id,
        "family": DatasetFamily.AI_SPECIFIC,
        "split": EvaluationSplit.TRAIN,
        "claim": f"Synthetic claim {example_id}.",
        "domain": AIDomain.GENERATIVE_AI,
        "verdict": FinalVerdict.SUPPORTED,
        "sources": (_source(),),
        "evidence": (GoldEvidence("e-1", "Synthetic passage", "source-1", True, "entailment"),),
        "annotations": (left, right),
    }
    values.update(overrides)
    return EvaluationExample(**values)


def _annotation(annotator: str, verdict, **overrides) -> AnnotationJudgment:
    values = {
        "annotator_id": annotator,
        "verdict": verdict,
        "justification": "Synthetic annotation for this unit test.",
        "evidence_ids": ("e-1",),
        "subclaim_evidence": (),
    }
    values.update(overrides)
    return AnnotationJudgment(**values)


def test_verdict_raw_agreement_and_kappa_match_hand_calculation() -> None:
    labels = (
        (FinalVerdict.SUPPORTED, FinalVerdict.SUPPORTED),
        (FinalVerdict.SUPPORTED, FinalVerdict.REFUTED),
        (FinalVerdict.REFUTED, FinalVerdict.REFUTED),
        (FinalVerdict.NOT_ENOUGH_EVIDENCE, FinalVerdict.CONFLICTING_EVIDENCE),
    )
    examples = tuple(
        _example(
            f"synthetic-{index}",
            _annotation("ann-a", a),
            _annotation("ann-b", b),
            verdict=None,
        )
        for index, (a, b) in enumerate(labels)
    )
    verdicts = annotation_quality_report(examples)["verdict_agreement"]

    assert verdicts["paired_sample_size"] == 4
    assert verdicts["raw_agreement"]["value"] == pytest.approx(0.5)
    assert verdicts["expected_agreement"] == pytest.approx(0.25)
    assert verdicts["cohens_kappa"]["value"] == pytest.approx(1 / 3)
    assert verdicts["class_counts_by_annotator"]["ann-a"] == {
        "Supported": 2,
        "Refuted": 1,
        "Not Enough Evidence": 1,
        "Conflicting Evidence": 0,
    }


def test_missing_annotation_slots_and_missing_verdicts_are_counted_not_scored() -> None:
    examples = (
        _example("synthetic-missing-slot", _annotation("ann-a", FinalVerdict.SUPPORTED), None,
                 annotations=(_annotation("ann-a", FinalVerdict.SUPPORTED),)),
        _example("synthetic-missing-verdict", _annotation("ann-a", None), _annotation("ann-b", FinalVerdict.SUPPORTED)),
    )
    report = annotation_quality_report(examples)["verdict_agreement"]

    assert report["paired_sample_size"] == 0
    assert report["missing_annotation_slots"] == 1
    assert report["missing_verdict_pairs"] == 2
    assert report["raw_agreement"]["value"] is None
    assert report["cohens_kappa"]["value"] is None
    assert report["cohens_kappa"]["reason"]


def test_undefined_kappa_explains_zero_denominator_for_constant_ratings() -> None:
    examples = tuple(
        _example(f"synthetic-constant-{index}", _annotation("ann-a", FinalVerdict.SUPPORTED),
                 _annotation("ann-b", FinalVerdict.SUPPORTED))
        for index in range(3)
    )
    kappa = annotation_quality_report(examples)["verdict_agreement"]["cohens_kappa"]

    assert kappa["value"] is None
    assert "expected agreement is 1.0" in kappa["reason"]


def test_evidence_selection_relevance_nli_and_subclaim_disagreements_are_separate() -> None:
    first = _annotation(
        "ann-a",
        FinalVerdict.NOT_ENOUGH_EVIDENCE,
        evidence_ids=("e-1",),
        subclaim_evidence=(("sub-1", "e-1"),),
        evidence_judgments=(EvidenceJudgment("e-1", "sub-1", True, "entailment"),),
    )
    second = _annotation(
        "ann-b",
        FinalVerdict.NOT_ENOUGH_EVIDENCE,
        evidence_ids=(),
        subclaim_evidence=(),
        evidence_judgments=(EvidenceJudgment("e-1", "sub-1", False, "neutral"),),
    )
    from evaluation.schema import SubclaimAnnotation

    example = _example(
        "synthetic-evidence-disagreement",
        first,
        second,
        verdict=FinalVerdict.NOT_ENOUGH_EVIDENCE,
        subclaims=(SubclaimAnnotation("sub-1", "Synthetic subclaim", FinalVerdict.SUPPORTED, ("e-1",)),),
        adjudication=AnnotationAdjudication(
            "ann-c",
            "Synthetic adjudication record for this unit test.",
            evidence_ids=("e-1",),
            subclaim_evidence=(("sub-1", "e-1"),),
            evidence_judgments=(EvidenceJudgment("e-1", "sub-1", True, "entailment"),),
        ),
    )
    report = annotation_quality_report((example,))["evidence_level_agreement"]

    assert report["evidence_selection"]["comparisons"] == 1
    assert report["evidence_selection"]["disagreement_rate"]["value"] == 1.0
    assert report["relevance"]["disagreements"] == 1
    assert report["nli"]["disagreements"] == 1
    assert report["subclaim_assignment"]["disagreements"] == 1


def test_missing_evidence_judgments_are_reported_as_missing() -> None:
    example = _example(
        "synthetic-missing-evidence-judgment",
        _annotation("ann-a", FinalVerdict.SUPPORTED, evidence_judgments=None),
        _annotation("ann-b", FinalVerdict.SUPPORTED, evidence_judgments=()),
    )
    report = annotation_quality_report((example,))["evidence_level_agreement"]

    assert report["relevance"]["comparisons"] == 0
    assert report["relevance"]["missing_comparisons"] == 1
    assert report["relevance"]["disagreement_rate"]["value"] is None


def test_missing_annotator_slot_counts_each_expected_evidence_subclaim_pair() -> None:
    example = _example(
        "synthetic-one-missing-slot",
        _annotation("ann-a", FinalVerdict.SUPPORTED),
        None,
        annotations=(_annotation("ann-a", FinalVerdict.SUPPORTED),),
        subclaims=(SubclaimAnnotation("sub-1", "Synthetic subclaim", FinalVerdict.SUPPORTED, ("e-1",)),),
    )
    report = annotation_quality_report((example,))["evidence_level_agreement"]

    assert report["relevance"]["missing_comparisons"] == 1
    assert report["nli"]["missing_comparisons"] == 1
    assert report["evidence_selection"]["missing_comparisons"] == 1
    assert report["subclaim_assignment"]["missing_comparisons"] == 1


def test_missing_annotators_count_cartesian_evidence_subclaim_comparisons() -> None:
    sources = (
        _source(),
        EvidenceSource("source-2", "Synthetic source 2", "https://example.org/synthetic-2", "test fixture"),
    )
    evidence = (
        GoldEvidence("e-1", "Synthetic passage 1", "source-1", True, "entailment"),
        GoldEvidence("e-2", "Synthetic passage 2", "source-2", True, "neutral"),
    )
    subclaims = (
        SubclaimAnnotation("sub-1", "Synthetic subclaim 1", FinalVerdict.SUPPORTED, ("e-1",)),
        SubclaimAnnotation("sub-2", "Synthetic subclaim 2", FinalVerdict.SUPPORTED, ("e-2",)),
    )
    example = _example(
        "synthetic-multiple-missing-pairs",
        None,
        None,
        annotations=(),
        sources=sources,
        evidence=evidence,
        subclaims=subclaims,
    )
    report = annotation_quality_report((example,))["evidence_level_agreement"]

    assert report["relevance"]["missing_comparisons"] == 4
    assert report["nli"]["missing_comparisons"] == 4
    assert report["evidence_selection"]["missing_comparisons"] == 1
    assert report["subclaim_assignment"]["missing_comparisons"] == 1


def test_annotation_quality_accepts_ai_specific_records_only() -> None:
    ai_example = _example(
        "synthetic-ai-family",
        _annotation("ann-a", FinalVerdict.SUPPORTED),
        _annotation("ann-b", FinalVerdict.SUPPORTED),
    )
    assert annotation_quality_report((ai_example,))["records_total"] == 1

    averitec_example = _example(
        "synthetic-averitec-family",
        _annotation("ann-a", FinalVerdict.SUPPORTED),
        _annotation("ann-b", FinalVerdict.SUPPORTED),
        family=DatasetFamily.AVERITEC,
        domain=None,
        original_label="Supported",
    )
    with pytest.raises(AnnotationQualityError, match="AI-specific EvaluationExample"):
        annotation_quality_report((averitec_example,))
    with pytest.raises(AnnotationQualityError, match="AI-specific EvaluationExample"):
        annotation_quality_report((ai_example, averitec_example))
