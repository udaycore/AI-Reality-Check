"""Synthetic structural fixtures for evaluation-schema validation only."""

import pytest

from evaluation.schema import (
    AVERI_TEC_LABEL_MAP,
    AIDomain,
    AnnotationAdjudication,
    AnnotationJudgment,
    DatasetFamily,
    DatasetManifest,
    EligibilityStatus,
    EvaluationExample,
    EvaluationSchemaError,
    EvaluationSplit,
    EvidenceSource,
    EvidenceJudgment,
    FinalVerdict,
    GoldEvidence,
    NliLabel,
    SubclaimAnnotation,
    require_disagreement_adjudication,
)


def make_source(**overrides) -> EvidenceSource:
    values = {
        "source_id": "source-1",
        "source_name": "Synthetic schema fixture source",
        "url": "https://example.invalid/source",
        "license": "CC BY 4.0",
        "document_id": "doc-1",
        "publication_date": "2024-01-01",
    }
    values.update(overrides)
    return EvidenceSource(**values)


def make_evidence(**overrides) -> GoldEvidence:
    values = {
        "evidence_id": "evidence-1",
        "text": "Synthetic passage used only to exercise schema validation.",
        "source_id": "source-1",
        "relevant_to_claim": True,
        "nli_label": NliLabel.ENTAILMENT,
    }
    values.update(overrides)
    return GoldEvidence(**values)


def make_annotation(annotator_id: str, verdict=FinalVerdict.SUPPORTED, **overrides):
    values = {
        "annotator_id": annotator_id,
        "verdict": verdict,
        "justification": "Synthetic justification used only to test the schema.",
        "evidence_ids": ("evidence-1",),
        "subclaim_evidence": (("subclaim-1", "evidence-1"),),
    }
    values.update(overrides)
    return AnnotationJudgment(**values)


def make_ai_example(**overrides) -> EvaluationExample:
    values = {
        "example_id": "synthetic-ai-example",
        "family": DatasetFamily.AI_SPECIFIC,
        "split": EvaluationSplit.TRAIN,
        "claim": "Synthetic claim for schema tests only.",
        "domain": AIDomain.GENERATIVE_AI,
        "verdict": FinalVerdict.SUPPORTED,
        "sources": (make_source(),),
        "evidence": (make_evidence(),),
        "subclaims": (
            SubclaimAnnotation(
                "subclaim-1",
                "Synthetic sub-claim for schema tests only.",
                FinalVerdict.SUPPORTED,
                ("evidence-1",),
            ),
        ),
        "annotations": (
            make_annotation("annotator-a"),
            make_annotation("annotator-b"),
        ),
    }
    values.update(overrides)
    return EvaluationExample(**values)


def test_manifest_requires_dataset_provenance_and_accepts_valid_hash() -> None:
    manifest = DatasetManifest(
        dataset_id="ai-pilot",
        family=DatasetFamily.AI_SPECIFIC,
        version="pilot-1",
        license="See per-record source terms",
        citation="AI Reality Check annotation protocol",
        source_url="https://example.org/evaluation-protocol",
        sha256="a" * 64,
    )

    assert manifest.sha256 == "a" * 64


def test_averitec_original_label_mapping_is_explicit_and_preserved() -> None:
    assert AVERI_TEC_LABEL_MAP["Conflicting Evidence/Cherry-picking"] == (
        FinalVerdict.CONFLICTING_EVIDENCE
    )
    example = EvaluationExample(
        example_id="synthetic-averitec-schema-record",
        family=DatasetFamily.AVERITEC,
        split=EvaluationSplit.VALIDATION,
        claim="Synthetic benchmark claim for schema tests only.",
        domain=None,
        verdict=FinalVerdict.CONFLICTING_EVIDENCE,
        sources=(make_source(),),
        evidence=(make_evidence(nli_label=NliLabel.NEUTRAL),),
        original_label="Conflicting Evidence/Cherry-picking",
    )

    assert example.original_label == "Conflicting Evidence/Cherry-picking"
    assert AVERI_TEC_LABEL_MAP[example.original_label] == example.verdict


@pytest.mark.parametrize("source_label", AVERI_TEC_LABEL_MAP)
def test_averitec_each_original_label_has_a_project_mapping(source_label) -> None:
    assert AVERI_TEC_LABEL_MAP[source_label] in FinalVerdict


def test_averitec_requires_its_original_label_and_matching_project_mapping() -> None:
    with pytest.raises(EvaluationSchemaError, match="original dataset labels"):
        EvaluationExample(
            "x", DatasetFamily.AVERITEC, EvaluationSplit.TEST, "Claim", None,
            FinalVerdict.SUPPORTED, (make_source(),), (make_evidence(),),
        )

    with pytest.raises(EvaluationSchemaError, match="must match"):
        EvaluationExample(
            "x", DatasetFamily.AVERITEC, EvaluationSplit.TEST, "Claim", None,
            FinalVerdict.REFUTED, (make_source(),), (make_evidence(),), original_label="Supported",
        )


def test_ai_specific_example_preserves_missing_annotation_slots() -> None:
    partial = make_ai_example(annotations=(make_annotation("annotator-a"),))
    assert len(partial.annotations) == 1

    with pytest.raises(EvaluationSchemaError, match="unique"):
        make_ai_example(
            annotations=(make_annotation("same-id"), make_annotation("same-id"))
        )


def test_ai_specific_disagreement_requires_independent_adjudication() -> None:
    annotations = (
        make_annotation("annotator-a", FinalVerdict.SUPPORTED),
        make_annotation("annotator-b", FinalVerdict.REFUTED),
    )
    unresolved = make_ai_example(annotations=annotations)
    with pytest.raises(EvaluationSchemaError, match="requires third-person adjudication"):
        require_disagreement_adjudication(unresolved)

    resolved = make_ai_example(
        verdict=FinalVerdict.CONFLICTING_EVIDENCE,
        annotations=annotations,
        adjudicator_id="adjudicator-c",
        adjudication_justification="Synthetic adjudication rationale for this schema test.",
    )
    assert resolved.verdict == FinalVerdict.CONFLICTING_EVIDENCE


def test_adjudicator_must_not_be_one_of_the_independent_annotators() -> None:
    with pytest.raises(EvaluationSchemaError, match="independent"):
        make_ai_example(
            annotations=(
                make_annotation("annotator-a", FinalVerdict.SUPPORTED),
                make_annotation("annotator-b", FinalVerdict.REFUTED),
            ),
            adjudicator_id="annotator-a",
            adjudication_justification="Synthetic adjudication rationale.",
        )


def test_ai_agreement_requires_final_verdict_to_match_and_no_adjudication_fields() -> None:
    with pytest.raises(EvaluationSchemaError, match="must match"):
        make_ai_example(verdict=FinalVerdict.REFUTED)
    with pytest.raises(EvaluationSchemaError, match="defined disagreement"):
        make_ai_example(adjudicator_id="someone")


def test_evaluation_example_rejects_duplicate_ids_and_broken_references() -> None:
    with pytest.raises(EvaluationSchemaError, match="source_ids values must be unique"):
        make_ai_example(sources=(make_source(), make_source()))

    with pytest.raises(EvaluationSchemaError, match="unknown source"):
        make_ai_example(evidence=(make_evidence(source_id="missing"),))

    bad_subclaim = SubclaimAnnotation(
        "subclaim-1", "A synthetic subclaim.", FinalVerdict.SUPPORTED, ("missing",)
    )
    with pytest.raises(EvaluationSchemaError, match="unknown evidence"):
        make_ai_example(subclaims=(bad_subclaim,))


def test_annotations_require_known_evidence_and_subclaims() -> None:
    bad_annotation = make_annotation(
        "annotator-a", evidence_ids=("missing",), subclaim_evidence=(("missing-subclaim", "missing"),)
    )
    with pytest.raises(EvaluationSchemaError, match="unknown evidence or sub-claims"):
        make_ai_example(
            annotations=(bad_annotation, make_annotation("annotator-b"))
        )


def test_source_url_date_and_manifest_hash_are_validated() -> None:
    with pytest.raises(EvaluationSchemaError, match="HTTP or HTTPS"):
        make_source(url="javascript:alert(1)")
    with pytest.raises(EvaluationSchemaError, match="ISO format"):
        make_source(publication_date="yesterday")

    with pytest.raises(EvaluationSchemaError, match="64 hexadecimal"):
        DatasetManifest(
            "averitec",
            DatasetFamily.AVERITEC,
            "version-1",
            "CC BY-NC 4.0",
            "Synthetic manifest citation for schema test.",
            "https://example.org/averitec",
            sha256="not-a-hash",
        )


def test_averitec_manifest_requires_approved_license_record() -> None:
    with pytest.raises(EvaluationSchemaError, match="CC BY-NC 4.0"):
        DatasetManifest(
            "averitec",
            DatasetFamily.AVERITEC,
            "version-1",
            "Unknown",
            "Citation",
            "https://example.org/averitec",
        )


def test_ai_specific_records_require_a_domain_and_no_averitec_label() -> None:
    with pytest.raises(EvaluationSchemaError, match="AI domain"):
        make_ai_example(domain=None)
    with pytest.raises(EvaluationSchemaError, match="not an AVeriTeC"):
        make_ai_example(original_label="Supported")


@pytest.mark.parametrize("invalid", ["", " ", "unknown", " train "])
def test_split_rejects_empty_whitespace_and_undeclared_values(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="split must be one of"):
        make_ai_example(split=invalid)


@pytest.mark.parametrize(
    "invalid", ["", " ", "unknown", "supported", "Supported ", 1]
)
def test_final_verdict_rejects_empty_whitespace_and_undeclared_values(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="verdict must be one of"):
        make_ai_example(verdict=invalid)


@pytest.mark.parametrize("invalid", ["", " ", "unknown", "NEUTRAL", 1])
def test_nli_label_rejects_empty_whitespace_and_undeclared_values(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="nli_label must be one of"):
        make_evidence(nli_label=invalid)


@pytest.mark.parametrize("invalid", ["", " ", "unknown", None, 1])
def test_dataset_family_and_domain_reject_undeclared_values(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="family must be one of"):
        make_ai_example(family=invalid)
    expected = "AI domain" if invalid is None else "domain must be one of"
    with pytest.raises(EvaluationSchemaError, match=expected):
        make_ai_example(domain=invalid)


@pytest.mark.parametrize("invalid", ["", " ", "supported", "Unknown label", None, 1])
def test_original_averitec_label_rejects_empty_and_unknown_values(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="original dataset labels"):
        EvaluationExample(
            example_id="synthetic-averitec-invalid-label",
            family=DatasetFamily.AVERITEC,
            split=EvaluationSplit.TEST,
            claim="Synthetic structural fixture.",
            domain=None,
            verdict=FinalVerdict.SUPPORTED,
            sources=(make_source(),),
            evidence=(make_evidence(),),
            original_label=invalid,
        )


@pytest.mark.parametrize("invalid", [1, 0, "true", "false", [], object()])
def test_relevant_to_claim_requires_actual_bool(invalid) -> None:
    with pytest.raises(EvaluationSchemaError, match="must be a Python bool"):
        make_evidence(relevant_to_claim=invalid)


@pytest.mark.parametrize("valid", [True, False])
def test_relevant_to_claim_accepts_both_actual_bool_values(valid) -> None:
    assert make_evidence(relevant_to_claim=valid).relevant_to_claim is valid


def test_missing_gold_labels_are_preserved_as_none() -> None:
    evidence = make_evidence(relevant_to_claim=None, nli_label=None)
    example = make_ai_example(verdict=None, evidence=(evidence,), annotations=())
    assert example.verdict is None
    assert example.evidence[0].relevant_to_claim is None
    assert example.evidence[0].nli_label is None


def test_eligibility_defaults_fail_closed_and_unknown_values_are_rejected() -> None:
    manifest = DatasetManifest(
        "synthetic-ai", DatasetFamily.AI_SPECIFIC, "fixture", "synthetic",
        "Synthetic test manifest", "https://example.org/synthetic",
    )
    assert manifest.eligibility_status == EligibilityStatus.PENDING
    with pytest.raises(EvaluationSchemaError, match="eligibility_status must be one of"):
        DatasetManifest(
            "synthetic-ai", DatasetFamily.AI_SPECIFIC, "fixture", "synthetic",
            "Synthetic test manifest", "https://example.org/synthetic", eligibility_status="unknown",
        )
    with pytest.raises(EvaluationSchemaError, match="do not use AI-specific"):
        DatasetManifest(
            "averitec", DatasetFamily.AVERITEC, "fixture", "CC BY-NC 4.0",
            "Synthetic test manifest", "https://example.org/synthetic",
            eligibility_status=EligibilityStatus.APPROVED,
        )
    assert make_source().eligibility_status == EligibilityStatus.PENDING
    assert make_source(eligibility_status="approved").eligibility_status == EligibilityStatus.APPROVED
    with pytest.raises(EvaluationSchemaError, match="source eligibility_status must be one of"):
        make_source(eligibility_status="trusted")


@pytest.mark.parametrize("disagreement", ["verdict", "evidence_selection", "relevance", "nli", "subclaim_assignment"])
def test_every_defined_disagreement_category_requires_adjudication(disagreement) -> None:
    first = make_annotation("annotator-a", FinalVerdict.NOT_ENOUGH_EVIDENCE)
    second = make_annotation("annotator-b", FinalVerdict.NOT_ENOUGH_EVIDENCE)
    evidence = (make_evidence(), make_evidence(evidence_id="evidence-2"))
    overrides = {"verdict": None, "evidence": evidence}

    if disagreement == "verdict":
        first = make_annotation("annotator-a", FinalVerdict.SUPPORTED)
        second = make_annotation("annotator-b", FinalVerdict.REFUTED)
    elif disagreement == "evidence_selection":
        first = make_annotation("annotator-a", FinalVerdict.NOT_ENOUGH_EVIDENCE, evidence_ids=("evidence-1",))
        second = make_annotation(
            "annotator-b", FinalVerdict.NOT_ENOUGH_EVIDENCE,
            evidence_ids=("evidence-2",), subclaim_evidence=(),
        )
    elif disagreement in {"relevance", "nli"}:
        first = make_annotation(
            "annotator-a", FinalVerdict.NOT_ENOUGH_EVIDENCE,
            evidence_judgments=(EvidenceJudgment("evidence-1", relevant_to_claim=True, nli_label="entailment"),),
        )
        second = make_annotation(
            "annotator-b", FinalVerdict.NOT_ENOUGH_EVIDENCE,
            evidence_judgments=(EvidenceJudgment(
                "evidence-1",
                relevant_to_claim=False if disagreement == "relevance" else True,
                nli_label="neutral" if disagreement == "nli" else "entailment",
            ),),
        )
    else:
        first = make_annotation(
            "annotator-a", FinalVerdict.NOT_ENOUGH_EVIDENCE,
            subclaim_evidence=(("subclaim-1", "evidence-1"),),
        )
        second = make_annotation(
            "annotator-b", FinalVerdict.NOT_ENOUGH_EVIDENCE,
            subclaim_evidence=(),
        )

    unresolved = make_ai_example(annotations=(first, second), **overrides)
    with pytest.raises(EvaluationSchemaError, match="requires third-person adjudication"):
        require_disagreement_adjudication(unresolved)


def test_evidence_level_disagreements_require_structured_third_party_adjudication() -> None:
    annotations = (
        make_annotation(
            "annotator-a",
            evidence_judgments=(EvidenceJudgment("evidence-1", relevant_to_claim=True, nli_label="entailment"),),
        ),
        make_annotation(
            "annotator-b",
            evidence_judgments=(EvidenceJudgment("evidence-1", relevant_to_claim=False, nli_label="neutral"),),
        ),
    )
    unresolved = make_ai_example(annotations=annotations)
    with pytest.raises(EvaluationSchemaError, match="requires third-person adjudication"):
        require_disagreement_adjudication(unresolved)

    adjudication = AnnotationAdjudication(
        adjudicator_id="adjudicator-c",
        justification="Synthetic resolution for schema test.",
        evidence_judgments=(EvidenceJudgment("evidence-1", relevant_to_claim=True, nli_label="entailment"),),
    )
    example = make_ai_example(annotations=annotations, adjudication=adjudication)
    assert example.annotations == annotations
    assert example.adjudication == adjudication


def test_exact_allowed_string_values_are_normalized_to_enum_members() -> None:
    example = make_ai_example(
        family="ai_specific",
        split="train",
        domain="generative_ai",
        verdict="Supported",
    )

    assert example.family is DatasetFamily.AI_SPECIFIC
    assert example.split is EvaluationSplit.TRAIN
    assert example.domain is AIDomain.GENERATIVE_AI
    assert example.verdict is FinalVerdict.SUPPORTED


def test_directional_averitec_verdict_requires_evidence_and_sources() -> None:
    with pytest.raises(EvaluationSchemaError, match="source records and relevant evidence"):
        EvaluationExample(
            example_id="synthetic-directional-without-evidence",
            family=DatasetFamily.AVERITEC,
            split=EvaluationSplit.TEST,
            claim="Synthetic structural fixture.",
            domain=None,
            verdict=FinalVerdict.SUPPORTED,
            sources=(make_source(),),
            evidence=(),
            original_label="Supported",
        )


def test_evidence_without_matching_source_record_is_rejected() -> None:
    with pytest.raises(EvaluationSchemaError, match="unknown source"):
        EvaluationExample(
            example_id="synthetic-missing-source",
            family=DatasetFamily.AVERITEC,
            split=EvaluationSplit.TEST,
            claim="Synthetic structural fixture.",
            domain=None,
            verdict=FinalVerdict.SUPPORTED,
            sources=(),
            evidence=(make_evidence(),),
            original_label="Supported",
        )


def test_not_enough_evidence_verdict_allows_empty_evidence_fallback() -> None:
    example = EvaluationExample(
        example_id="synthetic-insufficient-fallback",
        family=DatasetFamily.AVERITEC,
        split=EvaluationSplit.TEST,
        claim="Synthetic structural fixture with no gold evidence.",
        domain=None,
        verdict=FinalVerdict.NOT_ENOUGH_EVIDENCE,
        sources=(),
        evidence=(),
        original_label="Not Enough Evidence",
    )

    assert example.verdict is FinalVerdict.NOT_ENOUGH_EVIDENCE
    assert example.evidence == ()


def test_directional_subclaim_requires_cited_relevant_evidence() -> None:
    with pytest.raises(EvaluationSchemaError, match="requires cited evidence"):
        SubclaimAnnotation(
            "subclaim-empty", "Synthetic subclaim.", FinalVerdict.REFUTED, ()
        )

    irrelevant = make_evidence(relevant_to_claim=False)
    with pytest.raises(EvaluationSchemaError, match="must cite relevant evidence"):
        make_ai_example(
            evidence=(irrelevant,),
            subclaims=(
                SubclaimAnnotation(
                    "subclaim-1",
                    "Synthetic subclaim.",
                    FinalVerdict.SUPPORTED,
                    ("evidence-1",),
                ),
            ),
        )
