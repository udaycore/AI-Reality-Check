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
    SPLIT_AUDIT_POLICY_VERSION,
    SplitConfiguration,
    SplitValidationError,
    audit_split_leakage,
    assign_reproducible_splits,
    normalize_claim,
    validate_split_leakage,
    verify_split_assignment,
)
import evaluation.splits as split_module


def _independent_records(count: int = 12):
    topics = (
        "astronomical spectroscopy stellar atmospheres",
        "botanical taxonomy alpine ecosystems",
        "geological stratigraphy volcanic deposits",
        "marine acoustics deep ocean currents",
        "ceramic chemistry ancient kiln glazing",
        "meteorological telemetry upper atmosphere",
        "agricultural irrigation desert soil salinity",
        "linguistic phonology endangered dialects",
        "materials science polymer fatigue testing",
        "ecological migration wetland bird populations",
        "archaeological isotope analysis bronze artifacts",
        "renewable energy geothermal reservoir mapping",
    )
    return [
        example(
            f"configuration-{index:02}",
            claim=f"Synthetic fixture report on {topics[index % len(topics)]}.",
        )
        for index in range(count)
    ]


def test_split_configuration_round_trips_with_supported_versions():
    config = SplitConfiguration(seed=17)
    assert SplitConfiguration.from_dict(config.to_dict()) == config
    assert config.to_dict()["source_url_normalization_version"] == "source-url-v2"
    assert config.to_dict()["near_duplicate_threshold"] == 0.97


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"seed": 1.5},
        {"seed": 1, "train_fraction": 0.0},
        {"seed": 1, "train_fraction": 0.7, "validation_fraction": 0.2, "test_fraction": 0.2},
        {"seed": 1, "near_duplicate_threshold": 0},
        {"seed": 1, "near_duplicate_threshold": float("nan")},
        {"seed": 1, "schema_version": 99},
        {"seed": 1, "algorithm_version": "future"},
        {"seed": 1, "audit_policy_version": "unknown"},
        {"seed": 1, "source_url_normalization_version": "source-url-v1"},
        {"seed": 1, "grouping_policy_version": "unknown"},
        {"seed": 1, "text_normalization_version": "unknown"},
        {"seed": 1, "near_duplicate_algorithm": "unknown"},
        {"seed": 1, "randomization_policy_version": "unknown"},
    ],
)
def test_invalid_split_configuration_is_rejected(kwargs):
    with pytest.raises(SplitValidationError):
        SplitConfiguration(**kwargs)


def test_assignment_verification_reproduces_expected_membership_and_actual_counts():
    config = SplitConfiguration(seed=29, train_fraction=0.6, validation_fraction=0.2, test_fraction=0.2)
    records = assign_reproducible_splits(_independent_records(), seed=config.seed,
                                         train_fraction=config.train_fraction,
                                         validation_fraction=config.validation_fraction,
                                         test_fraction=config.test_fraction)
    report = verify_split_assignment(records, config)
    assert report.verified is True
    assert report.mismatches == ()
    assert sum(report.actual_counts.values()) == len(records)
    assert sum(report.actual_fractions.values()) == pytest.approx(1.0)
    assert report.input_order_independent is True
    assert report.connected_group_integrity is True
    assert report.to_dict() == verify_split_assignment(list(reversed(records)), config).to_dict()


def test_assignment_verification_reports_exact_split_mismatches():
    config = SplitConfiguration(seed=13)
    records = assign_reproducible_splits(_independent_records(), seed=config.seed)
    changed = list(records)
    index = next(i for i, item in enumerate(changed) if item.split == EvaluationSplit.TRAIN)
    changed[index] = replace(changed[index], split=EvaluationSplit.TEST)
    report = verify_split_assignment(changed, config)
    assert report.verified is False
    assert report.mismatches == ({
        "example_id": changed[index].example_id,
        "expected_split": "train",
        "actual_split": "test",
    },)


def test_changed_seed_and_requested_ratios_are_detected():
    records = assign_reproducible_splits(_independent_records(), seed=13)
    changed_seed = verify_split_assignment(records, SplitConfiguration(seed=71))
    changed_ratios = verify_split_assignment(
        records,
        SplitConfiguration(seed=13, train_fraction=0.5, validation_fraction=0.3, test_fraction=0.2),
    )
    assert not changed_seed.verified
    assert changed_seed.mismatches
    assert not changed_ratios.verified
    assert changed_ratios.mismatches


def test_assignment_verification_rejects_empty_single_and_averitec_inputs():
    config = SplitConfiguration(seed=5)
    with pytest.raises(SplitValidationError, match="At least one"):
        verify_split_assignment([], config)
    with pytest.raises(SplitValidationError, match="At least three independent"):
        verify_split_assignment(_independent_records(1), config)
    official = replace(example("official", claim="Synthetic AVeriTeC fixture"), family=DatasetFamily.AVERITEC,
                       split=EvaluationSplit.VALIDATION, original_label="Not Enough Evidence")
    with pytest.raises(SplitValidationError, match="AI-specific records only"):
        verify_split_assignment([official], config)


def test_connected_groups_must_remain_in_one_actual_split():
    linked = [
        example("linked-one", claim="Synthetic linked claim alpha."),
        example("linked-two", claim="Synthetic linked claim alpha."),
    ]
    independent = _independent_records(6)
    records = assign_reproducible_splits([*linked, *independent], seed=5)
    moved = list(records)
    linked_index = next(i for i, item in enumerate(moved) if item.example_id == "linked-two")
    moved[linked_index] = replace(moved[linked_index], split=EvaluationSplit.TEST
                                  if moved[linked_index].split != EvaluationSplit.TEST
                                  else EvaluationSplit.TRAIN)
    report = verify_split_assignment(moved, SplitConfiguration(seed=5))
    assert report.connected_group_integrity is False
    assert ("linked-one", "linked-two") in report.connected_group_violations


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


def _source_record(item, source_id: str, url: str, document_id: str | None = None):
    return replace(
        item,
        sources=(EvidenceSource(
            source_id, "Synthetic source", url, "synthetic-test", document_id=document_id
        ),),
    )


def _audit_types(report, location: str = "cross_split_duplicate_groups") -> set[str]:
    return {item.duplicate_type for item in getattr(report, location)}


@pytest.mark.parametrize(
    ("left", "right", "expected_type"),
    [
        (
            example("exact-a", claim="Repeated synthetic claim."),
            example("exact-b", EvaluationSplit.VALIDATION, claim="Repeated synthetic claim."),
            "exact_duplicate_claim",
        ),
        (
            example("near-a", claim="A model reached 90 percent accuracy in a test."),
            example("near-b", EvaluationSplit.TEST,
                    claim="A model reached 91 percent accuracy in a test."),
            "near_duplicate_claim",
        ),
        (
            _source_record(example("source-a"), "shared-source", "https://example.org/a"),
            _source_record(example("source-b", EvaluationSplit.VALIDATION),
                           "SHARED-SOURCE", "https://example.org/b"),
            "shared_source_id",
        ),
        (
            _source_record(example("document-a"), "source-a", "https://example.org/a", "doc-1"),
            _source_record(example("document-b", EvaluationSplit.TEST),
                           "source-b", "https://example.org/b", "DOC-1"),
            "shared_document_id",
        ),
    ],
)
def test_structured_audit_reports_claim_source_and_document_duplicate_types(
    left, right, expected_type
):
    report = audit_split_leakage([left, right])

    assert report.overall_outcome == "blocked"
    assert expected_type in _audit_types(report)
    assert report.cross_split_duplicate_groups[0].severity == "blocking"


def test_cross_split_group_reports_train_validation_and_test_membership():
    report = audit_split_leakage([
        example("all-splits-train", EvaluationSplit.TRAIN, claim="Same synthetic claim."),
        example("all-splits-validation", EvaluationSplit.VALIDATION,
                claim="Same synthetic claim."),
        example("all-splits-test", EvaluationSplit.TEST, claim="Same synthetic claim."),
    ])
    finding = next(
        item for item in report.cross_split_duplicate_groups
        if item.duplicate_type == "exact_duplicate_claim"
    )

    assert finding.splits == ("test", "train", "validation")
    assert finding.example_ids == (
        "all-splits-test", "all-splits-train", "all-splits-validation"
    )
    assert finding.pair_count == 3


def test_structured_audit_reports_shared_evidence_id_and_normalized_text():
    left = _with_evidence(
        example("ev-a", claim="Independent synthetic claim one."),
        source_id="src-a", evidence_id="shared-ev", text="  Shared synthetic passage.  ",
    )
    right = _with_evidence(
        example("ev-b", EvaluationSplit.TEST, claim="Independent synthetic claim two."),
        source_id="src-b", evidence_id="SHARED-EV", text="shared   synthetic passage.",
    )
    report = audit_split_leakage([left, right])

    assert {"shared_evidence_id", "shared_normalized_evidence_text"}.issubset(
        _audit_types(report)
    )


def test_structured_audit_reports_near_duplicate_evidence_text():
    left = _with_evidence(
        example("near-evidence-a", claim="First distinct synthetic claim."),
        source_id="src-a", evidence_id="evidence-a",
        text="The synthetic model scored 90 percent on the benchmark.",
    )
    right = _with_evidence(
        example("near-evidence-b", EvaluationSplit.VALIDATION,
                claim="Second distinct synthetic claim."),
        source_id="src-b", evidence_id="evidence-b",
        text="The synthetic model scored 91 percent on the benchmark.",
    )
    report = audit_split_leakage([left, right])
    finding = next(
        item for item in report.cross_split_duplicate_groups
        if item.duplicate_type == "near_duplicate_evidence_text"
    )

    assert finding.matching_basis.startswith("SequenceMatcher.ratio")
    assert finding.similarity is not None and finding.similarity >= 0.97


def test_near_duplicate_evidence_report_counts_record_pair_once():
    from evaluation.schema import GoldEvidence

    left_text = "The synthetic model scored 90 percent on a benchmark."
    right_text = "The synthetic model scored 91 percent on a benchmark."
    left = _with_evidence(
        example("multi-near-a", claim="First unrelated statement."),
        source_id="src-a", evidence_id="initial-a", text=left_text,
    )
    right = _with_evidence(
        example("multi-near-b", EvaluationSplit.TEST, claim="Second unrelated statement."),
        source_id="src-b", evidence_id="initial-b", text=right_text,
    )
    left = replace(left, evidence=(
        GoldEvidence("left-a", left_text, "src-a"),
        GoldEvidence("left-b", left_text, "src-a"),
    ))
    right = replace(right, evidence=(
        GoldEvidence("right-a", right_text, "src-b"),
        GoldEvidence("right-b", right_text, "src-b"),
    ))

    report = audit_split_leakage([left, right])
    near_findings = [
        item for item in report.cross_split_duplicate_groups
        if item.duplicate_type == "near_duplicate_evidence_text"
    ]
    assert len(near_findings) == 1
    assert near_findings[0].pair_count == 1


def test_canonical_url_variants_match_across_different_source_ids():
    left = _source_record(
        example("url-a", claim="First synthetic claim."),
        "source-a", "HTTP://Example.org:80/a/./paper?utm_source=test#top",
    )
    right = _source_record(
        example("url-b", EvaluationSplit.TEST, claim="Second synthetic claim."),
        "source-b", "https://example.org/a/paper",
    )
    report = audit_split_leakage([left, right])
    findings = [
        item for item in report.cross_split_duplicate_groups
        if item.duplicate_type == "shared_canonical_source_url"
    ]

    assert len(findings) == 1
    assert findings[0].example_ids == ("url-a", "url-b")
    with pytest.raises(SplitValidationError, match="source_url"):
        validate_split_leakage([left, right])


def test_same_split_duplicates_are_warnings_not_blocking_leakage():
    report = audit_split_leakage([
        example("same-a", claim="Same synthetic claim."),
        example("same-b", claim="Same synthetic claim."),
    ])

    assert report.overall_outcome == "warning"
    assert report.cross_split_duplicate_groups == ()
    assert len(report.same_split_duplicate_groups) == 1
    finding = report.same_split_duplicate_groups[0]
    assert finding.severity == "warning"
    assert finding.example_ids == ("same-a", "same-b")
    assert report.counts["unique_cross_split_record_pair_count"] == 0
    assert report.counts["unique_same_split_record_pair_count"] == 1
    assert report.counts["unique_cross_split_affected_record_count"] == 0
    assert report.counts["unique_same_split_affected_record_count"] == 2
    # The fail-closed interface blocks cross-split leakage, not same-split reuse.
    validate_split_leakage([
        example("same-a", claim="Same synthetic claim."),
        example("same-b", claim="Same synthetic claim."),
    ])


def test_structured_audit_reports_overlapping_reasons_and_pair_counts():
    first = _source_record(
        example("overlap-a", claim="Shared synthetic claim."),
        "same-source", "https://example.org/shared",
    )
    second = _source_record(
        example("overlap-b", claim="Shared synthetic claim."),
        "same-source", "https://example.org/shared",
    )
    third = _source_record(
        example("overlap-c", EvaluationSplit.TEST, claim="Shared synthetic claim."),
        "same-source", "https://example.org/shared",
    )
    report = audit_split_leakage([first, second, third])

    assert {"exact_duplicate_claim", "shared_source_id", "shared_canonical_source_url"}.issubset(
        _audit_types(report)
    )
    assert report.counts["unique_cross_split_record_pair_count"] == 2
    assert report.counts["reason_specific_cross_split_pair_count"] == 6
    assert report.counts["unique_cross_split_affected_record_count"] == 3
    assert report.counts["unique_same_split_record_pair_count"] == 1
    assert report.counts["reason_specific_same_split_pair_count"] == 3
    assert report.counts["unique_same_split_affected_record_count"] == 2


def test_unique_pair_and_record_counts_deduplicate_overlapping_reasons():
    first = _source_record(
        example("multi-reason-a", claim="A repeated synthetic claim."),
        "shared-id", "https://example.org/repeated",
    )
    second = _source_record(
        example("multi-reason-b", EvaluationSplit.TEST,
                claim="A repeated synthetic claim."),
        "shared-id", "https://example.org/repeated",
    )
    report = audit_split_leakage([first, second])

    assert report.counts["unique_cross_split_record_pair_count"] == 1
    assert report.counts["reason_specific_cross_split_pair_count"] == 3
    assert report.counts["unique_cross_split_affected_record_count"] == 2
    assert report.counts["cross_split_by_type"] == {
        "exact_duplicate_claim": 1,
        "shared_canonical_source_url": 1,
        "shared_source_id": 1,
    }


def test_multiple_unique_pairs_sharing_record_count_affected_records_once():
    first = _source_record(
        example("shared-record-a", claim="A distinct synthetic claim."),
        "shared-source", "https://example.org/a",
    )
    second = example("shared-record-b", EvaluationSplit.VALIDATION,
                     claim="A distinct synthetic claim.")
    third = _source_record(
        example("shared-record-c", EvaluationSplit.TEST,
                claim="Another distinct synthetic claim."),
        "SHARED-SOURCE", "https://example.org/c",
    )
    report = audit_split_leakage([first, second, third])

    assert report.unique_cross_split_pairs == (
        ("shared-record-a", "shared-record-b"),
        ("shared-record-a", "shared-record-c"),
    )
    assert report.counts["unique_cross_split_record_pair_count"] == 2
    assert report.counts["unique_cross_split_affected_record_count"] == 3


def test_near_duplicate_chain_component_does_not_claim_all_pairs_match():
    claim_a = "a" * 1000
    claim_b = "b" * 16 + "a" * 984
    claim_c = "b" * 16 + "c" * 16 + "a" * 968
    values = [
        example("chain-a", claim=claim_a),
        example("chain-b", claim=claim_b),
        example("chain-c", claim=claim_c),
    ]
    report = audit_split_leakage(values)
    assert report.to_dict() == audit_split_leakage(list(reversed(values))).to_dict()

    assert report.unique_same_split_pairs == (("chain-a", "chain-b"), ("chain-b", "chain-c"))
    assert ("chain-a", "chain-c") not in report.unique_same_split_pairs
    component = next(
        item for item in report.connected_components
        if item.example_ids == ("chain-a", "chain-b", "chain-c")
    )
    assert component.record_count == 3
    assert component.to_dict()["membership_is_transitive"] is True

    independent = [
        example(f"chain-independent-{index}", claim=claim)
        for index, claim in enumerate((
            "Synthetic meteorology statement.",
            "Synthetic botany statement.",
            "Synthetic geology statement.",
        ))
    ]
    assigned = assign_reproducible_splits([*values, *independent], seed=41)
    assignments = {item.example_id: item.split for item in assigned}
    assert assignments["chain-a"] == assignments["chain-b"] == assignments["chain-c"]


def test_unrelated_sources_are_not_grouped():
    report = audit_split_leakage([
        _source_record(
            example("unrelated-a", claim="A synthetic statement about ocean tides."),
            "source-a", "https://example.org/a",
        ),
        _source_record(
            example("unrelated-b", EvaluationSplit.TEST,
                    claim="A synthetic statement about mountain geology."),
            "source-b", "https://other.example.net/b",
        ),
    ])
    assert report.cross_split_duplicate_groups == ()
    assert report.overall_outcome == "clear"


def test_structured_audit_is_deterministic_and_input_order_independent():
    values = [
        example("stable-a", claim="A model achieved 90 percent accuracy."),
        example("stable-b", EvaluationSplit.VALIDATION,
                claim="A model achieved 91 percent accuracy."),
        example("stable-c", EvaluationSplit.TEST, claim="An unrelated synthetic statement."),
    ]
    first = audit_split_leakage(values).to_dict()
    second = audit_split_leakage(list(reversed(values))).to_dict()

    assert first == second
    assert first["audit_policy_version"] == SPLIT_AUDIT_POLICY_VERSION
    assert first["source_identity_version"] == "source-url-v2"
    assert first["near_duplicate_threshold"] == 0.97
    assert first["near_duplicate_threshold_status"] == "provisional_unvalidated"


def test_invalid_source_urls_are_reported_and_block_validation():
    malformed = _source_record(
        example("bad-url", claim="Synthetic invalid URL claim."),
        "bad-source", "https://example.org/path|bad",
    )
    report = audit_split_leakage([malformed])

    assert report.overall_outcome == "blocked"
    assert report.counts["invalid_source_url_count"] == 1
    assert report.invalid_source_urls[0].example_id == "bad-url"
    with pytest.raises(SplitValidationError, match="Invalid source URL"):
        validate_split_leakage([malformed])


def test_canonical_url_grouping_keeps_reproducible_assignment_leakage_safe():
    related = [
        _source_record(example("url-group-a", source_id="id-a",
                               claim="Synthetic claim about battery chemistry."), "id-a",
                       "https://example.org/shared"),
        _source_record(example("url-group-b", source_id="id-b",
                               claim="Synthetic claim about marine biology."), "id-b",
                       "http://EXAMPLE.org:80/shared"),
    ]
    subjects = [
        "volcanic ash composition", "ancient pottery glazing", "solar panel storage",
        "forest canopy mapping", "underwater acoustic signals", "weather balloon telemetry",
    ]
    independent = [
        example(
            f"url-independent-{index}", source_id=f"ind-{index}",
            claim=f"A synthetic finding concerns {subject}.",
        )
        for index, subject in enumerate(subjects)
    ]
    assigned = assign_reproducible_splits([*related, *independent], seed=19)
    by_id = {item.example_id: item.split for item in assigned}

    assert by_id["url-group-a"] == by_id["url-group-b"]
    validate_split_leakage(assigned)
