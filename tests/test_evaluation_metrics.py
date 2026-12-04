"""Hand-calculated synthetic tests for evaluation metric functions only."""

import pytest

from evaluation.metrics import (
    classification_metrics,
    evidence_attribution_metrics,
    insufficient_evidence_metrics,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    retrieval_metrics,
)
from evaluation.schema import (
    DatasetFamily,
    EvaluationExample,
    EvaluationSplit,
    EvidenceSource,
    FinalVerdict,
    GoldEvidence,
    NliLabel,
    SubclaimAnnotation,
)


def make_averitec_example(
    example_id,
    verdict=FinalVerdict.NOT_ENOUGH_EVIDENCE,
    evidence=(),
    subclaims=(),
):
    evidence_records = []
    sources = []
    for evidence_id, relevant, nli_label in evidence:
        source_id = f"source-{evidence_id}"
        sources.append(
            EvidenceSource(
                source_id,
                "Synthetic metric-test source",
                f"https://example.org/{source_id}",
                "synthetic-test",
            )
        )
        evidence_records.append(
            GoldEvidence(
                evidence_id,
                f"Synthetic passage for {evidence_id}.",
                source_id,
                relevant,
                nli_label,
            )
        )
    original_labels = {
        FinalVerdict.SUPPORTED: "Supported",
        FinalVerdict.REFUTED: "Refuted",
        FinalVerdict.NOT_ENOUGH_EVIDENCE: "Not Enough Evidence",
        FinalVerdict.CONFLICTING_EVIDENCE: "Conflicting Evidence/Cherry-picking",
    }
    return EvaluationExample(
        example_id=example_id,
        family=DatasetFamily.AVERITEC,
        split=EvaluationSplit.TEST,
        claim=f"Synthetic claim fixture {example_id}.",
        domain=None,
        verdict=verdict,
        sources=tuple(sources),
        evidence=tuple(evidence_records),
        subclaims=tuple(subclaims),
        original_label=original_labels[verdict],
    )


def test_hand_calculated_single_query_retrieval_metrics():
    ranked = ["noise", "evidence-a", "evidence-b"]
    relevant = {"evidence-a", "evidence-b"}

    assert precision_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)
    assert precision_at_k(ranked, relevant, k=2).denominator == 2
    assert recall_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, k=2).denominator == 2
    assert reciprocal_rank_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)


def test_retrieval_aggregation_is_macro_averaged_per_query_without_id_pooling():
    result = retrieval_metrics(
        {
            "claim-a": ["noise", "shared-id", "a2"],
            "claim-b": ["b1", "shared-id"],
            "claim-c": ["irrelevant"],
        },
        {
            "claim-a": {"shared-id", "a2"},
            "claim-b": {"shared-id", "b1"},
            "claim-c": set(),
        },
        precision_k=2,
        recall_k=2,
        mrr_k=10,
    )

    assert result.precision_at_k.value == pytest.approx(0.5)
    assert result.precision_at_k.denominator == 3
    assert result.recall_at_k.value == pytest.approx(0.75)
    assert result.recall_at_k.denominator == 2
    assert result.mean_reciprocal_rank_at_k.value == pytest.approx(0.75)
    assert result.mean_reciprocal_rank_at_k.denominator == 2
    assert result.query_count == 3
    assert result.queries_without_relevant_evidence == 1
    assert result.queries[0].query_id == "claim-a"
    assert result.queries[0].reciprocal_rank_at_k.value == pytest.approx(0.5)
    # The ID "shared-id" is evaluated only against its own claim's gold IDs.
    assert result.queries[1].reciprocal_rank_at_k.value == 1.0


def test_retrieval_zero_hit_and_no_relevant_gold_have_distinct_semantics():
    zero_hit = reciprocal_rank_at_k(["wrong"], {"gold"}, k=10)
    no_gold_recall = recall_at_k(["wrong"], set(), k=5)
    no_gold_mrr = reciprocal_rank_at_k(["wrong"], set(), k=10)
    precision_without_gold = precision_at_k(["wrong"], set(), k=5)

    assert zero_hit.value == 0.0
    assert zero_hit.is_defined
    assert no_gold_recall.value is None
    assert "no relevant gold evidence" in no_gold_recall.undefined_reason
    assert no_gold_mrr.value is None
    assert precision_without_gold.value == 0.0


def test_retrieval_k_boundary_and_short_result_denominators_are_explicit():
    ranked = ["miss", "hit-at-k", "hit-after-k"]
    relevant = {"hit-at-k", "hit-after-k"}

    assert precision_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)
    assert reciprocal_rank_at_k(ranked, relevant, k=2).value == pytest.approx(0.5)
    assert reciprocal_rank_at_k(ranked, {"hit-after-k"}, k=2).value == 0.0

    short_precision = precision_at_k(["hit"], {"hit"}, k=5)
    assert short_precision.value == pytest.approx(1 / 5)
    assert short_precision.denominator == 5
    assert recall_at_k(["hit"], {"hit"}, k=5).value == 1.0


def test_empty_retrieval_inputs_are_explicitly_undefined():
    result = retrieval_metrics({}, {})

    assert result.query_count == 0
    assert result.precision_at_k.value is None
    assert result.precision_at_k.undefined_reason == "No queries were supplied."
    assert result.recall_at_k.value is None
    assert result.mean_reciprocal_rank_at_k.value is None


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retrieval_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k([], [], k=k)


def test_retrieval_rejects_duplicate_or_invalid_ids_and_mismatched_queries():
    with pytest.raises(ValueError, match="duplicate evidence IDs"):
        precision_at_k(["same", "same"], {"same"}, k=2)
    with pytest.raises(ValueError, match="non-empty evidence ID strings"):
        recall_at_k([""], {"gold"}, k=1)
    with pytest.raises(ValueError, match="identical query IDs"):
        retrieval_metrics({"claim-a": []}, {})


def test_hand_calculated_nli_classification_and_confusion_matrix():
    result = classification_metrics(
        [NliLabel.ENTAILMENT, NliLabel.ENTAILMENT, NliLabel.CONTRADICTION, NliLabel.NEUTRAL],
        [NliLabel.ENTAILMENT, NliLabel.NEUTRAL, NliLabel.CONTRADICTION, NliLabel.ENTAILMENT],
        labels=[NliLabel.ENTAILMENT, NliLabel.CONTRADICTION, NliLabel.NEUTRAL],
    )

    assert result.labels == ("entailment", "contradiction", "neutral")
    assert result.accuracy.value == pytest.approx(0.5)
    assert result.confusion_matrix == ((1, 0, 1), (0, 1, 0), (1, 0, 0))
    entailment = result.per_class[0]
    assert entailment.support == 2
    assert entailment.predicted_count == 2
    assert entailment.precision.value == pytest.approx(0.5)
    assert entailment.recall.value == pytest.approx(0.5)
    assert entailment.f1.value == pytest.approx(0.5)
    assert result.per_class[1].f1.value == 1.0
    assert result.per_class[2].f1.value == 0.0
    assert result.macro_f1.value == pytest.approx(0.5)


def test_classification_supports_all_four_final_verdict_classes():
    labels = list(FinalVerdict)
    result = classification_metrics(labels, labels, labels=labels)

    assert result.labels == tuple(label.value for label in labels)
    assert result.accuracy.value == 1.0
    assert result.macro_f1.value == 1.0
    assert result.confusion_matrix == tuple(
        tuple(1 if row == column else 0 for column in range(4)) for row in range(4)
    )


def test_classification_undefined_values_are_not_replaced_with_zero():
    empty = classification_metrics([], [], labels=["a", "b"])
    missing_class = classification_metrics(["a"], ["a"], labels=["a", "b"])

    assert empty.accuracy.value is None
    assert "no examples" in empty.accuracy.undefined_reason
    assert empty.per_class[0].precision.value is None
    assert empty.per_class[0].recall.value is None
    assert empty.macro_f1.value is None
    assert "no gold or predicted examples" in missing_class.macro_f1.undefined_reason
    assert missing_class.per_class[0].f1.value == 1.0


def test_macro_f1_handles_no_gold_support_and_no_predictions_separately():
    absent_from_gold = classification_metrics(
        ["present"], ["absent"], labels=["present", "absent"]
    )
    absent_from_predictions = classification_metrics(
        ["present", "absent"], ["present", "present"], labels=["present", "absent"]
    )

    absent_gold_class = absent_from_gold.per_class[1]
    assert absent_gold_class.support == 0
    assert absent_gold_class.predicted_count == 1
    assert absent_gold_class.precision.value == 0.0
    assert absent_gold_class.recall.value is None
    assert absent_gold_class.f1.value == 0.0
    assert absent_from_gold.macro_f1.value == 0.0

    absent_prediction_class = absent_from_predictions.per_class[1]
    assert absent_prediction_class.support == 1
    assert absent_prediction_class.predicted_count == 0
    assert absent_prediction_class.precision.value is None
    assert absent_prediction_class.recall.value == 0.0
    assert absent_prediction_class.f1.value == 0.0
    assert absent_from_predictions.macro_f1.value == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("actual", "predicted", "labels", "message"),
    [
        (["a"], [], ["a"], "same number"),
        (["unknown"], ["a"], ["a"], "not declared"),
        (["a"], ["a"], ["a", "a"], "duplicates"),
        ([], [], [], "at least one declared class"),
    ],
)
def test_classification_rejects_invalid_inputs(actual, predicted, labels, message):
    with pytest.raises(ValueError, match=message):
        classification_metrics(actual, predicted, labels=labels)


def test_classification_rejects_unordered_inputs_that_could_change_alignment():
    with pytest.raises(ValueError, match="ordered sequence"):
        classification_metrics(["a"], ["a"], labels={"a", "b"})
    with pytest.raises(ValueError, match="ordered iterable"):
        classification_metrics({"a"}, ["a"], labels=["a"])


def test_insufficient_evidence_metrics_and_nli_strata_are_hand_calculated():
    examples = [
        make_averitec_example(
            "absent", evidence=(("ev-absent", False, NliLabel.NEUTRAL),)
        ),
        make_averitec_example(
            "neutral", evidence=(("ev-neutral", True, NliLabel.NEUTRAL),)
        ),
        make_averitec_example(
            "unavailable", evidence=(("ev-unavailable", True, NliLabel.NEUTRAL),)
        ),
        make_averitec_example(
            "mixed",
            evidence=(
                ("ev-entail", True, NliLabel.ENTAILMENT),
                ("ev-contradict", True, NliLabel.CONTRADICTION),
            ),
        ),
        make_averitec_example(
            "directional",
            evidence=(("ev-directional", True, NliLabel.ENTAILMENT),),
        ),
        make_averitec_example(
            "gold-conflict",
            FinalVerdict.CONFLICTING_EVIDENCE,
            evidence=(
                ("ev-conflict-entail", True, NliLabel.ENTAILMENT),
                ("ev-conflict-contradict", True, NliLabel.CONTRADICTION),
            ),
        ),
    ]
    predictions = {
        "absent": FinalVerdict.SUPPORTED,
        "neutral": FinalVerdict.NOT_ENOUGH_EVIDENCE,
        "unavailable": FinalVerdict.REFUTED,
        "mixed": FinalVerdict.CONFLICTING_EVIDENCE,
        "directional": FinalVerdict.SUPPORTED,
        "gold-conflict": FinalVerdict.CONFLICTING_EVIDENCE,
    }
    # Explicitly supplied labels do not fall back to schema labels when a key is absent.
    label_overrides = {
        ("neutral", "ev-neutral"): NliLabel.NEUTRAL,
        ("mixed", "ev-entail"): NliLabel.ENTAILMENT,
        ("mixed", "ev-contradict"): NliLabel.CONTRADICTION,
        ("directional", "ev-directional"): NliLabel.ENTAILMENT,
    }

    result = insufficient_evidence_metrics(
        examples, predictions, evidence_nli_labels=label_overrides
    )

    assert result.gold_insufficient_count == 5
    assert result.gold_conflicting_evidence_count == 1
    assert result.false_directional_rate.value == pytest.approx(3 / 5)
    assert result.false_directional_rate.denominator == 5
    assert result.coverage.value == pytest.approx(5 / 6)
    assert result.selective_error.value == pytest.approx(4 / 5)
    strata = {item.stratum: item for item in result.evidence_strata}
    assert strata["no_relevant_evidence"].count == 1
    assert strata["no_relevant_evidence"].false_directional_rate.value == 1.0
    assert strata["nli_label_unavailable"].count == 1
    assert strata["nli_label_unavailable"].false_directional_rate.value == 1.0
    assert strata["relevant_neutral_only"].count == 1
    assert strata["relevant_neutral_only"].false_directional_rate.value == 0.0
    assert strata["relevant_conflicting_nli"].count == 1
    assert strata["relevant_directional_or_mixed"].count == 1


def test_insufficient_metrics_distinguish_explicit_none_nli_label():
    example = make_averitec_example(
        "unlabeled",
        evidence=(("ev-unlabeled", True, NliLabel.NEUTRAL),),
    )
    result = insufficient_evidence_metrics(
        [example],
        {"unlabeled": FinalVerdict.NOT_ENOUGH_EVIDENCE},
        evidence_nli_labels={("unlabeled", "ev-unlabeled"): None},
    )

    assert {item.stratum: item.count for item in result.evidence_strata}[
        "nli_label_unavailable"
    ] == 1


def test_insufficient_metrics_treat_partial_nli_override_as_unavailable():
    example = make_averitec_example(
        "partially-labeled",
        evidence=(
            ("ev-known", True, NliLabel.ENTAILMENT),
            ("ev-missing", True, NliLabel.CONTRADICTION),
        ),
    )
    result = insufficient_evidence_metrics(
        [example],
        {"partially-labeled": FinalVerdict.NOT_ENOUGH_EVIDENCE},
        evidence_nli_labels={("partially-labeled", "ev-known"): NliLabel.ENTAILMENT},
    )

    strata = {item.stratum: item for item in result.evidence_strata}
    assert strata["nli_label_unavailable"].count == 1
    assert strata["relevant_conflicting_nli"].count == 0


def test_nli_override_rejects_malformed_reference_keys():
    example = make_averitec_example(
        "key-validation",
        evidence=(("ev", True, NliLabel.NEUTRAL),),
    )
    with pytest.raises(ValueError, match="string pairs"):
        insufficient_evidence_metrics(
            [example],
            {"key-validation": FinalVerdict.NOT_ENOUGH_EVIDENCE},
            evidence_nli_labels={"not-a-pair": NliLabel.NEUTRAL},
        )


def test_insufficient_metrics_empty_inputs_and_zero_denominators_are_undefined():
    result = insufficient_evidence_metrics([], {})

    assert result.false_directional_rate.value is None
    assert result.coverage.value is None
    assert result.selective_error.value is None
    assert all(item.false_directional_rate.value is None for item in result.evidence_strata)


def test_insufficient_metrics_reject_missing_predictions_invalid_nli_and_bad_references():
    example = make_averitec_example(
        "one", evidence=(("ev-one", True, NliLabel.NEUTRAL),)
    )
    with pytest.raises(ValueError, match="exactly one label"):
        insufficient_evidence_metrics([example], {})
    with pytest.raises(ValueError, match="one of: entailment"):
        insufficient_evidence_metrics(
            [example], {"one": FinalVerdict.NOT_ENOUGH_EVIDENCE},
            evidence_nli_labels={("one", "ev-one"): "unknown"},
        )
    with pytest.raises(ValueError, match="unknown evidence references"):
        insufficient_evidence_metrics(
            [example], {"one": FinalVerdict.NOT_ENOUGH_EVIDENCE},
            evidence_nli_labels={("one", "missing"): None},
        )


def test_attribution_tuple_metrics_and_exact_accuracy_are_hand_calculated():
    subclaims = (
        SubclaimAnnotation("sub-a", "Synthetic subclaim A.", FinalVerdict.SUPPORTED, ("ev-a",)),
        SubclaimAnnotation(
            "sub-b", "Synthetic subclaim B.", FinalVerdict.NOT_ENOUGH_EVIDENCE, ()
        ),
    )
    example = make_averitec_example(
        "attr",
        FinalVerdict.SUPPORTED,
        evidence=(
            ("ev-a", True, NliLabel.ENTAILMENT),
            ("ev-unassigned", False, NliLabel.NEUTRAL),
        ),
        subclaims=subclaims,
    )
    predicted = [
        ("attr", "sub-a", "ev-a"),
        ("attr", "sub-b", "ev-unassigned"),
    ]

    result = evidence_attribution_metrics([example], predicted)

    assert result.tuple_precision.value == pytest.approx(0.5)
    assert result.tuple_recall.value == 1.0
    assert result.tuple_f1.value == pytest.approx(2 / 3)
    assert result.exact_assignment_accuracy.value == pytest.approx(0.5)
    assert result.exact_assignment_accuracy.denominator == 2
    assert result.eligible_evidence_count == 2
    assert result.true_positive_tuples == 1
    assert result.false_positive_tuples == 1
    assert result.false_negative_tuples == 0


def test_wrong_subclaim_assignment_counts_false_positive_and_negative():
    example = make_averitec_example(
        "wrong-subclaim",
        FinalVerdict.SUPPORTED,
        evidence=(("ev-a", True, NliLabel.ENTAILMENT),),
        subclaims=(
            SubclaimAnnotation("sub-a", "Gold subclaim.", FinalVerdict.SUPPORTED, ("ev-a",)),
            SubclaimAnnotation(
                "sub-b", "Other subclaim.", FinalVerdict.NOT_ENOUGH_EVIDENCE, ()
            ),
        ),
    )
    result = evidence_attribution_metrics(
        [example], [("wrong-subclaim", "sub-b", "ev-a")]
    )

    assert result.tuple_precision.value == 0.0
    assert result.tuple_recall.value == 0.0
    assert result.tuple_f1.value == 0.0
    assert result.wrong_subclaim_count == 1


@pytest.mark.parametrize(
    ("prediction", "expected_wrong_subclaims"),
    [
        (("missing-example", "sub-a", "ev-a"), 0),
        (("attribution-refs", "missing-subclaim", "ev-a"), 1),
        (("attribution-refs", "sub-a", "missing-evidence"), 0),
    ],
)
def test_nonexistent_attribution_references_count_as_false_positives(
    prediction, expected_wrong_subclaims
):
    example = make_averitec_example(
        "attribution-refs",
        FinalVerdict.SUPPORTED,
        evidence=(("ev-a", True, NliLabel.ENTAILMENT),),
        subclaims=(
            SubclaimAnnotation("sub-a", "Gold subclaim.", FinalVerdict.SUPPORTED, ("ev-a",)),
        ),
    )

    result = evidence_attribution_metrics([example], [prediction])

    assert result.true_positive_tuples == 0
    assert result.false_positive_tuples == 1
    assert result.false_negative_tuples == 1
    assert result.wrong_subclaim_count == expected_wrong_subclaims


def test_attribution_eligibility_and_empty_metrics_are_explicit():
    unannotated = make_averitec_example("unannotated")
    result = evidence_attribution_metrics([unannotated], [])

    assert result.annotated_example_count == 0
    assert result.excluded_example_count == 1
    assert result.eligible_evidence_count == 0
    assert result.exact_assignment_accuracy.value is None
    assert "no evidence items" in result.exact_assignment_accuracy.undefined_reason
    assert result.tuple_precision.value is None
    assert result.tuple_recall.value is None
    assert result.tuple_f1.value is None


def test_attribution_rejects_malformed_and_duplicate_prediction_tuples():
    with pytest.raises(ValueError, match="string tuples"):
        evidence_attribution_metrics([], [("example", "subclaim")])
    duplicate = ("example", "subclaim", "evidence")
    with pytest.raises(ValueError, match="duplicate tuples"):
        evidence_attribution_metrics([], [duplicate, duplicate])
