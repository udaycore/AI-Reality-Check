"""Pure metric calculations for the documented evaluation protocol.

These functions calculate values from caller-supplied labels and rankings. They do
not load datasets, run models, or imply that any real-world evaluation has occurred.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import TypeAlias

from evaluation.schema import (
    EvaluationExample,
    FinalVerdict,
    GoldEvidence,
    NliLabel,
)


Label: TypeAlias = str | Enum
EvidenceNliOverrides: TypeAlias = Mapping[tuple[str, str], NliLabel | str | None]
AttributionTuple: TypeAlias = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class MetricValue:
    """A defined metric value or an explicit undefined result and denominator."""

    value: float | None
    denominator: int
    undefined_reason: str | None = None

    @property
    def is_defined(self) -> bool:
        return self.value is not None


@dataclass(frozen=True, slots=True)
class QueryRetrievalMetrics:
    query_id: str
    precision_at_k: MetricValue
    recall_at_k: MetricValue
    reciprocal_rank_at_k: MetricValue
    relevant_evidence_count: int


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    precision_at_k: MetricValue
    recall_at_k: MetricValue
    mean_reciprocal_rank_at_k: MetricValue
    queries: tuple[QueryRetrievalMetrics, ...]
    precision_k: int
    recall_k: int
    mrr_k: int
    query_count: int
    queries_without_relevant_evidence: int


@dataclass(frozen=True, slots=True)
class PerClassMetrics:
    label: str
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    support: int
    predicted_count: int


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    labels: tuple[str, ...]
    accuracy: MetricValue
    macro_f1: MetricValue
    per_class: tuple[PerClassMetrics, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    sample_count: int


@dataclass(frozen=True, slots=True)
class EvidenceStratumMetrics:
    """False-directional performance for one gold insufficient-evidence stratum."""

    stratum: str
    count: int
    false_directional_rate: MetricValue


@dataclass(frozen=True, slots=True)
class InsufficientEvidenceMetrics:
    classification: ClassificationMetrics
    false_directional_rate: MetricValue
    coverage: MetricValue
    selective_error: MetricValue
    evidence_strata: tuple[EvidenceStratumMetrics, ...]
    gold_insufficient_count: int
    gold_conflicting_evidence_count: int


@dataclass(frozen=True, slots=True)
class EvidenceAttributionMetrics:
    tuple_precision: MetricValue
    tuple_recall: MetricValue
    tuple_f1: MetricValue
    exact_assignment_accuracy: MetricValue
    true_positive_tuples: int
    false_positive_tuples: int
    false_negative_tuples: int
    wrong_subclaim_count: int
    annotated_example_count: int
    excluded_example_count: int
    eligible_evidence_count: int


def _undefined(reason: str) -> MetricValue:
    return MetricValue(None, 0, reason)


def _ratio(numerator: int, denominator: int, *, zero_reason: str) -> MetricValue:
    if denominator == 0:
        return _undefined(zero_reason)
    return MetricValue(numerator / denominator, denominator)


def _mean(values: Sequence[MetricValue], *, empty_reason: str) -> MetricValue:
    defined = [metric.value for metric in values if metric.value is not None]
    if not defined:
        return _undefined(empty_reason)
    return MetricValue(sum(defined) / len(defined), len(defined))


def _positive_k(k: int, name: str = "k") -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return k


def _id_sequence(values: Iterable[str], field: str, *, ordered: bool = False) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{field} must be a collection of evidence ID strings.")
    if ordered and not isinstance(values, Sequence):
        raise ValueError(f"{field} must be an ordered sequence of evidence IDs.")
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{field} must be an iterable of evidence ID strings.") from exc
    if any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError(f"{field} must contain only non-empty evidence ID strings.")
    if len(result) != len(set(result)):
        raise ValueError(f"{field} must not contain duplicate evidence IDs.")
    return result


def precision_at_k(
    ranked_evidence_ids: Sequence[str],
    relevant_evidence_ids: Iterable[str],
    *,
    k: int,
) -> MetricValue:
    """Return relevant retrieved IDs in top K divided by fixed denominator K.

    If fewer than K results are returned, unfilled ranks count as non-relevant.
    A query with no relevant gold IDs still has defined precision.
    """
    k = _positive_k(k)
    ranked = _id_sequence(ranked_evidence_ids, "ranked_evidence_ids", ordered=True)
    relevant = set(_id_sequence(relevant_evidence_ids, "relevant_evidence_ids"))
    hits = sum(evidence_id in relevant for evidence_id in ranked[:k])
    return MetricValue(hits / k, k)


def recall_at_k(
    ranked_evidence_ids: Sequence[str],
    relevant_evidence_ids: Iterable[str],
    *,
    k: int,
) -> MetricValue:
    """Return relevant IDs in top K divided by the number of gold relevant IDs."""
    k = _positive_k(k)
    ranked = _id_sequence(ranked_evidence_ids, "ranked_evidence_ids", ordered=True)
    relevant = set(_id_sequence(relevant_evidence_ids, "relevant_evidence_ids"))
    if not relevant:
        return _undefined("Recall is undefined because this query has no relevant gold evidence.")
    hits = sum(evidence_id in relevant for evidence_id in ranked[:k])
    return MetricValue(hits / len(relevant), len(relevant))


def reciprocal_rank_at_k(
    ranked_evidence_ids: Sequence[str],
    relevant_evidence_ids: Iterable[str],
    *,
    k: int,
) -> MetricValue:
    """Return reciprocal rank of the first relevant result within top K.

    A query with relevant gold evidence but no hit in top K receives zero. A query
    with no relevant gold evidence is undefined and is excluded from aggregate MRR.
    """
    k = _positive_k(k)
    ranked = _id_sequence(ranked_evidence_ids, "ranked_evidence_ids", ordered=True)
    relevant = set(_id_sequence(relevant_evidence_ids, "relevant_evidence_ids"))
    if not relevant:
        return _undefined("MRR is undefined because this query has no relevant gold evidence.")
    for rank, evidence_id in enumerate(ranked[:k], start=1):
        if evidence_id in relevant:
            return MetricValue(1.0 / rank, 1)
    return MetricValue(0.0, 1)


def _query_mapping(values: Mapping[str, object], name: str) -> None:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping from query IDs to values.")
    if any(not isinstance(key, str) or not key.strip() for key in values):
        raise ValueError(f"{name} query IDs must be non-empty strings.")


def retrieval_metrics(
    ranked_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, Iterable[str]],
    *,
    precision_k: int = 5,
    recall_k: int = 5,
    mrr_k: int = 10,
) -> RetrievalMetrics:
    """Calculate retrieval metrics independently per query, then macro-average.

    The two mappings must contain identical query IDs. Evidence IDs are compared
    only inside their query, never pooled across claims. Precision is averaged over
    all queries; recall and MRR are averaged only over queries with relevant gold
    evidence. Their denominators are the corresponding numbers of queries.
    """
    precision_k = _positive_k(precision_k, "precision_k")
    recall_k = _positive_k(recall_k, "recall_k")
    mrr_k = _positive_k(mrr_k, "mrr_k")
    _query_mapping(ranked_by_query, "ranked_by_query")
    _query_mapping(relevant_by_query, "relevant_by_query")
    if set(ranked_by_query) != set(relevant_by_query):
        missing_rankings = sorted(set(relevant_by_query) - set(ranked_by_query))
        missing_relevance = sorted(set(ranked_by_query) - set(relevant_by_query))
        raise ValueError(
            "ranked_by_query and relevant_by_query must have identical query IDs; "
            f"missing rankings for {missing_rankings}, missing relevance for {missing_relevance}."
        )

    per_query = []
    for query_id in sorted(ranked_by_query):
        ranked = _id_sequence(
            ranked_by_query[query_id], f"ranked evidence for query {query_id!r}", ordered=True
        )
        relevant = _id_sequence(
            relevant_by_query[query_id], f"relevant evidence for query {query_id!r}"
        )
        per_query.append(
            QueryRetrievalMetrics(
                query_id=query_id,
                precision_at_k=precision_at_k(ranked, relevant, k=precision_k),
                recall_at_k=recall_at_k(ranked, relevant, k=recall_k),
                reciprocal_rank_at_k=reciprocal_rank_at_k(ranked, relevant, k=mrr_k),
                relevant_evidence_count=len(relevant),
            )
        )

    precision_values = [item.precision_at_k for item in per_query]
    recall_values = [item.recall_at_k for item in per_query]
    mrr_values = [item.reciprocal_rank_at_k for item in per_query]
    without_relevant = sum(item.relevant_evidence_count == 0 for item in per_query)
    return RetrievalMetrics(
        precision_at_k=_mean(precision_values, empty_reason="No queries were supplied."),
        recall_at_k=_mean(
            recall_values,
            empty_reason="No queries with relevant gold evidence were supplied.",
        ),
        mean_reciprocal_rank_at_k=_mean(
            mrr_values,
            empty_reason="No queries with relevant gold evidence were supplied.",
        ),
        queries=tuple(per_query),
        precision_k=precision_k,
        recall_k=recall_k,
        mrr_k=mrr_k,
        query_count=len(per_query),
        queries_without_relevant_evidence=without_relevant,
    )


def _label_text(value: Label, field: str) -> str:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} labels must be non-empty strings or schema enum values.")
    return value


def _label_values(values: Iterable[Label], field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError(f"{field} must be an ordered iterable of labels.")
    try:
        return tuple(_label_text(value, field) for value in values)
    except TypeError as exc:
        raise ValueError(f"{field} must be an iterable of labels.") from exc


def classification_metrics(
    y_true: Iterable[Label],
    y_pred: Iterable[Label],
    *,
    labels: Sequence[Label],
) -> ClassificationMetrics:
    """Calculate accuracy, per-class scores, macro F1, and an ordered confusion matrix.

    Undefined per-class precision occurs when no item was predicted for that class;
    undefined recall occurs when the class has no gold examples. Macro F1 is
    undefined if any declared class has neither gold support nor predictions.
    """
    if isinstance(labels, (str, bytes, Mapping, Set)) or not isinstance(labels, Sequence):
        raise ValueError("labels must be an ordered sequence so matrix order is deterministic.")
    label_order = _label_values(labels, "labels")
    if not label_order:
        raise ValueError("labels must contain at least one declared class.")
    if len(label_order) != len(set(label_order)):
        raise ValueError("labels must not contain duplicates.")
    actual = _label_values(y_true, "y_true")
    predicted = _label_values(y_pred, "y_pred")
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same number of labels.")
    known = set(label_order)
    unknown = (set(actual) | set(predicted)) - known
    if unknown:
        raise ValueError(f"y_true or y_pred contains labels not declared in labels: {sorted(unknown)}.")

    label_index = {label: index for index, label in enumerate(label_order)}
    matrix = [[0 for _ in label_order] for _ in label_order]
    for gold, prediction in zip(actual, predicted, strict=True):
        matrix[label_index[gold]][label_index[prediction]] += 1

    per_class = []
    f1_values = []
    undefined_f1_labels = []
    for index, label in enumerate(label_order):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        false_positive = predicted_count - true_positive
        false_negative = support - true_positive
        precision = _ratio(
            true_positive,
            predicted_count,
            zero_reason=f"Precision for {label!r} is undefined because it was never predicted.",
        )
        recall = _ratio(
            true_positive,
            support,
            zero_reason=f"Recall for {label!r} is undefined because it has no gold examples.",
        )
        f1_denominator = 2 * true_positive + false_positive + false_negative
        f1 = _ratio(
            2 * true_positive,
            f1_denominator,
            zero_reason=f"F1 for {label!r} is undefined because it has no gold or predicted examples.",
        )
        if f1.value is None:
            undefined_f1_labels.append(label)
        else:
            f1_values.append(f1.value)
        per_class.append(
            PerClassMetrics(label, precision, recall, f1, support, predicted_count)
        )

    sample_count = len(actual)
    accuracy = _ratio(
        sum(gold == prediction for gold, prediction in zip(actual, predicted, strict=True)),
        sample_count,
        zero_reason="Accuracy is undefined because no examples were supplied.",
    )
    if undefined_f1_labels:
        macro_f1 = _undefined(
            "Macro F1 is undefined because these declared classes have no gold or predicted "
            f"examples: {', '.join(undefined_f1_labels)}."
        )
    else:
        macro_f1 = MetricValue(sum(f1_values) / len(label_order), len(label_order))

    return ClassificationMetrics(
        labels=label_order,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=tuple(per_class),
        confusion_matrix=tuple(tuple(row) for row in matrix),
        sample_count=sample_count,
    )


_FINAL_LABELS = tuple(FinalVerdict)
_DIRECTIONAL_VERDICTS = {FinalVerdict.SUPPORTED, FinalVerdict.REFUTED}
_STRATUM_NAMES = (
    "no_relevant_evidence",
    "nli_label_unavailable",
    "relevant_neutral_only",
    "relevant_directional_or_mixed",
    "relevant_conflicting_nli",
)


def _final_verdict(value: Label, field: str) -> FinalVerdict:
    text = _label_text(value, field)
    try:
        return FinalVerdict(text)
    except ValueError as exc:
        allowed = ", ".join(label.value for label in FinalVerdict)
        raise ValueError(f"{field} must be one of: {allowed}.") from exc


def _nli_label(value: NliLabel | str | None, field: str) -> NliLabel | None:
    if value is None:
        return None
    text = _label_text(value, field)
    try:
        return NliLabel(text)
    except ValueError as exc:
        allowed = ", ".join(label.value for label in NliLabel)
        raise ValueError(f"{field} must be one of: {allowed}, or None for unavailable.") from exc


def _record_predictions(
    examples: Sequence[EvaluationExample], predictions: Mapping[str, Label]
) -> dict[str, FinalVerdict]:
    if not isinstance(predictions, Mapping):
        raise ValueError("predictions must map example IDs to final verdict labels.")
    expected_ids = {example.example_id for example in examples}
    if any(not isinstance(key, str) or not key.strip() for key in predictions):
        raise ValueError("prediction example IDs must be non-empty strings.")
    if set(predictions) != expected_ids:
        raise ValueError(
            "predictions must contain exactly one label for each example; "
            f"missing={sorted(expected_ids - set(predictions))}, "
            f"unknown={sorted(set(predictions) - expected_ids)}."
        )
    return {key: _final_verdict(value, f"prediction for {key!r}") for key, value in predictions.items()}


def _stratum_for_example(
    example: EvaluationExample,
    nli_overrides: EvidenceNliOverrides | None,
) -> str:
    relevant = [evidence for evidence in example.evidence if evidence.relevant_to_claim]
    if not relevant:
        return "no_relevant_evidence"

    labels = []
    for evidence in relevant:
        if nli_overrides is None:
            raw_label = evidence.nli_label
        else:
            # A missing key in an explicit override map means unavailable; it does
            # not silently fall back to the schema's gold NLI label.
            raw_label = nli_overrides.get((example.example_id, evidence.evidence_id))
        labels.append(_nli_label(raw_label, "evidence NLI label"))
    if any(label is None for label in labels):
        return "nli_label_unavailable"
    available = set(labels)
    if NliLabel.ENTAILMENT in available and NliLabel.CONTRADICTION in available:
        return "relevant_conflicting_nli"
    if available == {NliLabel.NEUTRAL}:
        return "relevant_neutral_only"
    return "relevant_directional_or_mixed"


def insufficient_evidence_metrics(
    examples: Iterable[EvaluationExample],
    predictions: Mapping[str, Label],
    *,
    evidence_nli_labels: EvidenceNliOverrides | None = None,
) -> InsufficientEvidenceMetrics:
    """Measure abstention behavior and evidence strata using adjudicated records.

    When ``evidence_nli_labels`` is omitted, schema gold NLI labels define strata.
    When provided, it is treated as the explicit NLI label inventory: absent keys
    and values of None are counted as unavailable rather than inferred as neutral.
    Keys are ``(example_id, evidence_id)`` pairs.
    """
    values = tuple(examples)
    if any(not isinstance(item, EvaluationExample) for item in values):
        raise ValueError("examples must contain EvaluationExample records.")
    example_ids = [item.example_id for item in values]
    if len(example_ids) != len(set(example_ids)):
        raise ValueError("examples must not contain duplicate example IDs.")
    predicted = _record_predictions(values, predictions)

    available_evidence_keys = {
        (example.example_id, evidence.evidence_id)
        for example in values
        for evidence in example.evidence
    }
    if evidence_nli_labels is not None:
        if not isinstance(evidence_nli_labels, Mapping):
            raise ValueError("evidence_nli_labels must map (example_id, evidence_id) pairs to labels.")
        for key in evidence_nli_labels:
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or any(not isinstance(part, str) or not part.strip() for part in key)
            ):
                raise ValueError("evidence_nli_labels keys must be (example_id, evidence_id) string pairs.")
        unknown_keys = set(evidence_nli_labels) - available_evidence_keys
        if unknown_keys:
            raise ValueError(
                f"evidence_nli_labels contains unknown evidence references: {sorted(unknown_keys)}."
            )
        for key, label in evidence_nli_labels.items():
            _nli_label(label, f"evidence_nli_labels[{key!r}]")

    gold = [example.verdict for example in values]
    predicted_ordered = [predicted[example.example_id] for example in values]
    classification = classification_metrics(gold, predicted_ordered, labels=_FINAL_LABELS)
    insufficient = FinalVerdict.NOT_ENOUGH_EVIDENCE
    insufficient_examples = [
        example for example in values if example.verdict == insufficient
    ]
    false_directional = sum(
        predicted[example.example_id] in _DIRECTIONAL_VERDICTS
        for example in insufficient_examples
    )
    covered = [
        example for example in values if predicted[example.example_id] != insufficient
    ]
    selective_errors = sum(
        predicted[example.example_id] != example.verdict for example in covered
    )

    stratum_counts = Counter()
    stratum_false_directional = Counter()
    for example in insufficient_examples:
        stratum = _stratum_for_example(example, evidence_nli_labels)
        stratum_counts[stratum] += 1
        if predicted[example.example_id] in _DIRECTIONAL_VERDICTS:
            stratum_false_directional[stratum] += 1
    strata = tuple(
        EvidenceStratumMetrics(
            stratum=name,
            count=stratum_counts[name],
            false_directional_rate=_ratio(
                stratum_false_directional[name],
                stratum_counts[name],
                zero_reason=f"False-directional rate is undefined: no gold insufficient cases in {name}.",
            ),
        )
        for name in _STRATUM_NAMES
    )

    return InsufficientEvidenceMetrics(
        classification=classification,
        false_directional_rate=_ratio(
            false_directional,
            len(insufficient_examples),
            zero_reason="False-directional rate is undefined because there are no gold "
            "Not Enough Evidence examples.",
        ),
        coverage=_ratio(
            len(covered),
            len(values),
            zero_reason="Coverage is undefined because no examples were supplied.",
        ),
        selective_error=_ratio(
            selective_errors,
            len(covered),
            zero_reason="Selective error is undefined because there are no covered examples.",
        ),
        evidence_strata=strata,
        gold_insufficient_count=len(insufficient_examples),
        gold_conflicting_evidence_count=sum(
            example.verdict == FinalVerdict.CONFLICTING_EVIDENCE for example in values
        ),
    )


def _attribution_tuple(value: object, field: str) -> AttributionTuple:
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or any(not isinstance(part, str) or not part.strip() for part in value)
    ):
        raise ValueError(f"{field} entries must be (example_id, subclaim_id, evidence_id) string tuples.")
    return value


def evidence_attribution_metrics(
    examples: Iterable[EvaluationExample],
    predicted_assignments: Iterable[AttributionTuple],
) -> EvidenceAttributionMetrics:
    """Compare predicted evidence-to-subclaim tuples against adjudicated annotations.

    An example qualifies when it contains at least one ``SubclaimAnnotation``.
    Exact assignment accuracy covers every evidence item in every qualifying
    example, including evidence with an empty gold subclaim assignment. Examples
    without subclaim annotations are excluded from exact accuracy. Extra predicted
    tuples remain false positives in tuple metrics, including references outside
    the annotated examples.
    """
    values = tuple(examples)
    if any(not isinstance(item, EvaluationExample) for item in values):
        raise ValueError("examples must contain EvaluationExample records.")
    ids = [example.example_id for example in values]
    if len(ids) != len(set(ids)):
        raise ValueError("examples must not contain duplicate example IDs.")
    if isinstance(predicted_assignments, (str, bytes, Mapping)):
        raise ValueError("predicted_assignments must be an iterable of attribution tuples.")
    try:
        predicted_list = tuple(
            _attribution_tuple(item, "predicted_assignments") for item in predicted_assignments
        )
    except TypeError as exc:
        raise ValueError("predicted_assignments must be an iterable of attribution tuples.") from exc
    if len(predicted_list) != len(set(predicted_list)):
        raise ValueError("predicted_assignments must not contain duplicate tuples.")

    gold_tuples: set[AttributionTuple] = set()
    gold_by_evidence: dict[tuple[str, str], set[str]] = defaultdict(set)
    eligible_items: list[tuple[str, str]] = []
    qualifying_ids = set()
    for example in values:
        if not example.subclaims:
            continue
        qualifying_ids.add(example.example_id)
        for evidence in example.evidence:
            eligible_items.append((example.example_id, evidence.evidence_id))
        for subclaim in example.subclaims:
            for evidence_id in subclaim.evidence_ids:
                gold_tuples.add((example.example_id, subclaim.subclaim_id, evidence_id))
                gold_by_evidence[(example.example_id, evidence_id)].add(subclaim.subclaim_id)

    predicted_set = set(predicted_list)
    true_positives = len(gold_tuples & predicted_set)
    false_positives = len(predicted_set - gold_tuples)
    false_negatives = len(gold_tuples - predicted_set)
    tuple_precision = _ratio(
        true_positives,
        len(predicted_set),
        zero_reason="Attribution precision is undefined because no tuples were predicted.",
    )
    tuple_recall = _ratio(
        true_positives,
        len(gold_tuples),
        zero_reason="Attribution recall is undefined because no gold tuples were annotated.",
    )
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    tuple_f1 = _ratio(
        2 * true_positives,
        f1_denominator,
        zero_reason="Attribution F1 is undefined because there are no gold or predicted tuples.",
    )

    predicted_by_evidence: dict[tuple[str, str], set[str]] = defaultdict(set)
    for example_id, subclaim_id, evidence_id in predicted_set:
        predicted_by_evidence[(example_id, evidence_id)].add(subclaim_id)
    exact_matches = sum(
        predicted_by_evidence.get(item, set()) == gold_by_evidence.get(item, set())
        for item in eligible_items
    )
    exact_accuracy = _ratio(
        exact_matches,
        len(eligible_items),
        zero_reason="Exact assignment accuracy is undefined because no evidence items belong "
        "to examples with annotated subclaims.",
    )
    wrong_subclaims = sum(
        (example_id, subclaim_id, evidence_id) not in gold_tuples
        and bool(gold_by_evidence.get((example_id, evidence_id)))
        for example_id, subclaim_id, evidence_id in predicted_set
    )

    return EvidenceAttributionMetrics(
        tuple_precision=tuple_precision,
        tuple_recall=tuple_recall,
        tuple_f1=tuple_f1,
        exact_assignment_accuracy=exact_accuracy,
        true_positive_tuples=true_positives,
        false_positive_tuples=false_positives,
        false_negative_tuples=false_negatives,
        wrong_subclaim_count=wrong_subclaims,
        annotated_example_count=len(qualifying_ids),
        excluded_example_count=len(values) - len(qualifying_ids),
        eligible_evidence_count=len(eligible_items),
    )
