"""Independent annotation agreement reports, separate from system metrics.

The report uses observed annotations only. Missing values are counted and
excluded from paired comparisons rather than treated as negative labels.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable

from evaluation.schema import DatasetFamily, EvaluationExample, FinalVerdict


class AnnotationQualityError(ValueError):
    """Raised when annotation-quality inputs are outside the AI-specific track."""


def _rate(disagreements: int, comparisons: int) -> dict[str, float | None | str]:
    if comparisons == 0:
        return {"value": None, "reason": "No complete paired judgments were available."}
    return {"value": disagreements / comparisons, "reason": None}


def _evidence_pair_report(examples: tuple[EvaluationExample, ...]) -> dict[str, object]:
    categories: dict[str, dict[str, object]] = {}
    counters: dict[str, dict[str, int]] = {
        key: {"comparisons": 0, "disagreements": 0, "missing_comparisons": 0}
        for key in ("evidence_selection", "relevance", "nli", "subclaim_assignment")
    }

    for example in examples:
        if len(example.annotations) != 2:
            for key in ("evidence_selection", "subclaim_assignment"):
                counters[key]["missing_comparisons"] += 1
            targets = tuple(subclaim.subclaim_id for subclaim in example.subclaims)
            expected_pair_count = len(example.evidence) * len(targets or (None,))
            for key in ("relevance", "nli"):
                counters[key]["missing_comparisons"] += expected_pair_count
            continue
        left, right = example.annotations

        for key, a_value, b_value in (
            ("evidence_selection", left.evidence_ids, right.evidence_ids),
            ("subclaim_assignment", left.subclaim_evidence, right.subclaim_evidence),
        ):
            values = counters[key]
            if a_value is None or b_value is None:
                values["missing_comparisons"] += 1
            else:
                values["comparisons"] += 1
                if set(a_value) != set(b_value):
                    values["disagreements"] += 1

        left_judgments = {
            (item.evidence_id, item.subclaim_id): item for item in left.evidence_judgments or ()
        }
        right_judgments = {
            (item.evidence_id, item.subclaim_id): item for item in right.evidence_judgments or ()
        }
        targets = tuple(subclaim.subclaim_id for subclaim in example.subclaims)
        expected_keys = {
            (item.evidence_id, target)
            for item in example.evidence
            for target in (targets if targets else (None,))
        }
        keys = left_judgments.keys() | right_judgments.keys() | expected_keys
        for key in keys:
            first = left_judgments.get(key)
            second = right_judgments.get(key)
            for name, field_name in (("relevance", "relevant_to_claim"), ("nli", "nli_label")):
                value_a = getattr(first, field_name) if first else None
                value_b = getattr(second, field_name) if second else None
                values = counters[name]
                if value_a is None or value_b is None:
                    values["missing_comparisons"] += 1
                else:
                    values["comparisons"] += 1
                    if value_a != value_b:
                        values["disagreements"] += 1

    for key, values in counters.items():
        n = values["comparisons"]
        d = values["disagreements"]
        categories[key] = {
            **values,
            "disagreement_rate": _rate(d, n),
            "agreement_rate": _rate(n - d, n),
        }
    return categories


def annotation_quality_report(examples: Iterable[EvaluationExample]) -> dict[str, object]:
    """Return four-class verdict agreement and separate evidence-level rates.

    Each example is expected to have at most two independent annotation
    records. If exactly two are present, their annotator IDs define stable
    report columns. Verdict statistics use only records where both verdicts
    are present. The class counts include all observed non-missing judgments,
    including an unpaired one.
    """
    records = tuple(examples)
    invalid = [
        str(getattr(example, "example_id", f"record {index}"))
        for index, example in enumerate(records)
        if not isinstance(example, EvaluationExample)
        or example.family != DatasetFamily.AI_SPECIFIC
    ]
    if invalid:
        raise AnnotationQualityError(
            "Annotation-quality reporting accepts AI-specific EvaluationExample records only; "
            "unsupported or non-AI-specific records: " + ", ".join(invalid[:8]) + "."
        )
    verdict_counts: dict[str, Counter[str]] = {}
    paired: list[tuple[str, str, FinalVerdict, FinalVerdict]] = []
    missing_annotation_slots = 0
    missing_verdict_pairs = 0
    for example in records:
        annotations = tuple(sorted(example.annotations, key=lambda item: item.annotator_id))
        missing_annotation_slots += max(0, 2 - len(annotations))
        for annotation in annotations:
            counts = verdict_counts.setdefault(annotation.annotator_id, Counter())
            if annotation.verdict is not None:
                counts[annotation.verdict.value] += 1
        if len(annotations) != 2:
            missing_verdict_pairs += 1
            continue
        left, right = annotations
        if left.verdict is None or right.verdict is None:
            missing_verdict_pairs += 1
            continue
        paired.append((left.annotator_id, right.annotator_id, left.verdict, right.verdict))

    n = len(paired)
    pair_groups: dict[tuple[str, str], list[tuple[FinalVerdict, FinalVerdict]]] = defaultdict(list)
    for left_id, right_id, left_verdict, right_verdict in paired:
        pair_groups[(left_id, right_id)].append((left_verdict, right_verdict))

    def pair_stats(ratings: list[tuple[FinalVerdict, FinalVerdict]]) -> dict[str, object]:
        pair_n = len(ratings)
        agreements = sum(left == right for left, right in ratings)
        raw = agreements / pair_n if pair_n else None
        if not pair_n:
            expected = None
            kappa = None
            reason = "Cohen's kappa is undefined because there are no paired non-missing verdicts."
        else:
            left_counts = Counter(left.value for left, _ in ratings)
            right_counts = Counter(right.value for _, right in ratings)
            expected = sum(
                (left_counts[label.value] / pair_n) * (right_counts[label.value] / pair_n)
                for label in FinalVerdict
            )
            denominator = 1.0 - expected
            if denominator == 0:
                kappa = None
                reason = (
                    "Cohen's kappa is undefined because expected agreement is 1.0, "
                    "so its denominator (1 - expected agreement) is zero."
                )
            else:
                kappa = (raw - expected) / denominator
                reason = None
        paired_counts = {
            side: {
                label.value: Counter(
                    (left if side == "first" else right).value
                    for left, right in ratings
                ).get(label.value, 0)
                for label in FinalVerdict
            }
            for side in ("first", "second")
        }
        return {
            "paired_sample_size": pair_n,
            "class_counts": paired_counts,
            "raw_agreement": {
                "value": raw,
                "reason": None if raw is not None else "No paired non-missing verdicts.",
            },
            "expected_agreement": expected,
            "cohens_kappa": {"value": kappa, "reason": reason},
        }

    pair_reports = {
        f"{left_id}|{right_id}": pair_stats(ratings)
        for (left_id, right_id), ratings in sorted(pair_groups.items())
    }
    class_counts = {
        annotator_id: {
            verdict.value: counts.get(verdict.value, 0)
            for verdict in FinalVerdict
        }
        for annotator_id, counts in sorted(verdict_counts.items())
    }
    if n == 0:
        kappa_value = None
        kappa_reason = "Cohen's kappa is undefined because there are no paired non-missing verdicts."
        expected_agreement = None
        raw_agreement = None
        raw_reason = "No paired non-missing verdicts."
    elif len(pair_groups) > 1:
        kappa_value = None
        expected_agreement = None
        raw_agreement = None
        raw_reason = "Multiple annotator pairs are present; consult pair-specific agreement results."
        kappa_reason = "Kappa is reported separately for each annotator pair."
    else:
        only_stats = next(iter(pair_reports.values()))
        raw_agreement = only_stats["raw_agreement"]["value"]
        raw_reason = only_stats["raw_agreement"]["reason"]
        expected_agreement = only_stats["expected_agreement"]
        kappa_value = only_stats["cohens_kappa"]["value"]
        kappa_reason = only_stats["cohens_kappa"]["reason"]

    return {
        "records_total": len(records),
        "verdict_agreement": {
            "paired_sample_size": n,
            "paired_sample_sizes_by_annotator_pair": {
                key: item["paired_sample_size"] for key, item in pair_reports.items()
            },
            "missing_annotation_slots": missing_annotation_slots,
            "missing_verdict_pairs": missing_verdict_pairs,
            "class_counts_by_annotator": class_counts,
            "raw_agreement": {
                "value": raw_agreement,
                "reason": raw_reason,
            },
            "cohens_kappa": {"value": kappa_value, "reason": kappa_reason},
            "expected_agreement": expected_agreement,
            "class_order": [item.value for item in FinalVerdict],
            "by_annotator_pair": pair_reports,
        },
        "evidence_level_agreement": _evidence_pair_report(records),
    }
