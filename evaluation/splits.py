"""Reproducible split assignment and cross-split leakage checks."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import replace
from difflib import SequenceMatcher
from math import isfinite
from typing import Iterable

from evaluation.schema import DatasetFamily, EvaluationExample, EvaluationSplit


class SplitValidationError(ValueError):
    """Raised when split assignments are invalid or leak linked records."""


def normalize_claim(claim: str) -> str:
    """Normalize text for exact duplicate detection, without rewriting its source value."""
    if not isinstance(claim, str):
        raise SplitValidationError("claim must be a string for duplicate detection.")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", claim).casefold()).strip()


def _validate_examples(examples: Iterable[EvaluationExample]) -> tuple[EvaluationExample, ...]:
    values = tuple(examples)
    if not values:
        raise SplitValidationError("At least one evaluation example is required.")
    if any(not isinstance(item, EvaluationExample) for item in values):
        raise SplitValidationError("All split records must be EvaluationExample instances.")
    ids = [item.example_id for item in values]
    if len(ids) != len(set(ids)):
        raise SplitValidationError("Duplicate example_id values are not allowed in split checks.")
    return values


def _group_keys(example: EvaluationExample) -> set[tuple[str, str]]:
    keys = {("claim", normalize_claim(example.claim))}
    for source in example.sources:
        keys.add(("source", source.source_id.casefold().strip()))
        if source.document_id and source.document_id.strip():
            keys.add(("document", source.document_id.casefold().strip()))
    for evidence in example.evidence:
        keys.add(("evidence_id", evidence.evidence_id.casefold().strip()))
        keys.add(("evidence_text", normalize_claim(evidence.text)))
    return keys


class _DisjointSet:
    """Union-find structure for merging linked records without list searches."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _text_records(
    examples: tuple[EvaluationExample, ...],
) -> dict[str, list[tuple[str, EvaluationSplit, str, int]]]:
    texts: dict[str, list[tuple[str, EvaluationSplit, str, int]]] = {
        "claim": [],
        "evidence": [],
    }
    for index, example in enumerate(examples):
        texts["claim"].append(
            (normalize_claim(example.claim), example.split, example.example_id, index)
        )
        texts["evidence"].extend(
            (normalize_claim(item.text), example.split, example.example_id, index)
            for item in example.evidence
        )
    return texts


def _near_duplicate_pairs(
    records: list[tuple[str, EvaluationSplit, str, int]],
    similarity_threshold: float,
    *,
    cross_splits_only: bool,
) -> Iterable[tuple[tuple[str, EvaluationSplit, str, int], tuple[str, EvaluationSplit, str, int]]]:
    """Yield verified near duplicates after safe length and quick-ratio filtering.

    SequenceMatcher.quick_ratio() is an upper bound on ratio(), so it can reject
    candidates without discarding a pair that would meet the requested cutoff.
    The length window uses SequenceMatcher's maximum possible ratio for two lengths.
    """
    ordered = sorted(records, key=lambda item: (len(item[0]), item[0], item[2], item[3]))
    for left_index, left in enumerate(ordered):
        left_text, left_split, _, _ = left
        left_length = len(left_text)
        if not left_length:
            continue
        # For lengths m <= n, the greatest possible SequenceMatcher ratio is
        # 2m/(m+n); longer candidates beyond this bound cannot meet the cutoff.
        max_right_length = left_length * (2.0 - similarity_threshold) / similarity_threshold
        for right_index in range(left_index + 1, len(ordered)):
            right = ordered[right_index]
            right_text, right_split, _, _ = right
            if len(right_text) > max_right_length:
                break
            if not right_text or left_text == right_text:
                continue
            if cross_splits_only and left_split == right_split:
                continue
            matcher = SequenceMatcher(None, left_text, right_text, autojunk=False)
            if matcher.quick_ratio() < similarity_threshold:
                continue
            if matcher.ratio() >= similarity_threshold:
                yield left, right


def validate_split_leakage(
    examples: Iterable[EvaluationExample], *, similarity_threshold: float = 0.97
) -> None:
    """Reject cross-split identifier, normalized text, and near-duplicate overlap.

    The configurable 0.97 string-similarity cutoff is an initial review threshold,
    not a scientifically validated value. It should be checked against the actual
    corpus before relying on automated screening alone.
    """
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not isfinite(similarity_threshold)
        or not 0 < similarity_threshold <= 1
    ):
        raise SplitValidationError("similarity_threshold must be a finite number in (0, 1].")
    values = _validate_examples(examples)
    locations: dict[tuple[str, str], dict[EvaluationSplit, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for example in values:
        for key in _group_keys(example):
            locations[key][example.split].append(example.example_id)

    problems = []
    for (kind, value), split_examples in locations.items():
        if len(split_examples) > 1:
            split_names = ", ".join(sorted(split.value for split in split_examples))
            problems.append(
                f"{kind} {value!r} appears in multiple splits ({split_names}); "
                f"examples: {', '.join(sorted(i for ids in split_examples.values() for i in ids))}."
            )
    for kind, records in _text_records(values).items():
        for left, right in _near_duplicate_pairs(
            records, float(similarity_threshold), cross_splits_only=True
        ):
            problems.append(
                f"near-duplicate {kind} text between examples {left[2]!r} and {right[2]!r} "
                f"across {left[1].value} and {right[1].value} "
                f"(similarity threshold {similarity_threshold:.2f})."
            )
    if problems:
        raise SplitValidationError("Split leakage detected: " + " ".join(sorted(problems)))


def _components(
    examples: tuple[EvaluationExample, ...], similarity_threshold: float
) -> list[tuple[tuple[str, ...], list[int]]]:
    """Group records linked by exact IDs/text and near-duplicate claim/evidence text."""
    sets = _DisjointSet(len(examples))
    first_seen: dict[tuple[str, str], int] = {}
    for index, example in enumerate(examples):
        for key in sorted(_group_keys(example)):
            previous_index = first_seen.setdefault(key, index)
            sets.union(index, previous_index)

    for records in _text_records(examples).values():
        for left, right in _near_duplicate_pairs(
            records, similarity_threshold, cross_splits_only=False
        ):
            sets.union(left[3], right[3])

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(examples)):
        grouped[sets.find(index)].append(index)
    components = []
    for members in grouped.values():
        stable_id = tuple(sorted(examples[index].example_id for index in members))
        components.append((stable_id, members))
    return sorted(components, key=lambda component: component[0])


def assign_reproducible_splits(
    examples: Iterable[EvaluationExample],
    *,
    seed: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    similarity_threshold: float = 0.97,
) -> tuple[EvaluationExample, ...]:
    """Assign AI-specific records deterministically while keeping linked groups intact.

    Fractions are approximate because connected claim/document/source groups are
    indivisible. Existing split values are ignored for these AI-specific records.
    Group identifiers are sorted before seeded randomization, so assignments do
    not depend on the order of input records.
    """
    values = _validate_examples(examples)
    if any(item.family != DatasetFamily.AI_SPECIFIC for item in values):
        raise SplitValidationError(
            "Automatic split assignment is only for AI-specific records; preserve official "
            "AVeriTeC split assignments."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitValidationError("seed must be an integer (bool is not accepted).")
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in fractions):
        raise SplitValidationError("split fractions must be numeric values.")
    if any(not isfinite(value) for value in fractions):
        raise SplitValidationError("split fractions must be finite numeric values.")
    if any(value <= 0 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise SplitValidationError("train, validation, and test fractions must be positive and sum to 1.")
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not isfinite(similarity_threshold)
        or not 0 < similarity_threshold <= 1
    ):
        raise SplitValidationError("similarity_threshold must be a finite number in (0, 1].")

    groups = _components(values, float(similarity_threshold))
    if len(groups) < 3:
        raise SplitValidationError(
            "At least three independent claim/document/source groups are needed to populate "
            "train, validation, and test without leakage."
        )

    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda group: len(group[1]), reverse=True)
    split_values = (
        EvaluationSplit.TRAIN,
        EvaluationSplit.VALIDATION,
        EvaluationSplit.TEST,
    )
    targets = [fraction * len(values) for fraction in fractions]
    counts = [0, 0, 0]
    assignments: dict[int, EvaluationSplit] = {}
    for _, members in groups:
        available = [index for index, count in enumerate(counts) if count == 0]
        candidates = available or list(range(3))
        selected = min(candidates, key=lambda index: (counts[index] / targets[index], index))
        for item_index in members:
            assignments[item_index] = split_values[selected]
        counts[selected] += len(members)

    assigned = tuple(replace(item, split=assignments[index]) for index, item in enumerate(values))
    validate_split_leakage(assigned, similarity_threshold=similarity_threshold)
    return assigned
