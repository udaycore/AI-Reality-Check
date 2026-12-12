"""Reproducible split assignment and cross-split leakage checks."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from hashlib import sha256
from math import isfinite
from typing import Iterable

from evaluation.schema import DatasetFamily, EvaluationExample, EvaluationSplit
from evaluation.source_identity import (
    SOURCE_IDENTITY_POLICY_VERSION,
    SourceIdentityError,
    canonical_source_url,
)


class SplitValidationError(ValueError):
    """Raised when split assignments are invalid or leak linked records."""


SPLIT_AUDIT_POLICY_VERSION = "structured-split-audit-v1"
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.97
SPLIT_CONFIGURATION_SCHEMA_VERSION = 1
SPLIT_ALGORITHM_ID = "grouped-seeded-greedy"
SPLIT_ALGORITHM_VERSION = "1"
SPLIT_GROUPING_POLICY_VERSION = "connected-components-v1"
SPLIT_TEXT_NORMALIZATION_VERSION = "nfkc-casefold-whitespace-v1"
SPLIT_NEAR_DUPLICATE_ALGORITHM = "sequence-matcher-ratio-autojunk-false-v1"
SPLIT_RANDOMIZATION_POLICY_VERSION = "python-random-shuffle-stable-component-order-v1"


@dataclass(frozen=True, slots=True)
class SplitConfiguration:
    """Validated, versioned inputs that materially determine split assignments."""

    seed: int
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD
    schema_version: int = SPLIT_CONFIGURATION_SCHEMA_VERSION
    algorithm_id: str = SPLIT_ALGORITHM_ID
    algorithm_version: str = SPLIT_ALGORITHM_VERSION
    grouping_policy_version: str = SPLIT_GROUPING_POLICY_VERSION
    text_normalization_version: str = SPLIT_TEXT_NORMALIZATION_VERSION
    near_duplicate_algorithm: str = SPLIT_NEAR_DUPLICATE_ALGORITHM
    randomization_policy_version: str = SPLIT_RANDOMIZATION_POLICY_VERSION
    audit_policy_version: str = SPLIT_AUDIT_POLICY_VERSION
    source_url_normalization_version: str = SOURCE_IDENTITY_POLICY_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SPLIT_CONFIGURATION_SCHEMA_VERSION
        ):
            raise SplitValidationError("Unsupported split configuration schema_version.")
        if self.algorithm_id != SPLIT_ALGORITHM_ID or self.algorithm_version != SPLIT_ALGORITHM_VERSION:
            raise SplitValidationError("Unsupported split assignment algorithm or version.")
        if self.grouping_policy_version != SPLIT_GROUPING_POLICY_VERSION:
            raise SplitValidationError("Unsupported split grouping policy version.")
        if self.text_normalization_version != SPLIT_TEXT_NORMALIZATION_VERSION:
            raise SplitValidationError("Unsupported split text normalization version.")
        if self.near_duplicate_algorithm != SPLIT_NEAR_DUPLICATE_ALGORITHM:
            raise SplitValidationError("Unsupported near-duplicate algorithm.")
        if self.randomization_policy_version != SPLIT_RANDOMIZATION_POLICY_VERSION:
            raise SplitValidationError("Unsupported split randomization policy version.")
        if self.audit_policy_version != SPLIT_AUDIT_POLICY_VERSION:
            raise SplitValidationError("Unsupported split audit policy version.")
        if self.source_url_normalization_version != SOURCE_IDENTITY_POLICY_VERSION:
            raise SplitValidationError("Unsupported source URL normalization version.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise SplitValidationError("seed must be an integer (bool is not accepted).")
        fractions = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in fractions):
            raise SplitValidationError("split fractions must be numeric values.")
        if any(not isfinite(value) for value in fractions):
            raise SplitValidationError("split fractions must be finite numeric values.")
        if any(value <= 0 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
            raise SplitValidationError("train, validation, and test fractions must be positive and sum to 1.")
        threshold = _validate_similarity_threshold(self.near_duplicate_threshold)
        object.__setattr__(self, "train_fraction", float(self.train_fraction))
        object.__setattr__(self, "validation_fraction", float(self.validation_fraction))
        object.__setattr__(self, "test_fraction", float(self.test_fraction))
        object.__setattr__(self, "near_duplicate_threshold", threshold)

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-compatible configuration representation."""
        return {
            "schema_version": self.schema_version,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": self.algorithm_version,
            "seed": self.seed,
            "requested_fractions": {
                "train": self.train_fraction,
                "validation": self.validation_fraction,
                "test": self.test_fraction,
            },
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "grouping_policy_version": self.grouping_policy_version,
            "text_normalization_version": self.text_normalization_version,
            "near_duplicate_algorithm": self.near_duplicate_algorithm,
            "randomization_policy_version": self.randomization_policy_version,
            "audit_policy_version": self.audit_policy_version,
            "source_url_normalization_version": self.source_url_normalization_version,
        }

    @classmethod
    def from_dict(cls, value: object) -> "SplitConfiguration":
        """Parse a strict JSON configuration; unknown or missing keys fail closed."""
        expected = {
            "schema_version", "algorithm_id", "algorithm_version", "seed",
            "requested_fractions", "near_duplicate_threshold", "grouping_policy_version",
            "text_normalization_version", "near_duplicate_algorithm",
            "randomization_policy_version", "audit_policy_version",
            "source_url_normalization_version",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise SplitValidationError("Split configuration has missing or unsupported fields.")
        fractions = value["requested_fractions"]
        if not isinstance(fractions, dict) or set(fractions) != {"train", "validation", "test"}:
            raise SplitValidationError("requested_fractions must define train, validation, and test.")
        return cls(
            seed=value["seed"],
            train_fraction=fractions["train"],
            validation_fraction=fractions["validation"],
            test_fraction=fractions["test"],
            near_duplicate_threshold=value["near_duplicate_threshold"],
            schema_version=value["schema_version"],
            algorithm_id=value["algorithm_id"],
            algorithm_version=value["algorithm_version"],
            grouping_policy_version=value["grouping_policy_version"],
            text_normalization_version=value["text_normalization_version"],
            near_duplicate_algorithm=value["near_duplicate_algorithm"],
            randomization_policy_version=value["randomization_policy_version"],
            audit_policy_version=value["audit_policy_version"],
            source_url_normalization_version=value["source_url_normalization_version"],
        )


@dataclass(frozen=True, slots=True)
class SplitAssignmentVerification:
    """Deterministic recomputation results for actual split values."""

    configuration: dict[str, object]
    verified: bool
    expected_assignments: tuple[tuple[str, str], ...]
    actual_assignments: tuple[tuple[str, str], ...]
    mismatches: tuple[dict[str, str], ...]
    actual_counts: dict[str, int]
    actual_fractions: dict[str, float]
    connected_group_integrity: bool
    connected_group_violations: tuple[tuple[str, ...], ...]
    input_order_independent: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "configuration": self.configuration,
            "verified": self.verified,
            "expected_assignments": [
                {"example_id": key, "split": split} for key, split in self.expected_assignments
            ],
            "actual_assignments": [
                {"example_id": key, "split": split} for key, split in self.actual_assignments
            ],
            "mismatches": [dict(item) for item in self.mismatches],
            "actual_counts": dict(self.actual_counts),
            "actual_fractions": dict(self.actual_fractions),
            "connected_group_integrity": self.connected_group_integrity,
            "connected_group_violations": [list(group) for group in self.connected_group_violations],
            "input_order_independent": self.input_order_independent,
        }


@dataclass(frozen=True, slots=True)
class SplitAuditFinding:
    """One deterministic duplicate group or near-duplicate pair."""

    duplicate_type: str
    matching_basis: str
    match_key: str
    example_ids: tuple[str, ...]
    splits: tuple[str, ...]
    pair_count: int
    severity: str
    similarity: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "duplicate_type": self.duplicate_type,
            "matching_basis": self.matching_basis,
            "match_key": self.match_key,
            "example_ids": list(self.example_ids),
            "splits": list(self.splits),
            "pair_count": self.pair_count,
            "severity": self.severity,
            "similarity": self.similarity,
        }


@dataclass(frozen=True, slots=True)
class InvalidSourceURL:
    """A source citation that could not be safely assigned a canonical key."""

    example_id: str
    source_id: str
    reason: str
    severity: str = "blocking"

    def to_dict(self) -> dict[str, str]:
        return {
            "example_id": self.example_id,
            "source_id": self.source_id,
            "reason": self.reason,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class SplitAuditComponent:
    """Connected assignment component; membership does not imply all-pairs matches."""

    component_key: str
    example_ids: tuple[str, ...]
    splits: tuple[str, ...]

    @property
    def record_count(self) -> int:
        return len(self.example_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "component_key": self.component_key,
            "example_ids": list(self.example_ids),
            "record_count": self.record_count,
            "splits": list(self.splits),
            "membership_is_transitive": True,
        }


@dataclass(frozen=True, slots=True)
class SplitAuditReport:
    """Structured split leakage findings; same-split duplicates are warnings."""

    audit_policy_version: str
    source_identity_version: str
    near_duplicate_threshold: float
    near_duplicate_threshold_status: str
    cross_split_duplicate_groups: tuple[SplitAuditFinding, ...]
    same_split_duplicate_groups: tuple[SplitAuditFinding, ...]
    unique_cross_split_pairs: tuple[tuple[str, str], ...]
    unique_same_split_pairs: tuple[tuple[str, str], ...]
    connected_components: tuple[SplitAuditComponent, ...]
    invalid_source_urls: tuple[InvalidSourceURL, ...]
    overall_outcome: str

    @property
    def counts(self) -> dict[str, object]:
        def by_type(findings: tuple[SplitAuditFinding, ...]) -> dict[str, int]:
            totals: dict[str, int] = defaultdict(int)
            for finding in findings:
                totals[finding.duplicate_type] += 1
            return dict(sorted(totals.items()))

        return {
            "cross_split_finding_group_count": len(self.cross_split_duplicate_groups),
            "same_split_finding_group_count": len(self.same_split_duplicate_groups),
            "unique_cross_split_record_pair_count": len(self.unique_cross_split_pairs),
            "unique_same_split_record_pair_count": len(self.unique_same_split_pairs),
            "unique_cross_split_affected_record_count": len(
                {item for pair in self.unique_cross_split_pairs for item in pair}
            ),
            "unique_same_split_affected_record_count": len(
                {item for pair in self.unique_same_split_pairs for item in pair}
            ),
            "reason_specific_cross_split_pair_count": sum(
                finding.pair_count for finding in self.cross_split_duplicate_groups
            ),
            "reason_specific_same_split_pair_count": sum(
                finding.pair_count for finding in self.same_split_duplicate_groups
            ),
            "invalid_source_url_count": len(self.invalid_source_urls),
            "blocking_finding_count": (
                len(self.cross_split_duplicate_groups) + len(self.invalid_source_urls)
            ),
            "warning_finding_count": len(self.same_split_duplicate_groups),
            "cross_split_by_type": by_type(self.cross_split_duplicate_groups),
            "same_split_by_type": by_type(self.same_split_duplicate_groups),
        }

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready report with stable ordering and key insertion order."""
        return {
            "audit_policy_version": self.audit_policy_version,
            "source_identity_version": self.source_identity_version,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "near_duplicate_threshold_status": self.near_duplicate_threshold_status,
            "cross_split_duplicate_groups": [
                finding.to_dict() for finding in self.cross_split_duplicate_groups
            ],
            "same_split_duplicate_groups": [
                finding.to_dict() for finding in self.same_split_duplicate_groups
            ],
            "unique_cross_split_pairs": [list(pair) for pair in self.unique_cross_split_pairs],
            "unique_same_split_pairs": [list(pair) for pair in self.unique_same_split_pairs],
            "connected_components": [item.to_dict() for item in self.connected_components],
            "invalid_source_urls": [item.to_dict() for item in self.invalid_source_urls],
            "counts": self.counts,
            "overall_outcome": self.overall_outcome,
        }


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


def _non_url_group_keys(example: EvaluationExample) -> set[tuple[str, str]]:
    keys = {("claim", normalize_claim(example.claim))}
    for source in example.sources:
        keys.add(("source", source.source_id.casefold().strip()))
        if source.document_id and source.document_id.strip():
            keys.add(("document", source.document_id.casefold().strip()))
    for evidence in example.evidence:
        keys.add(("evidence_id", evidence.evidence_id.casefold().strip()))
        keys.add(("evidence_text", normalize_claim(evidence.text)))
    return keys


def _group_keys(
    example: EvaluationExample, *, skip_invalid_source_urls: bool = False
) -> set[tuple[str, str]]:
    """Return exact identity keys, including versioned canonical source URLs."""
    keys = _non_url_group_keys(example)
    for source in example.sources:
        try:
            keys.add(("source_url", canonical_source_url(source.url)))
        except SourceIdentityError as exc:
            if skip_invalid_source_urls:
                continue
            raise SplitValidationError(
                f"Invalid source URL for example {example.example_id!r}, "
                f"source {source.source_id!r}: {exc}"
            ) from exc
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


def _match_digest(duplicate_type: str, identity: str) -> str:
    return sha256(f"{duplicate_type}\0{identity}".encode("utf-8")).hexdigest()


def _validate_similarity_threshold(similarity_threshold: float) -> float:
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not isfinite(similarity_threshold)
        or not 0 < similarity_threshold <= 1
    ):
        raise SplitValidationError("similarity_threshold must be a finite number in (0, 1].")
    return float(similarity_threshold)


def _finding_sort_key(finding: SplitAuditFinding) -> tuple[object, ...]:
    return (
        finding.duplicate_type,
        finding.matching_basis,
        finding.match_key,
        finding.splits,
        finding.example_ids,
        finding.similarity if finding.similarity is not None else -1.0,
    )


def audit_split_leakage(
    examples: Iterable[EvaluationExample],
    *,
    similarity_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> SplitAuditReport:
    """Return deterministic exact, near-duplicate, and URL leakage findings.

    Cross-split matches block evaluation. Same-split duplicates are reported as
    warnings. The 0.97 near-duplicate threshold is provisional and unvalidated.
    Invalid source URLs block the audit because their source identity cannot be
    checked safely.
    """
    threshold = _validate_similarity_threshold(similarity_threshold)
    values = _validate_examples(examples)
    locations: dict[
        tuple[str, str], dict[EvaluationSplit, set[str]]
    ] = defaultdict(lambda: defaultdict(set))
    invalid_urls: set[tuple[str, str, str]] = set()

    for example in values:
        for kind, identity in _non_url_group_keys(example):
            locations[(kind, identity)][example.split].add(example.example_id)
        for source in example.sources:
            try:
                identity = canonical_source_url(source.url)
            except SourceIdentityError as exc:
                invalid_urls.add((example.example_id, source.source_id, str(exc)))
            else:
                locations[("source_url", identity)][example.split].add(example.example_id)

    type_config = {
        "claim": ("exact_duplicate_claim", "normalized claim text"),
        "source": ("shared_source_id", "casefolded source_id"),
        "document": ("shared_document_id", "casefolded document_id"),
        "evidence_id": ("shared_evidence_id", "casefolded evidence_id"),
        "evidence_text": (
            "shared_normalized_evidence_text",
            "NFKC, casefold, and whitespace-normalized evidence text",
        ),
        "source_url": (
            "shared_canonical_source_url",
            f"canonical_source_url ({SOURCE_IDENTITY_POLICY_VERSION})",
        ),
    }
    cross_findings: list[SplitAuditFinding] = []
    same_findings: list[SplitAuditFinding] = []
    cross_pairs: set[tuple[str, str]] = set()
    same_pairs: set[tuple[str, str]] = set()

    def ordered_pair(left: str, right: str) -> tuple[str, str]:
        return tuple(sorted((left, right)))

    for (kind, identity), by_split in locations.items():
        all_ids = tuple(sorted({item for ids in by_split.values() for item in ids}))
        if len(all_ids) < 2:
            continue
        duplicate_type, basis = type_config[kind]
        splits = tuple(sorted(split.value for split in by_split))
        # Count cross-split record pairs without depending on mapping insertion order.
        split_ids = [by_split[split] for split in sorted(by_split, key=lambda item: item.value)]
        ordered_splits = sorted(by_split, key=lambda item: item.value)
        for split in ordered_splits:
            ids = sorted(by_split[split])
            for left_index, left_id in enumerate(ids):
                for right_id in ids[left_index + 1 :]:
                    same_pairs.add(ordered_pair(left_id, right_id))
        for left_index, left_split in enumerate(ordered_splits):
            for right_split in ordered_splits[left_index + 1 :]:
                for left_id in by_split[left_split]:
                    for right_id in by_split[right_split]:
                        cross_pairs.add(ordered_pair(left_id, right_id))
        cross_pair_count = sum(
            len(split_ids[left]) * len(split_ids[right])
            for left in range(len(split_ids))
            for right in range(left + 1, len(split_ids))
        )
        match_key = _match_digest(duplicate_type, identity)
        if cross_pair_count:
            cross_findings.append(
                SplitAuditFinding(
                    duplicate_type,
                    basis,
                    match_key,
                    all_ids,
                    splits,
                    cross_pair_count,
                    "blocking",
                )
            )
        for split, ids in by_split.items():
            ordered_ids = tuple(sorted(ids))
            if len(ordered_ids) > 1:
                same_findings.append(
                    SplitAuditFinding(
                        duplicate_type,
                        basis,
                        match_key,
                        ordered_ids,
                        (split.value,),
                        len(ordered_ids) * (len(ordered_ids) - 1) // 2,
                        "warning",
                    )
                )

    text_records = _text_records(values)
    seen_near_findings: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    for kind, records in text_records.items():
        duplicate_type = "near_duplicate_claim" if kind == "claim" else "near_duplicate_evidence_text"
        basis = (
            "SequenceMatcher.ratio over NFKC, casefold, and whitespace-normalized text"
        )
        for left, right in _near_duplicate_pairs(
            records, threshold, cross_splits_only=False
        ):
            if left[2] == right[2]:
                continue
            pair_text = "\0".join(sorted((left[0], right[0])))
            split_names = tuple(sorted((left[1].value, right[1].value)))
            example_ids = tuple(sorted((left[2], right[2])))
            match_key = _match_digest(duplicate_type, pair_text)
            finding_identity = (duplicate_type, match_key, example_ids, split_names)
            if finding_identity in seen_near_findings:
                continue
            seen_near_findings.add(finding_identity)
            finding = SplitAuditFinding(
                duplicate_type=duplicate_type,
                matching_basis=basis,
                match_key=match_key,
                example_ids=example_ids,
                splits=split_names,
                pair_count=1,
                severity="blocking" if left[1] != right[1] else "warning",
                similarity=SequenceMatcher(None, left[0], right[0], autojunk=False).ratio(),
            )
            pair = ordered_pair(left[2], right[2])
            if left[1] != right[1]:
                cross_pairs.add(pair)
            else:
                same_pairs.add(pair)
            (cross_findings if left[1] != right[1] else same_findings).append(finding)

    cross = tuple(sorted(cross_findings, key=_finding_sort_key))
    same = tuple(sorted(same_findings, key=_finding_sort_key))
    invalid = tuple(
        InvalidSourceURL(*item)
        for item in sorted(invalid_urls, key=lambda value: (value[0], value[1], value[2]))
    )
    components = tuple(
        SplitAuditComponent(
            component_key=_match_digest("connected_component", "\0".join(stable_ids)),
            example_ids=stable_ids,
            splits=tuple(sorted({values[index].split.value for index in members})),
        )
        for stable_ids, members in _components(
            values, threshold, skip_invalid_source_urls=True
        )
        if len(stable_ids) > 1
    )
    outcome = "blocked" if cross or invalid else "warning" if same else "clear"
    return SplitAuditReport(
        audit_policy_version=SPLIT_AUDIT_POLICY_VERSION,
        source_identity_version=SOURCE_IDENTITY_POLICY_VERSION,
        near_duplicate_threshold=threshold,
        near_duplicate_threshold_status="provisional_unvalidated",
        cross_split_duplicate_groups=cross,
        same_split_duplicate_groups=same,
        unique_cross_split_pairs=tuple(sorted(cross_pairs)),
        unique_same_split_pairs=tuple(sorted(same_pairs)),
        connected_components=components,
        invalid_source_urls=invalid,
        overall_outcome=outcome,
    )


def validate_split_leakage(
    examples: Iterable[EvaluationExample], *, similarity_threshold: float = 0.97
) -> None:
    """Reject cross-split identifier, normalized text, URL, and near-duplicate overlap.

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
    examples: tuple[EvaluationExample, ...],
    similarity_threshold: float,
    *,
    skip_invalid_source_urls: bool = False,
) -> list[tuple[tuple[str, ...], list[int]]]:
    """Group records linked by IDs, canonical URLs, text, and near duplicates."""
    sets = _DisjointSet(len(examples))
    first_seen: dict[tuple[str, str], int] = {}
    for index, example in enumerate(examples):
        for key in sorted(
            _group_keys(example, skip_invalid_source_urls=skip_invalid_source_urls)
        ):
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
    similarity_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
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


def verify_split_assignment(
    examples: Iterable[EvaluationExample],
    configuration: SplitConfiguration,
) -> SplitAssignmentVerification:
    """Independently recompute and compare the declared AI-specific assignments.

    Caller-provided split metadata is treated only as the value being checked.
    Expected values always come from the supported algorithm and typed
    configuration. Empty and undersized inputs fail under the assignment
    algorithm's existing minimum-three-independent-groups requirement.
    """
    if not isinstance(configuration, SplitConfiguration):
        raise SplitValidationError("configuration must be a validated SplitConfiguration.")
    values = _validate_examples(examples)
    if any(item.family != DatasetFamily.AI_SPECIFIC for item in values):
        raise SplitValidationError("Verified automatic assignment supports AI-specific records only.")

    def recompute(records: tuple[EvaluationExample, ...]) -> dict[str, str]:
        assigned = assign_reproducible_splits(
            records,
            seed=configuration.seed,
            train_fraction=configuration.train_fraction,
            validation_fraction=configuration.validation_fraction,
            test_fraction=configuration.test_fraction,
            similarity_threshold=configuration.near_duplicate_threshold,
        )
        return {item.example_id: item.split.value for item in assigned}

    expected_map = recompute(values)
    reversed_map = recompute(tuple(reversed(values)))
    actual_map = {item.example_id: item.split.value for item in values}
    mismatches = tuple(
        {
            "example_id": example_id,
            "expected_split": expected_map[example_id],
            "actual_split": actual_map[example_id],
        }
        for example_id in sorted(expected_map)
        if expected_map[example_id] != actual_map[example_id]
    )
    counts = {split.value: sum(item.split.value == split.value for item in values) for split in EvaluationSplit}
    total = len(values)
    fractions = {name: count / total for name, count in counts.items()}
    components = _components(values, configuration.near_duplicate_threshold)
    violations = tuple(
        sorted(
            stable_ids
            for stable_ids, members in components
            if len({values[index].split for index in members}) > 1
        )
    )
    order_independent = expected_map == reversed_map
    return SplitAssignmentVerification(
        configuration=configuration.to_dict(),
        verified=not mismatches and not violations and order_independent,
        expected_assignments=tuple(sorted(expected_map.items())),
        actual_assignments=tuple(sorted(actual_map.items())),
        mismatches=mismatches,
        actual_counts=counts,
        actual_fractions=fractions,
        connected_group_integrity=not violations,
        connected_group_violations=violations,
        input_order_independent=order_independent,
    )
