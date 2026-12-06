"""Validated evaluation records and labels for AI Reality Check benchmarks.

These schemas describe evaluation data; they do not contain or generate a dataset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import TypeVar
from urllib.parse import urlparse


class EvaluationSchemaError(ValueError):
    """Raised when an evaluation record is incomplete or internally inconsistent."""


class DatasetFamily(StrEnum):
    AVERITEC = "averitec"
    AI_SPECIFIC = "ai_specific"


class EvaluationSplit(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class AIDomain(StrEnum):
    GENERATIVE_AI = "generative_ai"
    LARGE_LANGUAGE_MODELS = "large_language_models"
    AI_CAPABILITIES = "ai_capabilities"
    AI_BENCHMARKS = "ai_benchmarks_and_performance"
    AI_SAFETY = "ai_safety_and_limitations"
    AI_RESEARCH = "ai_research_findings"


class FinalVerdict(StrEnum):
    SUPPORTED = "Supported"
    REFUTED = "Refuted"
    NOT_ENOUGH_EVIDENCE = "Not Enough Evidence"
    CONFLICTING_EVIDENCE = "Conflicting Evidence"


class NliLabel(StrEnum):
    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


# Keep source labels verbatim and map them explicitly; do not overwrite source data.
AVERI_TEC_LABEL_MAP: dict[str, FinalVerdict] = {
    "Supported": FinalVerdict.SUPPORTED,
    "Refuted": FinalVerdict.REFUTED,
    "Not Enough Evidence": FinalVerdict.NOT_ENOUGH_EVIDENCE,
    "Conflicting Evidence/Cherry-picking": FinalVerdict.CONFLICTING_EVIDENCE,
    "Conflicting Evidence/Cherrypicking": FinalVerdict.CONFLICTING_EVIDENCE,
}

_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")
_EnumType = TypeVar("_EnumType", bound=StrEnum)


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationSchemaError(f"{field_name} must be a non-empty string.")


def _coerce_enum(value: object, enum_type: type[_EnumType], field_name: str) -> _EnumType:
    """Accept an enum or its exact declared string value; reject all other values."""
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str) or not value.strip():
        raise EvaluationSchemaError(f"{field_name} must be one of the declared values.")
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise EvaluationSchemaError(f"{field_name} must be one of: {allowed}.") from exc


def _require_directional_evidence(
    verdict: FinalVerdict, evidence_ids: tuple[str, ...], field_name: str
) -> None:
    if verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE and not evidence_ids:
        raise EvaluationSchemaError(
            f"{field_name} with verdict {verdict.value!r} requires cited evidence."
        )


def _require_http_url(value: str, field_name: str) -> None:
    _require_text(value, field_name)
    try:
        parsed = urlparse(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise EvaluationSchemaError(f"{field_name} must be an absolute HTTP or HTTPS URL.")
    except ValueError as exc:
        raise EvaluationSchemaError(f"{field_name} is not a valid HTTP or HTTPS URL.") from exc


def _validate_date(value: str | None, field_name: str) -> None:
    if value is None:
        return
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationSchemaError(f"{field_name} must use ISO format YYYY-MM-DD.") from exc


def _unique(values: tuple[str, ...], field_name: str) -> None:
    if len(values) != len(set(values)):
        raise EvaluationSchemaError(f"{field_name} values must be unique.")


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Dataset-level identity, license and provenance for a reproducible run."""

    dataset_id: str
    family: DatasetFamily
    version: str
    license: str
    citation: str
    source_url: str
    sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", _coerce_enum(self.family, DatasetFamily, "family"))
        for name in ("dataset_id", "version", "license", "citation"):
            _require_text(getattr(self, name), name)
        _require_http_url(self.source_url, "source_url")
        if self.family == DatasetFamily.AVERITEC:
            normalized_license = re.sub(r"[\s-]+", "", self.license).lower()
            if normalized_license != "ccbync4.0":
                raise EvaluationSchemaError(
                    "AVeriTeC manifest license must be recorded as CC BY-NC 4.0."
                )
        if self.sha256 is not None and (
            not isinstance(self.sha256, str) or not _SHA256_PATTERN.fullmatch(self.sha256)
        ):
            raise EvaluationSchemaError("sha256 must contain exactly 64 hexadecimal characters.")


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    """Traceable origin for an evidence passage."""

    source_id: str
    source_name: str
    url: str
    license: str
    document_id: str | None = None
    publication_date: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("source_id", "source_name", "license"):
            _require_text(getattr(self, name), name)
        _require_http_url(self.url, "source url")
        _validate_date(self.publication_date, "publication_date")


@dataclass(frozen=True, slots=True)
class GoldEvidence:
    """Human-labeled evidence passage; relevance and NLI relation are separate."""

    evidence_id: str
    text: str
    source_id: str
    relevant_to_claim: bool
    nli_label: NliLabel

    def __post_init__(self) -> None:
        for name in ("evidence_id", "text", "source_id"):
            _require_text(getattr(self, name), name)
        if type(self.relevant_to_claim) is not bool:
            raise EvaluationSchemaError("relevant_to_claim must be a Python bool value.")
        object.__setattr__(self, "nli_label", _coerce_enum(self.nli_label, NliLabel, "nli_label"))


@dataclass(frozen=True, slots=True)
class SubclaimAnnotation:
    """Gold label and relevant passages for one independently checked sub-claim."""

    subclaim_id: str
    text: str
    verdict: FinalVerdict
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "verdict", _coerce_enum(self.verdict, FinalVerdict, "subclaim verdict"))
        _require_text(self.subclaim_id, "subclaim_id")
        _require_text(self.text, "subclaim text")
        _unique(self.evidence_ids, "subclaim evidence_ids")
        _require_directional_evidence(self.verdict, self.evidence_ids, "sub-claim")


@dataclass(frozen=True, slots=True)
class AnnotationJudgment:
    """One independent human annotation or the documented adjudication."""

    annotator_id: str
    verdict: FinalVerdict
    justification: str
    evidence_ids: tuple[str, ...] = ()
    subclaim_evidence: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "verdict", _coerce_enum(self.verdict, FinalVerdict, "annotation verdict"))
        _require_text(self.annotator_id, "annotator_id")
        _require_text(self.justification, "annotation justification")
        _unique(self.evidence_ids, "annotation evidence_ids")
        _require_directional_evidence(self.verdict, self.evidence_ids, "annotation")
        if len(self.subclaim_evidence) != len(set(self.subclaim_evidence)):
            raise EvaluationSchemaError("subclaim_evidence pairs must be unique.")


@dataclass(frozen=True, slots=True)
class EvaluationExample:
    """One adjudicated claim with source evidence and optional independent labels."""

    example_id: str
    family: DatasetFamily
    split: EvaluationSplit
    claim: str
    domain: AIDomain | None
    verdict: FinalVerdict
    sources: tuple[EvidenceSource, ...]
    evidence: tuple[GoldEvidence, ...]
    subclaims: tuple[SubclaimAnnotation, ...] = ()
    annotations: tuple[AnnotationJudgment, ...] = ()
    original_label: str | None = None
    adjudicator_id: str | None = None
    adjudication_justification: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", _coerce_enum(self.family, DatasetFamily, "family"))
        object.__setattr__(self, "split", _coerce_enum(self.split, EvaluationSplit, "split"))
        object.__setattr__(self, "verdict", _coerce_enum(self.verdict, FinalVerdict, "verdict"))
        if self.domain is not None:
            object.__setattr__(self, "domain", _coerce_enum(self.domain, AIDomain, "domain"))
        _require_text(self.example_id, "example_id")
        _require_text(self.claim, "claim")
        if any(not isinstance(source, EvidenceSource) for source in self.sources):
            raise EvaluationSchemaError("sources must contain EvidenceSource records.")
        if any(not isinstance(item, GoldEvidence) for item in self.evidence):
            raise EvaluationSchemaError("evidence must contain GoldEvidence records.")
        if any(not isinstance(item, SubclaimAnnotation) for item in self.subclaims):
            raise EvaluationSchemaError("subclaims must contain SubclaimAnnotation records.")
        if any(not isinstance(item, AnnotationJudgment) for item in self.annotations):
            raise EvaluationSchemaError("annotations must contain AnnotationJudgment records.")
        source_ids = tuple(source.source_id for source in self.sources)
        evidence_ids = tuple(item.evidence_id for item in self.evidence)
        subclaim_ids = tuple(item.subclaim_id for item in self.subclaims)
        _unique(source_ids, "source_ids")
        _unique(evidence_ids, "evidence_ids")
        _unique(subclaim_ids, "subclaim_ids")
        source_id_set = set(source_ids)
        evidence_id_set = set(evidence_ids)
        subclaim_id_set = set(subclaim_ids)

        for item in self.evidence:
            if item.source_id not in source_id_set:
                raise EvaluationSchemaError(
                    f"Evidence {item.evidence_id!r} references unknown source {item.source_id!r}."
                )
        relevant_ids = {item.evidence_id for item in self.evidence if item.relevant_to_claim}
        for subclaim in self.subclaims:
            missing = set(subclaim.evidence_ids) - evidence_id_set
            if missing:
                raise EvaluationSchemaError(
                    f"Subclaim {subclaim.subclaim_id!r} references unknown evidence: {sorted(missing)}."
                )
            if subclaim.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE and not (
                set(subclaim.evidence_ids) & relevant_ids
            ):
                raise EvaluationSchemaError(
                    f"Directional sub-claim {subclaim.subclaim_id!r} must cite relevant evidence."
                )
        for annotation in self.annotations:
            missing_evidence = set(annotation.evidence_ids) - evidence_id_set
            missing_subclaims = {sid for sid, _ in annotation.subclaim_evidence} - subclaim_id_set
            missing_pairs = {eid for _, eid in annotation.subclaim_evidence} - evidence_id_set
            if missing_evidence or missing_subclaims or missing_pairs:
                raise EvaluationSchemaError(
                    "Annotation references unknown evidence or sub-claims."
                )
            mapped_evidence_ids = {evidence_id for _, evidence_id in annotation.subclaim_evidence}
            if not mapped_evidence_ids.issubset(set(annotation.evidence_ids)):
                raise EvaluationSchemaError(
                    "Sub-claim attribution evidence must also appear in annotation evidence_ids."
                )
            if annotation.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE:
                if not (set(annotation.evidence_ids) & relevant_ids):
                    raise EvaluationSchemaError(
                        "Directional annotations must cite relevant evidence."
                    )

        if self.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE:
            relevant_ids = {item.evidence_id for item in self.evidence if item.relevant_to_claim}
            if not self.sources or not self.evidence or not relevant_ids:
                raise EvaluationSchemaError(
                    "Directional verdicts require source records and relevant evidence."
                )

        if self.family == DatasetFamily.AVERITEC:
            if (
                not isinstance(self.original_label, str)
                or not self.original_label.strip()
                or self.original_label not in AVERI_TEC_LABEL_MAP
            ):
                raise EvaluationSchemaError(
                    "AVeriTeC examples must preserve one of the original dataset labels."
                )
            if AVERI_TEC_LABEL_MAP[self.original_label] != self.verdict:
                raise EvaluationSchemaError(
                    "The project verdict must match the explicit AVeriTeC label mapping."
                )
        else:
            if self.original_label is not None:
                raise EvaluationSchemaError(
                    "AI-specific examples must use project labels, not an AVeriTeC original_label."
                )
            if self.domain is None:
                raise EvaluationSchemaError("AI-specific examples must declare an AI domain.")
            if len(self.annotations) != 2:
                raise EvaluationSchemaError(
                    "AI-specific pilot examples require exactly two independent annotations."
                )
            annotator_ids = tuple(item.annotator_id for item in self.annotations)
            _unique(annotator_ids, "independent annotator_ids")
            annotation_verdicts = {item.verdict for item in self.annotations}
            if len(annotation_verdicts) == 1:
                if self.verdict not in annotation_verdicts:
                    raise EvaluationSchemaError(
                        "When independent annotations agree, the adjudicated verdict must match."
                    )
                if self.adjudicator_id or self.adjudication_justification:
                    raise EvaluationSchemaError(
                        "Adjudication details are only recorded when annotators disagree."
                    )
            else:
                _require_text(self.adjudicator_id, "adjudicator_id")
                _require_text(self.adjudication_justification, "adjudication_justification")
                if self.adjudicator_id in annotator_ids:
                    raise EvaluationSchemaError(
                        "The adjudicator must be independent of the two annotators."
                    )
