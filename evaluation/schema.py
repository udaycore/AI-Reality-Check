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


class EligibilityStatus(StrEnum):
    """User-reviewed eligibility state for AI-specific datasets and sources."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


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
    eligibility_status: EligibilityStatus | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", _coerce_enum(self.family, DatasetFamily, "family"))
        if self.family == DatasetFamily.AI_SPECIFIC:
            status = self.eligibility_status
            if status is None:
                status = EligibilityStatus.PENDING
            object.__setattr__(
                self,
                "eligibility_status",
                _coerce_enum(status, EligibilityStatus, "eligibility_status"),
            )
        elif self.eligibility_status is not None:
            raise EvaluationSchemaError(
                "AVeriTeC manifests do not use AI-specific eligibility approvals."
            )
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
    eligibility_status: EligibilityStatus = EligibilityStatus.PENDING

    def __post_init__(self) -> None:
        for name in ("source_id", "source_name", "license"):
            _require_text(getattr(self, name), name)
        _require_http_url(self.url, "source url")
        _validate_date(self.publication_date, "publication_date")
        object.__setattr__(
            self,
            "eligibility_status",
            _coerce_enum(self.eligibility_status, EligibilityStatus, "source eligibility_status"),
        )


@dataclass(frozen=True, slots=True)
class GoldEvidence:
    """Human-labeled evidence passage; relevance and NLI relation are separate."""

    evidence_id: str
    text: str
    source_id: str
    relevant_to_claim: bool | None = None
    nli_label: NliLabel | None = None

    def __post_init__(self) -> None:
        for name in ("evidence_id", "text", "source_id"):
            _require_text(getattr(self, name), name)
        if self.relevant_to_claim is not None and type(self.relevant_to_claim) is not bool:
            raise EvaluationSchemaError("relevant_to_claim must be a Python bool value or null.")
        if self.nli_label is not None:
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
class EvidenceJudgment:
    """One annotator's relevance and NLI judgments for evidence and a claim/subclaim."""

    evidence_id: str
    subclaim_id: str | None = None
    relevant_to_claim: bool | None = None
    nli_label: NliLabel | None = None

    def __post_init__(self) -> None:
        _require_text(self.evidence_id, "judged evidence_id")
        if self.subclaim_id is not None:
            _require_text(self.subclaim_id, "judged subclaim_id")
        if self.relevant_to_claim is not None and type(self.relevant_to_claim) is not bool:
            raise EvaluationSchemaError("judged relevant_to_claim must be a Python bool or null.")
        if self.nli_label is not None:
            object.__setattr__(self, "nli_label", _coerce_enum(self.nli_label, NliLabel, "judged nli_label"))


@dataclass(frozen=True, slots=True)
class AnnotationJudgment:
    """One independent human annotation or the documented adjudication."""

    annotator_id: str
    verdict: FinalVerdict | None
    justification: str
    evidence_ids: tuple[str, ...] | None = None
    subclaim_evidence: tuple[tuple[str, str], ...] | None = None
    evidence_judgments: tuple[EvidenceJudgment, ...] | None = None

    def __post_init__(self) -> None:
        if self.verdict is not None:
            object.__setattr__(self, "verdict", _coerce_enum(self.verdict, FinalVerdict, "annotation verdict"))
        _require_text(self.annotator_id, "annotator_id")
        _require_text(self.justification, "annotation justification")
        if self.evidence_ids is not None:
            _unique(self.evidence_ids, "annotation evidence_ids")
        if self.verdict is not None and self.evidence_ids is not None:
            _require_directional_evidence(self.verdict, self.evidence_ids, "annotation")
        if self.subclaim_evidence is not None and len(self.subclaim_evidence) != len(set(self.subclaim_evidence)):
            raise EvaluationSchemaError("subclaim_evidence pairs must be unique.")
        if self.evidence_judgments is not None:
            if any(not isinstance(item, EvidenceJudgment) for item in self.evidence_judgments):
                raise EvaluationSchemaError("evidence_judgments must contain EvidenceJudgment records.")
            keys = tuple((item.evidence_id, item.subclaim_id) for item in self.evidence_judgments)
            _unique(keys, "annotation evidence judgment keys")


@dataclass(frozen=True, slots=True)
class AnnotationAdjudication:
    """A third person's decisions, stored separately from independent judgments."""

    adjudicator_id: str
    justification: str
    verdict: FinalVerdict | None = None
    evidence_ids: tuple[str, ...] | None = None
    subclaim_evidence: tuple[tuple[str, str], ...] | None = None
    evidence_judgments: tuple[EvidenceJudgment, ...] | None = None

    def __post_init__(self) -> None:
        _require_text(self.adjudicator_id, "adjudicator_id")
        _require_text(self.justification, "adjudication justification")
        if self.verdict is not None:
            object.__setattr__(self, "verdict", _coerce_enum(self.verdict, FinalVerdict, "adjudicated verdict"))
        if self.evidence_ids is not None:
            _unique(self.evidence_ids, "adjudicated evidence_ids")
        if self.subclaim_evidence is not None and len(self.subclaim_evidence) != len(set(self.subclaim_evidence)):
            raise EvaluationSchemaError("adjudicated subclaim_evidence pairs must be unique.")
        if self.evidence_judgments is not None:
            if any(not isinstance(item, EvidenceJudgment) for item in self.evidence_judgments):
                raise EvaluationSchemaError("adjudication evidence_judgments must contain valid records.")
            keys = tuple((item.evidence_id, item.subclaim_id) for item in self.evidence_judgments)
            _unique(keys, "adjudicated evidence judgment keys")


@dataclass(frozen=True, slots=True)
class EvaluationExample:
    """One evaluation record, including independent and separate adjudicated labels."""

    example_id: str
    family: DatasetFamily
    split: EvaluationSplit
    claim: str
    domain: AIDomain | None
    verdict: FinalVerdict | None
    sources: tuple[EvidenceSource, ...]
    evidence: tuple[GoldEvidence, ...]
    subclaims: tuple[SubclaimAnnotation, ...] = ()
    annotations: tuple[AnnotationJudgment, ...] = ()
    original_label: str | None = None
    adjudicator_id: str | None = None
    adjudication_justification: str | None = None
    adjudication: AnnotationAdjudication | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", _coerce_enum(self.family, DatasetFamily, "family"))
        object.__setattr__(self, "split", _coerce_enum(self.split, EvaluationSplit, "split"))
        if self.verdict is not None:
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
        if self.adjudication is not None and not isinstance(self.adjudication, AnnotationAdjudication):
            raise EvaluationSchemaError("adjudication must be an AnnotationAdjudication record.")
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
        relevant_ids = {item.evidence_id for item in self.evidence if item.relevant_to_claim is True}
        for subclaim in self.subclaims:
            missing = set(subclaim.evidence_ids) - evidence_id_set
            if missing:
                raise EvaluationSchemaError(
                    f"Subclaim {subclaim.subclaim_id!r} references unknown evidence: {sorted(missing)}."
                )
            if (
                subclaim.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE
                and all(item.relevant_to_claim is not None for item in self.evidence)
                and not (
                set(subclaim.evidence_ids) & relevant_ids
                )
            ):
                raise EvaluationSchemaError(
                    f"Directional sub-claim {subclaim.subclaim_id!r} must cite relevant evidence."
                )
        for annotation in self.annotations:
            missing_evidence = set(annotation.evidence_ids or ()) - evidence_id_set
            pairs = annotation.subclaim_evidence or ()
            missing_subclaims = {sid for sid, _ in pairs} - subclaim_id_set
            missing_pairs = {eid for _, eid in pairs} - evidence_id_set
            judgment_refs = annotation.evidence_judgments or ()
            missing_judgment_evidence = {item.evidence_id for item in judgment_refs} - evidence_id_set
            missing_judgment_subclaims = {
                item.subclaim_id for item in judgment_refs if item.subclaim_id is not None
            } - subclaim_id_set
            if missing_evidence or missing_subclaims or missing_pairs:
                raise EvaluationSchemaError(
                    "Annotation references unknown evidence or sub-claims."
                )
            if missing_judgment_evidence or missing_judgment_subclaims:
                raise EvaluationSchemaError(
                    "Evidence judgments reference unknown evidence or sub-claims."
                )
            mapped_evidence_ids = {evidence_id for _, evidence_id in pairs}
            if annotation.evidence_ids is not None and not mapped_evidence_ids.issubset(set(annotation.evidence_ids)):
                raise EvaluationSchemaError(
                    "Sub-claim attribution evidence must also appear in annotation evidence_ids."
                )
            if (
                annotation.verdict is not None
                and annotation.evidence_ids is not None
                and annotation.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE
                and all(item.relevant_to_claim is not None for item in self.evidence)
            ):
                if not (set(annotation.evidence_ids) & relevant_ids):
                    raise EvaluationSchemaError(
                        "Directional annotations must cite relevant evidence."
                    )

        if (
            self.verdict is not None
            and self.verdict != FinalVerdict.NOT_ENOUGH_EVIDENCE
            and all(item.relevant_to_claim is not None for item in self.evidence)
        ):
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
            if self.verdict is None or AVERI_TEC_LABEL_MAP[self.original_label] != self.verdict:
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
            if len(self.annotations) > 2:
                raise EvaluationSchemaError(
                    "AI-specific records may contain at most two independent annotations."
                )
            annotator_ids = tuple(item.annotator_id for item in self.annotations)
            _unique(annotator_ids, "independent annotator_ids")
            if self.adjudication is not None:
                if self.adjudication.adjudicator_id in annotator_ids:
                    raise EvaluationSchemaError("The adjudicator must be independent of both annotators.")
                if self.adjudicator_id not in (None, self.adjudication.adjudicator_id):
                    raise EvaluationSchemaError("Legacy and structured adjudicator IDs must agree.")
                if self.adjudication_justification not in (None, self.adjudication.justification):
                    raise EvaluationSchemaError("Legacy and structured adjudication rationales must agree.")
                adjudication_evidence = set(self.adjudication.evidence_ids or ())
                adjudication_pairs = self.adjudication.subclaim_evidence or ()
                adjudication_judgments = self.adjudication.evidence_judgments or ()
                if any(not isinstance(item, EvidenceJudgment) for item in adjudication_judgments):
                    raise EvaluationSchemaError("Adjudication evidence judgments must be valid records.")
                if adjudication_evidence - evidence_id_set:
                    raise EvaluationSchemaError("Adjudication references unknown evidence.")
                if (
                    {sid for sid, _ in adjudication_pairs} - subclaim_id_set
                    or {eid for _, eid in adjudication_pairs} - evidence_id_set
                ):
                    raise EvaluationSchemaError("Adjudication references unknown evidence or sub-claims.")
                if any(
                    judgment.evidence_id not in evidence_id_set
                    or (judgment.subclaim_id is not None and judgment.subclaim_id not in subclaim_id_set)
                    for judgment in adjudication_judgments
                ):
                    raise EvaluationSchemaError("Adjudicated evidence judgments reference unknown IDs.")
            disagreements = _defined_annotation_disagreements(self.annotations)
            if disagreements and (self.adjudication is not None or self.adjudicator_id or self.adjudication_justification):
                self._validate_disagreement_adjudication(disagreements, annotator_ids)
            elif not disagreements and (self.adjudication is not None or self.adjudicator_id or self.adjudication_justification):
                raise EvaluationSchemaError("Adjudication is only recorded for a defined disagreement.")
            elif self.verdict is not None and len(self.annotations) == 2:
                verdicts = [item.verdict for item in self.annotations]
                if all(value is not None for value in verdicts) and verdicts[0] == verdicts[1]:
                    if self.verdict != verdicts[0]:
                        raise EvaluationSchemaError("When independent verdicts agree, final verdict must match.")

    def _validate_disagreement_adjudication(
        self, disagreements: set[str], annotator_ids: tuple[str, ...]
    ) -> None:
        structured = self.adjudication
        if structured is None:
            # Preserve the previously supported verdict-only representation.
            if disagreements != {"verdict"}:
                raise EvaluationSchemaError(
                    "Evidence-level disagreements require a separate adjudication object."
                )
            _require_text(self.adjudicator_id, "adjudicator_id")
            _require_text(self.adjudication_justification, "adjudication_justification")
            if self.adjudicator_id in annotator_ids:
                raise EvaluationSchemaError("The adjudicator must be independent of both annotators.")
            if self.verdict is None:
                raise EvaluationSchemaError("A verdict disagreement requires an adjudicated final verdict.")
            return

        required = {
            "verdict": structured.verdict is not None,
            "evidence_selection": structured.evidence_ids is not None,
            "relevance": structured.evidence_judgments is not None,
            "nli": structured.evidence_judgments is not None,
            "subclaim_assignment": structured.subclaim_evidence is not None,
        }
        absent = sorted(category for category in disagreements if not required[category])
        if absent:
            raise EvaluationSchemaError(
                "Adjudication is missing decisions for disagreements: " + ", ".join(absent) + "."
            )
        if "verdict" in disagreements and self.verdict != structured.verdict:
            raise EvaluationSchemaError("Final verdict must match the stored verdict adjudication.")
        if structured.verdict is not None and self.verdict != structured.verdict:
            raise EvaluationSchemaError("Top-level final verdict must match its adjudication record.")
        if "subclaim_assignment" in disagreements:
            derived_assignments = {
                (subclaim.subclaim_id, evidence_id)
                for subclaim in self.subclaims
                for evidence_id in subclaim.evidence_ids
            }
            if set(structured.subclaim_evidence or ()) != derived_assignments:
                raise EvaluationSchemaError(
                    "Adjudicated subclaim assignments must match the stored subclaim records."
                )
        if "relevance" in disagreements or "nli" in disagreements:
            left, right = self.annotations
            left_map = {
                (item.evidence_id, item.subclaim_id): item for item in left.evidence_judgments or ()
            }
            right_map = {
                (item.evidence_id, item.subclaim_id): item for item in right.evidence_judgments or ()
            }
            adjudicated_map = {
                (item.evidence_id, item.subclaim_id): item
                for item in structured.evidence_judgments or ()
            }
            gold_by_id = {item.evidence_id: item for item in self.evidence}
            for key in left_map.keys() & right_map.keys():
                first, second = left_map[key], right_map[key]
                if (
                    "relevance" in disagreements
                    and first.relevant_to_claim is not None
                    and second.relevant_to_claim is not None
                    and first.relevant_to_claim != second.relevant_to_claim
                ):
                    decision = adjudicated_map.get(key)
                    if decision is None or decision.relevant_to_claim is None:
                        raise EvaluationSchemaError(
                            f"Adjudication is missing a relevance decision for {key}."
                        )
                if (
                    "nli" in disagreements
                    and first.nli_label is not None
                    and second.nli_label is not None
                    and first.nli_label != second.nli_label
                ):
                    decision = adjudicated_map.get(key)
                    if decision is None or decision.nli_label is None:
                        raise EvaluationSchemaError(f"Adjudication is missing an NLI decision for {key}.")
            for (evidence_id, subclaim_id), decision in adjudicated_map.items():
                if subclaim_id is not None:
                    continue
                gold = gold_by_id[evidence_id]
                if (
                    decision.relevant_to_claim is not None
                    and gold.relevant_to_claim is not None
                    and decision.relevant_to_claim != gold.relevant_to_claim
                ):
                    raise EvaluationSchemaError(
                        f"Adjudicated relevance for {evidence_id!r} conflicts with gold evidence."
                    )
                if (
                    decision.nli_label is not None
                    and gold.nli_label is not None
                    and decision.nli_label != gold.nli_label
                ):
                    raise EvaluationSchemaError(
                        f"Adjudicated NLI label for {evidence_id!r} conflicts with gold evidence."
                    )


def _defined_annotation_disagreements(
    annotations: tuple[AnnotationJudgment, ...],
) -> set[str]:
    """Return only disagreements where both annotators supplied comparable values."""
    if len(annotations) != 2:
        return set()
    left, right = annotations
    disagreements: set[str] = set()
    if left.verdict is not None and right.verdict is not None and left.verdict != right.verdict:
        disagreements.add("verdict")
    if (
        left.evidence_ids is not None
        and right.evidence_ids is not None
        and set(left.evidence_ids) != set(right.evidence_ids)
    ):
        disagreements.add("evidence_selection")
    left_judgments = {
        (item.evidence_id, item.subclaim_id): item for item in left.evidence_judgments or ()
    }
    right_judgments = {
        (item.evidence_id, item.subclaim_id): item for item in right.evidence_judgments or ()
    }
    for key in left_judgments.keys() & right_judgments.keys():
        first, second = left_judgments[key], right_judgments[key]
        if (
            first.relevant_to_claim is not None
            and second.relevant_to_claim is not None
            and first.relevant_to_claim != second.relevant_to_claim
        ):
            disagreements.add("relevance")
        if first.nli_label is not None and second.nli_label is not None and first.nli_label != second.nli_label:
            disagreements.add("nli")
    if (
        left.subclaim_evidence is not None
        and right.subclaim_evidence is not None
        and set(left.subclaim_evidence) != set(right.subclaim_evidence)
    ):
        disagreements.add("subclaim_assignment")
    return disagreements


def require_disagreement_adjudication(example: EvaluationExample) -> None:
    """Raise when a comparable annotation disagreement lacks a valid third-party decision."""
    disagreements = _defined_annotation_disagreements(example.annotations)
    if not disagreements:
        return
    annotator_ids = tuple(item.annotator_id for item in example.annotations)
    if example.adjudication is None and not (
        disagreements == {"verdict"} and example.adjudicator_id and example.adjudication_justification
    ):
        raise EvaluationSchemaError(
            "Defined disagreement requires third-person adjudication: "
            + ", ".join(sorted(disagreements))
            + "."
        )
    example._validate_disagreement_adjudication(disagreements, annotator_ids)
