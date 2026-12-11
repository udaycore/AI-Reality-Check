"""Load local evaluation records and validate them against Phase 1 schemas."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from evaluation.schema import (
    AnnotationAdjudication,
    AnnotationJudgment,
    DatasetManifest,
    EvaluationExample,
    EvaluationSchemaError,
    EvidenceJudgment,
    EvidenceSource,
    GoldEvidence,
    SubclaimAnnotation,
)


class EvaluationDataError(ValueError):
    """Raised when a dataset file cannot be parsed or validated."""


_REQUIRED_FIELDS = {
    "example_id",
    "family",
    "split",
    "claim",
    "domain",
    "verdict",
    "sources",
    "evidence",
}
_OPTIONAL_FIELDS = {
    "subclaims",
    "annotations",
    "original_label",
    "adjudicator_id",
    "adjudication_justification",
    "adjudication",
}
_SCHEMA_FIELDS = _REQUIRED_FIELDS | _OPTIONAL_FIELDS
_NESTED_FIELDS = {"sources", "evidence", "subclaims", "annotations", "adjudication"}


@dataclass(frozen=True, slots=True)
class LoadedEvaluationDataset:
    """Validated records plus metadata that is not represented by the schema."""

    manifest: DatasetManifest
    examples: tuple[EvaluationExample, ...]
    extra_metadata: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()

    def metadata_for(self, example_id: str) -> dict[str, Any]:
        """Return preserved input fields not defined by ``EvaluationExample``."""
        for stored_id, fields in self.extra_metadata:
            if stored_id == example_id:
                return dict(fields)
        return {}


def _parse_csv_nested_fields(row: dict[str, Any], context: str) -> dict[str, Any]:
    parsed = dict(row)
    for field_name in _NESTED_FIELDS:
        raw_value = parsed.get(field_name)
        if raw_value is None or raw_value == "":
            if field_name in {"sources", "evidence"}:
                raise EvaluationDataError(f"{context}: required field {field_name!r} is empty.")
            if field_name == "adjudication":
                parsed[field_name] = None
            else:
                parsed[field_name] = []
            continue
        if not isinstance(raw_value, str):
            continue
        try:
            parsed[field_name] = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            raise EvaluationDataError(
                f"{context}: field {field_name!r} must contain valid JSON: {exc.msg}."
            ) from exc
    if parsed.get("domain") == "":
        parsed["domain"] = None
    for field_name in ("original_label", "adjudicator_id", "adjudication_justification"):
        if parsed.get(field_name) == "":
            parsed[field_name] = None
    return parsed


def _require_list(value: Any, field_name: str, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise EvaluationDataError(f"{context}: field {field_name!r} must be a JSON array.")
    if any(not isinstance(item, dict) for item in value):
        raise EvaluationDataError(
            f"{context}: each item in {field_name!r} must be a JSON object."
        )
    return value


def _to_example(record: dict[str, Any], context: str) -> tuple[EvaluationExample, dict[str, Any]]:
    missing = _REQUIRED_FIELDS - record.keys()
    if missing:
        raise EvaluationDataError(f"{context}: missing required fields: {', '.join(sorted(missing))}.")
    if None in record:
        raise EvaluationDataError(f"{context}: row contains values without a CSV column name.")

    try:
        sources = []
        for index, item in enumerate(_require_list(record["sources"], "sources", context), start=1):
            source_values = dict(item)
            metadata = source_values.get("metadata", ())
            if metadata is None:
                source_values["metadata"] = ()
            elif isinstance(metadata, Mapping):
                source_values["metadata"] = tuple(
                    (str(key), str(value)) for key, value in sorted(metadata.items())
                )
            elif isinstance(metadata, list):
                source_values["metadata"] = tuple(tuple(pair) for pair in metadata)
            elif isinstance(metadata, tuple):
                source_values["metadata"] = metadata
            else:
                raise EvaluationDataError(
                    f"{context}: sources[{index - 1}].metadata must be an object or pair array."
                )
            sources.append(EvidenceSource(**source_values))

        evidence = [
            GoldEvidence(**item)
            for item in _require_list(record["evidence"], "evidence", context)
        ]
        subclaims = []
        for item in _require_list(record.get("subclaims", []), "subclaims", context):
            values = dict(item)
            values["evidence_ids"] = tuple(values.get("evidence_ids", ()))
            subclaims.append(SubclaimAnnotation(**values))
        annotations = []
        for item in _require_list(record.get("annotations", []), "annotations", context):
            values = dict(item)
            for field_name in ("evidence_ids", "subclaim_evidence"):
                if values.get(field_name) is not None:
                    values[field_name] = tuple(
                        tuple(value) if isinstance(value, list) else value
                        for value in values[field_name]
                    )
            if values.get("evidence_judgments") is not None:
                values["evidence_judgments"] = tuple(
                    EvidenceJudgment(**judgment)
                    for judgment in _require_list(
                        values["evidence_judgments"],
                        "annotations.evidence_judgments",
                        context,
                    )
                )
            annotations.append(AnnotationJudgment(**values))

        raw_adjudication = record.get("adjudication")
        adjudication = None
        if raw_adjudication is not None:
            if not isinstance(raw_adjudication, dict):
                raise EvaluationDataError(f"{context}: field 'adjudication' must be a JSON object or null.")
            values = dict(raw_adjudication)
            for field_name in ("evidence_ids", "subclaim_evidence"):
                if values.get(field_name) is not None:
                    values[field_name] = tuple(
                        tuple(value) if isinstance(value, list) else value
                        for value in values[field_name]
                    )
            if values.get("evidence_judgments") is not None:
                values["evidence_judgments"] = tuple(
                    EvidenceJudgment(**judgment)
                    for judgment in _require_list(
                        values["evidence_judgments"],
                        "adjudication.evidence_judgments",
                        context,
                    )
                )
            adjudication = AnnotationAdjudication(**values)

        example_values = {key: record[key] for key in _SCHEMA_FIELDS if key in record}
        example_values["sources"] = tuple(sources)
        example_values["evidence"] = tuple(evidence)
        example_values["subclaims"] = tuple(subclaims)
        example_values["annotations"] = tuple(annotations)
        example_values["adjudication"] = adjudication
        example = EvaluationExample(**example_values)
    except EvaluationDataError:
        raise
    except (EvaluationSchemaError, TypeError, ValueError, KeyError) as exc:
        raise EvaluationDataError(f"{context}: schema validation failed: {exc}") from exc

    metadata = {key: value for key, value in record.items() if key not in _SCHEMA_FIELDS}
    return example, metadata


def _iter_dataset_records(dataset_path: Path):
    """Yield parsed records one at a time to avoid buffering a second dataset copy."""
    suffix = dataset_path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with dataset_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                context = f"{dataset_path.name}:line {line_number}"
                try:
                    yield json.loads(line), context
                except json.JSONDecodeError as exc:
                    raise EvaluationDataError(
                        f"{context}: invalid JSON: {exc.msg}."
                    ) from exc
        return

    if suffix == ".csv":
        with dataset_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationDataError(f"{dataset_path.name}: CSV header row is missing.")

            empty_headers = [
                f"column {index}"
                for index, name in enumerate(reader.fieldnames, start=1)
                if name is None or not name.strip()
            ]
            if empty_headers:
                raise EvaluationDataError(
                    f"{dataset_path.name}: CSV header contains empty column names at "
                    f"{', '.join(empty_headers)}. Add a name for each column."
                )

            stripped_headers = [name.strip() for name in reader.fieldnames]
            duplicates = sorted(
                name for name, count in Counter(stripped_headers).items() if count > 1
            )
            if duplicates:
                raise EvaluationDataError(
                    f"{dataset_path.name}: CSV header contains duplicate column names: "
                    f"{', '.join(repr(name) for name in duplicates)}. Rename duplicate columns."
                )

            missing_columns = _REQUIRED_FIELDS - set(reader.fieldnames)
            if missing_columns:
                raise EvaluationDataError(
                    f"{dataset_path.name}: missing required columns: "
                    f"{', '.join(sorted(missing_columns))}."
                )
            for line_number, row in enumerate(reader, start=2):
                context = f"{dataset_path.name}:row {line_number}"
                yield _parse_csv_nested_fields(row, context), context
        return

    raise EvaluationDataError("Supported evaluation dataset formats are .csv and .jsonl.")


def load_evaluation_dataset(
    path: str | Path,
    manifest: DatasetManifest,
) -> LoadedEvaluationDataset:
    """Load a CSV or JSONL dataset, validating each record and duplicate ID."""
    if not isinstance(manifest, DatasetManifest):
        raise EvaluationDataError("manifest must be a validated DatasetManifest instance.")
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise EvaluationDataError(f"Evaluation dataset file was not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix not in {".jsonl", ".ndjson", ".csv"}:
        raise EvaluationDataError("Supported evaluation dataset formats are .csv and .jsonl.")
    examples: list[EvaluationExample] = []
    metadata_records: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    seen_ids: set[str] = set()
    record_count = 0
    try:
        for raw_record, context in _iter_dataset_records(dataset_path):
            record_count += 1
            if not isinstance(raw_record, dict):
                raise EvaluationDataError(f"{context}: each dataset record must be a JSON object.")
            example, metadata = _to_example(raw_record, context)
            if example.family != manifest.family:
                raise EvaluationDataError(
                    f"{context}: record family {example.family.value!r} does not match "
                    f"manifest family {manifest.family.value!r}."
                )
            if example.example_id in seen_ids:
                raise EvaluationDataError(
                    f"{context}: duplicate example_id {example.example_id!r}."
                )
            seen_ids.add(example.example_id)
            examples.append(example)
            if metadata:
                metadata_records.append((example.example_id, tuple(metadata.items())))
    except EvaluationDataError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationDataError(f"Could not read evaluation dataset {dataset_path}: {exc}") from exc

    if record_count == 0:
        raise EvaluationDataError(f"Evaluation dataset contains no records: {dataset_path}")

    return LoadedEvaluationDataset(manifest, tuple(examples), tuple(metadata_records))
