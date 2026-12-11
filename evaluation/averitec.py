"""AVeriTeC conversion and classification-only evaluation.

AVeriTeC provides claim verdicts and question/answer evidence, but does not
provide per-answer claim relevance or NLI labels. This adapter deliberately
keeps those annotations unavailable instead of manufacturing GoldEvidence.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from evaluation.metrics import ClassificationMetrics, classification_metrics
from evaluation.predictions import PredictionBundleError, load_prediction_bundle
from evaluation.runner import (
    EvaluationRunError,
    PredictionAlignmentError,
    _git_provenance,
    _json_value,
    _software_versions,
)
from evaluation.schema import (
    AVERI_TEC_LABEL_MAP,
    DatasetFamily,
    DatasetManifest,
    EvaluationSplit,
    FinalVerdict,
)


AVERITEC_CONVERSION_VERSION = "1.0.0"
AVERITEC_OFFICIAL_URL = "https://fever.ai/dataset/averitec.html"
AVERITEC_CITATION = (
    "Schlichtkrull, Guo, and Vlachos. AVeriTeC: A Dataset for Real-world Claim "
    "Verification with Evidence from the Web. NeurIPS 2023 Datasets and Benchmarks."
)
_PARTITION_SPLITS = {
    "train": EvaluationSplit.TRAIN,
    "dev": EvaluationSplit.VALIDATION,
}
_REQUIRED_RAW_FIELDS = {"claim", "label", "questions"}
_ANSWER_TYPES = {"Boolean", "Abstractive", "Extractive", "Unanswerable"}


class AVeriTeCDataError(ValueError):
    """Raised when local AVeriTeC files cannot be safely converted."""


def is_http_url(value: object) -> bool:
    """Return whether a raw value is an absolute HTTP(S) URL with a host."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlparse(value.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AVeriTeCDataError(f"Could not read AVeriTeC input {path}: {exc}") from exc
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class AVeriTeCRecord:
    """Validated classification record and untouched source record metadata."""

    example_id: str
    official_partition: str
    split: EvaluationSplit
    claim: str
    original_label: str
    verdict: FinalVerdict
    original_row_number: int
    original_record: Mapping[str, Any]
    source_url_audit: tuple[Mapping[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return an explicit classification-only representation."""
        return {
            "example_id": self.example_id,
            "family": DatasetFamily.AVERITEC.value,
            "official_partition": self.official_partition,
            "split": self.split.value,
            "claim": self.claim,
            "original_label": self.original_label,
            "verdict": self.verdict.value,
            "source_url_audit": [dict(item) for item in self.source_url_audit],
            "original_record": dict(self.original_record),
            "evidence_annotations": {
                "relevant_to_claim": "unavailable_in_source_dataset",
                "nli_label": "unavailable_in_source_dataset",
            },
        }


@dataclass(frozen=True, slots=True)
class QuarantinedAVeriTeCRecord:
    official_partition: str
    original_row_number: int
    example_id: str
    exclusion_reason: str
    original_record: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "official_partition": self.official_partition,
            "original_row_number": self.original_row_number,
            "example_id": self.example_id,
            "exclusion_reason": self.exclusion_reason,
            "original_record": dict(self.original_record),
        }


@dataclass(frozen=True, slots=True)
class AVeriTeCPartition:
    official_partition: str
    split: EvaluationSplit
    source_filename: str
    source_sha256: str
    source_row_count: int
    records: tuple[AVeriTeCRecord, ...]
    quarantined: tuple[QuarantinedAVeriTeCRecord, ...]
    valid_source_url_count: int
    invalid_source_url_count: int
    missing_source_url_count: int

    @property
    def exclusion_counts(self) -> dict[str, int]:
        counts = Counter(item.exclusion_reason for item in self.quarantined)
        return dict(sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class AVeriTeCConversion:
    train: AVeriTeCPartition
    validation: AVeriTeCPartition
    conversion_version: str = AVERITEC_CONVERSION_VERSION

    @property
    def dataset_version(self) -> str:
        return f"local-{self.train.source_sha256[:12]}-{self.validation.source_sha256[:12]}"

    @property
    def combined_sha256(self) -> str:
        return hashlib.sha256(
            f"{self.train.source_sha256}{self.validation.source_sha256}".encode("ascii")
        ).hexdigest()

    @property
    def records(self) -> tuple[AVeriTeCRecord, ...]:
        return self.train.records + self.validation.records

    @property
    def quarantined(self) -> tuple[QuarantinedAVeriTeCRecord, ...]:
        return self.train.quarantined + self.validation.quarantined

    def manifest_dict(self) -> dict[str, Any]:
        """Build conversion provenance without fabricating release metadata."""
        return {
            "dataset_id": "averitec",
            "dataset_version": self.dataset_version,
            "combined_inputs_sha256": self.combined_sha256,
            "dataset_family": DatasetFamily.AVERITEC.value,
            "license": "CC BY-NC 4.0",
            "attribution": AVERITEC_CITATION,
            "non_commercial_restriction": True,
            "dataset_source_url": AVERITEC_OFFICIAL_URL,
            "conversion_version": self.conversion_version,
            "conversion_timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "official_split_mapping": {"train": "train", "dev": "validation"},
            "input_files": {
                "train": {
                    "filename": self.train.source_filename,
                    "sha256": self.train.source_sha256,
                    "rows": self.train.source_row_count,
                },
                "dev": {
                    "filename": self.validation.source_filename,
                    "sha256": self.validation.source_sha256,
                    "rows": self.validation.source_row_count,
                },
            },
            "partitions": {
                "train": _partition_counts(self.train),
                "dev": _partition_counts(self.validation),
            },
            "exclusion_counts": {
                "train": self.train.exclusion_counts,
                "dev": self.validation.exclusion_counts,
                "total": dict(sorted(Counter(
                    item.exclusion_reason for item in self.quarantined
                ).items())),
            },
            "source_url_audit_counts": {
                "train": _url_counts(self.train),
                "dev": _url_counts(self.validation),
            },
            "metric_scope": "classification_only",
            "unavailable_annotations": ["relevant_to_claim", "nli_label", "subclaim_attribution"],
        }

    def write(self, output_directory: str | Path) -> Path:
        """Write deterministic partition JSONL and a provenance manifest, refusing overwrite."""
        destination = Path(output_directory)
        if destination.exists():
            raise AVeriTeCDataError(f"Refusing to overwrite existing conversion directory: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                prefix=f".{destination.name}-", dir=destination.parent
            ) as temporary:
                staging = Path(temporary)
                _write_jsonl(staging / "train.jsonl", (item.to_dict() for item in self.train.records))
                _write_jsonl(
                    staging / "validation.jsonl",
                    (item.to_dict() for item in self.validation.records),
                )
                _write_jsonl(
                    staging / "quarantine.jsonl",
                    (item.to_dict() for item in self.quarantined),
                )
                (staging / "conversion_manifest.json").write_text(
                    json.dumps(self.manifest_dict(), ensure_ascii=False, indent=2, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )
                staging.rename(destination)
        except FileExistsError as exc:
            raise AVeriTeCDataError(
                f"Refusing to overwrite existing conversion directory: {destination}"
            ) from exc
        except OSError as exc:
            raise AVeriTeCDataError(f"Could not write converted AVeriTeC data: {exc}") from exc
        return destination


def _partition_counts(partition: AVeriTeCPartition) -> dict[str, int]:
    return {
        "source_records": partition.source_row_count,
        "included_records": len(partition.records),
        "quarantined_records": len(partition.quarantined),
    }


def _url_counts(partition: AVeriTeCPartition) -> dict[str, int]:
    return {
        "valid_http_urls": partition.valid_source_url_count,
        "invalid_urls": partition.invalid_source_url_count,
        "missing_urls": partition.missing_source_url_count,
    }


def _write_jsonl(path: Path, records: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read_partition(path: Path, official_partition: str) -> AVeriTeCPartition:
    if official_partition not in _PARTITION_SPLITS:
        raise AVeriTeCDataError("official_partition must be exactly 'train' or 'dev'.")
    if not path.is_file():
        raise AVeriTeCDataError(f"AVeriTeC {official_partition} file was not found: {path}")
    try:
        raw_records = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AVeriTeCDataError(f"Could not parse AVeriTeC {official_partition} JSON: {exc}") from exc
    if not isinstance(raw_records, list):
        raise AVeriTeCDataError(f"AVeriTeC {official_partition} JSON must contain a record array.")

    split = _PARTITION_SPLITS[official_partition]
    included: list[AVeriTeCRecord] = []
    quarantined: list[QuarantinedAVeriTeCRecord] = []
    valid_urls = invalid_urls = missing_urls = 0
    for row_number, raw in enumerate(raw_records, start=1):
        context = f"{path.name}:row {row_number}"
        if not isinstance(raw, dict):
            raise AVeriTeCDataError(f"{context}: record must be a JSON object.")
        missing_fields = _REQUIRED_RAW_FIELDS - raw.keys()
        if missing_fields:
            raise AVeriTeCDataError(
                f"{context}: missing required source fields: {', '.join(sorted(missing_fields))}."
            )
        original_label = raw["label"]
        if not isinstance(original_label, str) or original_label not in AVERI_TEC_LABEL_MAP:
            raise AVeriTeCDataError(
                f"{context}: unsupported original AVeriTeC label {original_label!r}."
            )
        claim = raw["claim"]
        example_id = f"averitec-{official_partition}-{row_number:06d}"
        question_list = raw["questions"]
        if not isinstance(question_list, list):
            raise AVeriTeCDataError(f"{context}: questions must be an array.")
        url_audit: list[dict[str, Any]] = []
        for question_number, question in enumerate(question_list, start=1):
            if not isinstance(question, dict):
                raise AVeriTeCDataError(
                    f"{context}: questions[{question_number - 1}] must be an object."
                )
            answers = question.get("answers", [])
            if not isinstance(answers, list):
                raise AVeriTeCDataError(
                    f"{context}: questions[{question_number - 1}].answers must be an array."
                )
            for answer_number, answer in enumerate(answers, start=1):
                if not isinstance(answer, dict):
                    raise AVeriTeCDataError(
                        f"{context}: answer {question_number}.{answer_number} must be an object."
                    )
                if "answer" not in answer:
                    raise AVeriTeCDataError(
                        f"{context}: answer {question_number}.{answer_number} is missing 'answer'."
                    )
                if not isinstance(answer["answer"], str):
                    raise AVeriTeCDataError(
                        f"{context}: answer {question_number}.{answer_number}.answer must be text."
                    )
                answer_type = answer.get("answer_type")
                if not isinstance(answer_type, str) or answer_type not in _ANSWER_TYPES:
                    raise AVeriTeCDataError(
                        f"{context}: answer {question_number}.{answer_number} has unsupported "
                        f"answer_type {answer_type!r}."
                    )
                raw_url = answer.get("source_url")
                cached_url = answer.get("cached_source_url")
                valid = is_http_url(raw_url)
                cached_valid = is_http_url(cached_url)
                valid_urls += int(valid)
                missing_urls += int("source_url" not in answer or raw_url is None or raw_url == "")
                invalid_urls += int(not valid and raw_url not in (None, ""))
                url_audit.append({
                    "question_number": question_number,
                    "answer_number": answer_number,
                    "source_url": raw_url,
                    "source_url_valid_http": valid,
                    "cached_source_url": cached_url,
                    "cached_source_url_valid_http": cached_valid,
                })

        if not isinstance(claim, str) or not claim.strip():
            quarantined.append(QuarantinedAVeriTeCRecord(
                official_partition=official_partition,
                original_row_number=row_number,
                example_id=example_id,
                exclusion_reason=(
                    "empty_claim" if isinstance(claim, str) else "invalid_claim_type"
                ),
                original_record=raw,
            ))
            continue
        included.append(AVeriTeCRecord(
            example_id=example_id,
            official_partition=official_partition,
            split=split,
            claim=claim,
            original_label=original_label,
            verdict=AVERI_TEC_LABEL_MAP[original_label],
            original_row_number=row_number,
            original_record=raw,
            source_url_audit=tuple(url_audit),
        ))

    return AVeriTeCPartition(
        official_partition=official_partition,
        split=split,
        source_filename=path.name,
        source_sha256=_sha256(path),
        source_row_count=len(raw_records),
        records=tuple(included),
        quarantined=tuple(quarantined),
        valid_source_url_count=valid_urls,
        invalid_source_url_count=invalid_urls,
        missing_source_url_count=missing_urls,
    )


def convert_averitec_dataset(
    train_path: str | Path,
    dev_path: str | Path,
    *,
    output_directory: str | Path | None = None,
) -> AVeriTeCConversion:
    """Validate local official files and optionally persist a non-destructive conversion."""
    train = _read_partition(Path(train_path), "train")
    dev = _read_partition(Path(dev_path), "dev")
    conversion = AVeriTeCConversion(train=train, validation=dev)
    if output_directory is not None:
        conversion.write(output_directory)
    return conversion


@dataclass(frozen=True, slots=True)
class AVeriTeCEvaluationResult:
    run: Mapping[str, Any]
    dataset: Mapping[str, Any]
    predictions: Mapping[str, Any]
    counts: Mapping[str, int]
    final_verdict: ClassificationMetrics
    unavailable_metrics: Mapping[str, Mapping[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return _json_value({
            "result_schema_version": 1,
            "evaluation_mode": "averitec_classification_only",
            "run": self.run,
            "dataset": self.dataset,
            "predictions": self.predictions,
            "counts": self.counts,
            "metrics": {
                "final_verdict": self.final_verdict,
                **{name: dict(value) for name, value in self.unavailable_metrics.items()},
            },
        })

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


_UNAVAILABLE = {
    key: {
        "status": "unavailable",
        "reason": "AVeriTeC records do not contain the required per-answer relevance/NLI or "
        "subclaim annotations; no value or denominator was inferred.",
    }
    for key in (
        "retrieval",
        "gold_pair_nli",
        "retrieved_nli",
        "insufficient_evidence",
        "evidence_attribution",
    )
}


def _run_averitec_classification_impl(
    train_path: str | Path,
    dev_path: str | Path,
    manifest: DatasetManifest,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
    _allow_synthetic_test_fixture: bool = False,
) -> AVeriTeCEvaluationResult:
    """Evaluate only final-verdict classification for one official AVeriTeC partition."""
    if not isinstance(manifest, DatasetManifest):
        raise EvaluationRunError("manifest must be a validated DatasetManifest instance.")
    if manifest.family != DatasetFamily.AVERITEC:
        raise EvaluationRunError("AVeriTeC classification requires an AVeriTeC manifest.")
    try:
        selected_split = EvaluationSplit(split)
    except (TypeError, ValueError) as exc:
        raise EvaluationRunError("split must be train or validation for AVeriTeC.") from exc
    if selected_split not in {EvaluationSplit.TRAIN, EvaluationSplit.VALIDATION}:
        raise EvaluationRunError("AVeriTeC evaluation preserves train/dev; test is unavailable.")

    conversion = convert_averitec_dataset(train_path, dev_path)
    if manifest.sha256 is not None and manifest.sha256.lower() != conversion.combined_sha256:
        raise EvaluationRunError(
            "Dataset SHA-256 does not match the combined train/dev input hash: "
            f"expected {manifest.sha256}, computed {conversion.combined_sha256}."
        )
    if manifest.version != conversion.dataset_version:
        raise EvaluationRunError(
            "Dataset version does not match the uploaded train/dev files; use the local "
            f"conversion version {conversion.dataset_version!r}."
        )
    partition = conversion.train if selected_split == EvaluationSplit.TRAIN else conversion.validation
    selected_records = partition.records
    prediction_file = Path(predictions_path)
    if not prediction_file.is_file():
        raise EvaluationRunError(f"Prediction file was not found: {prediction_file}")
    bundle = load_prediction_bundle(prediction_file)
    if bundle.origin_declaration == "synthetic_test":
        if not _allow_synthetic_test_fixture:
            raise EvaluationRunError(
                "Synthetic-origin AVeriTeC bundles are restricted to the isolated "
                "test-only evaluation path and cannot be scored by production evaluation."
            )
        if bundle.configuration.get("fixture_only") is not True:
            raise EvaluationRunError(
                "The test-only AVeriTeC path requires producer.configuration.fixture_only=true."
            )
    elif _allow_synthetic_test_fixture:
        raise EvaluationRunError(
            "The test-only AVeriTeC path accepts only bundles declared synthetic_test."
        )
    identity_mismatches = []
    if bundle.dataset_id != manifest.dataset_id:
        identity_mismatches.append("dataset_id")
    if bundle.dataset_version != manifest.version:
        identity_mismatches.append("dataset version")
    if bundle.family != DatasetFamily.AVERITEC:
        identity_mismatches.append("family")
    if bundle.split != selected_split:
        identity_mismatches.append("prediction split")
    if identity_mismatches:
        raise EvaluationRunError(
            "Prediction bundle does not match the selected AVeriTeC dataset: "
            + ", ".join(identity_mismatches)
            + "."
        )

    expected_ids = tuple(item.example_id for item in selected_records)
    prediction_by_id = {item.example_id: item for item in bundle.predictions}
    expected_set = set(expected_ids)
    matched = tuple(item for item in expected_ids if item in prediction_by_id)
    missing = tuple(sorted(expected_set - set(prediction_by_id)))
    unexpected = tuple(sorted(set(prediction_by_id) - expected_set))
    if missing or unexpected:
        raise PredictionAlignmentError(
            expected_ids=expected_ids,
            matched_ids=matched,
            missing_ids=missing,
            unexpected_ids=unexpected,
        )

    metrics = classification_metrics(
        [item.verdict for item in selected_records],
        [prediction_by_id[item.example_id].verdict for item in selected_records],
        labels=tuple(FinalVerdict),
    )
    git_commit, git_dirty = _git_provenance()
    timestamp = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    run = {
        "timestamp_utc": timestamp,
        "split": selected_split.value,
        "official_partition": partition.official_partition,
        "evaluation_origin_declaration": bundle.origin_declaration,
        "origin_declaration_is_self_reported": True,
        "conversion_version": conversion.conversion_version,
        "software": {
            "python": sys.version,
            "packages": _software_versions(),
            "platform": platform.platform(),
            "git_commit": git_commit,
            "git_worktree_dirty": git_dirty,
        },
        "byte_for_byte_reproducibility_claimed": False,
    }
    dataset = {
        "dataset_id": manifest.dataset_id,
        "family": DatasetFamily.AVERITEC.value,
        "version": manifest.version,
        "license": manifest.license,
        "citation": manifest.citation,
        "source_url": manifest.source_url,
        "official_partition": partition.official_partition,
        "input_sha256": {
            "train": conversion.train.source_sha256,
            "dev": conversion.validation.source_sha256,
            "combined": conversion.combined_sha256,
        },
        "exclusion_counts": {
            "train": conversion.train.exclusion_counts,
            "dev": conversion.validation.exclusion_counts,
        },
        "source_url_audit_counts": {
            "train": _url_counts(conversion.train),
            "dev": _url_counts(conversion.validation),
        },
        "split_policy": "official train preserved; official dev mapped to validation without reassignment",
        "non_commercial_restriction": True,
    }
    predictions = {
        "filename": bundle.source_name,
        "sha256": bundle.sha256,
        "format_version": 1,
        "producer": {
            "name": bundle.producer_name,
            "model_id": bundle.model_id,
            "model_revision": bundle.model_revision,
            "seed": bundle.seed,
            "configuration": dict(bundle.configuration),
        },
    }
    counts = {
        "official_partition_source_records": partition.source_row_count,
        "included_examples": len(selected_records),
        "quarantined_empty_claims": len(partition.quarantined),
        "prediction_records": len(bundle.predictions),
        "prediction_ids_matched": len(matched),
    }
    return AVeriTeCEvaluationResult(
        run=run,
        dataset=dataset,
        predictions=predictions,
        counts=counts,
        final_verdict=metrics,
        unavailable_metrics=_UNAVAILABLE,
    )


def run_averitec_classification(
    train_path: str | Path,
    dev_path: str | Path,
    manifest: DatasetManifest,
    predictions_path: str | Path,
    *,
    split: EvaluationSplit | str,
) -> AVeriTeCEvaluationResult:
    """Run production AVeriTeC classification; synthetic bundles are test-only."""
    return _run_averitec_classification_impl(
        train_path,
        dev_path,
        manifest,
        predictions_path,
        split=split,
    )
