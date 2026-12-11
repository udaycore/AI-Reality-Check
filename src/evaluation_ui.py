"""Streamlit interface for running local, prediction-only evaluations."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from evaluation.averitec import AVeriTeCDataError, AVeriTeCEvaluationResult, run_averitec_classification
from evaluation.predictions import PredictionBundleError
from evaluation.runner import (
    EvaluationRunError,
    EvaluationRunResult,
    PredictionAlignmentError,
    run_evaluation,
)
from evaluation.schema import (
    DatasetFamily,
    DatasetManifest,
    EligibilityStatus,
    EvaluationSchemaError,
    EvaluationSplit,
)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_DATASET_EXTENSIONS = {".csv", ".jsonl", ".ndjson"}
_AVERITEC_EXTENSIONS = {".json"}
_PREDICTION_EXTENSIONS = {".json"}


class EvaluationUIError(ValueError):
    """Raised when an uploaded evaluation input is invalid before runner use."""


def _upload_descriptor(upload: Any, label: str, allowed_extensions: set[str]) -> str:
    """Check the reported file size before inspecting content or staging bytes."""
    if upload is None:
        raise EvaluationUIError(f"Upload a {label} file to continue.")
    size = getattr(upload, "size", None)
    if type(size) is not int or size < 0:
        raise EvaluationUIError(f"Could not determine the size of the uploaded {label} file.")
    if size > MAX_UPLOAD_BYTES:
        raise EvaluationUIError(
            f"The {label} file exceeds the 50 MiB upload limit "
            f"({size / (1024 * 1024):.1f} MiB)."
        )
    name = getattr(upload, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise EvaluationUIError(f"The uploaded {label} file has no filename or extension.")
    suffix = Path(name).suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise EvaluationUIError(f"The {label} file must use one of these extensions: {allowed}.")
    return suffix


def _upload_contents(upload: Any, label: str) -> bytes:
    try:
        contents = upload.getvalue()
    except Exception as exc:
        raise EvaluationUIError(f"Could not read the uploaded {label} file.") from exc
    if not isinstance(contents, bytes):
        raise EvaluationUIError(f"The uploaded {label} file did not provide binary contents.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise EvaluationUIError(f"The {label} file exceeds the 50 MiB upload limit.")
    if len(contents) != upload.size:
        raise EvaluationUIError(f"The reported size of the uploaded {label} file did not match its contents.")
    return contents


def evaluate_uploaded_files(
    dataset_upload: Any,
    prediction_upload: Any,
    *,
    dataset_id: str,
    family: DatasetFamily | str,
    version: str,
    license: str,
    citation: str,
    source_url: str,
    sha256: str | None,
    split: EvaluationSplit | str,
    eligibility_status: EligibilityStatus | str | None = None,
) -> EvaluationRunResult:
    """Validate, temporarily stage, and run uploaded inputs with guaranteed cleanup."""
    # Inspect both reported sizes first. No uploaded bytes are read or staged until
    # both files have passed the per-file limit check.
    dataset_suffix = _upload_descriptor(dataset_upload, "dataset", _DATASET_EXTENSIONS)
    prediction_suffix = _upload_descriptor(
        prediction_upload, "prediction bundle", _PREDICTION_EXTENSIONS
    )
    try:
        dataset_family = DatasetFamily(family)
        selected_split = EvaluationSplit(split)
        manifest = DatasetManifest(
            dataset_id=dataset_id.strip(),
            family=dataset_family,
            version=version.strip(),
            license=license.strip(),
            citation=citation.strip(),
            source_url=source_url.strip(),
            sha256=sha256.strip() or None if isinstance(sha256, str) else None,
            eligibility_status=(
                EligibilityStatus.PENDING
                if eligibility_status is None and dataset_family == DatasetFamily.AI_SPECIFIC
                else eligibility_status
            ),
        )
    except (EvaluationSchemaError, TypeError, ValueError) as exc:
        raise EvaluationUIError(f"Dataset manifest or selection is invalid: {exc}") from exc

    dataset_bytes = _upload_contents(dataset_upload, "dataset")
    prediction_bytes = _upload_contents(prediction_upload, "prediction bundle")

    try:
        with tempfile.TemporaryDirectory(prefix="ai-reality-check-evaluation-") as directory:
            root = Path(directory)
            dataset_path = root / f"dataset{dataset_suffix}"
            prediction_path = root / f"predictions{prediction_suffix}"
            dataset_path.write_bytes(dataset_bytes)
            prediction_path.write_bytes(prediction_bytes)
            return run_evaluation(
                dataset_path,
                manifest,
                prediction_path,
                split=selected_split,
            )
    except (EvaluationRunError, PredictionBundleError):
        raise
    except OSError as exc:
        raise EvaluationUIError(f"Could not stage the uploaded evaluation files: {exc}") from exc


def evaluate_averitec_uploaded_files(
    train_upload: Any,
    dev_upload: Any,
    prediction_upload: Any,
    *,
    dataset_id: str,
    version: str,
    license: str,
    citation: str,
    source_url: str,
    sha256: str | None,
    split: EvaluationSplit | str,
) -> AVeriTeCEvaluationResult:
    """Stage the two official AVeriTeC files and score verdict classification only."""
    train_suffix = _upload_descriptor(train_upload, "AVeriTeC train dataset", _AVERITEC_EXTENSIONS)
    dev_suffix = _upload_descriptor(dev_upload, "AVeriTeC dev dataset", _AVERITEC_EXTENSIONS)
    prediction_suffix = _upload_descriptor(
        prediction_upload, "prediction bundle", _PREDICTION_EXTENSIONS
    )
    if train_suffix != ".json" or dev_suffix != ".json":
        raise EvaluationUIError("AVeriTeC train and dev inputs must be JSON files.")
    if Path(train_upload.name).name.casefold() != "train.json":
        raise EvaluationUIError("The training partition upload must be named train.json.")
    if Path(dev_upload.name).name.casefold() != "dev.json":
        raise EvaluationUIError("The development partition upload must be named dev.json.")
    try:
        selected_split = EvaluationSplit(split)
        manifest = DatasetManifest(
            dataset_id=dataset_id.strip(),
            family=DatasetFamily.AVERITEC,
            version=version.strip(),
            license=license.strip(),
            citation=citation.strip(),
            source_url=source_url.strip(),
            sha256=sha256.strip() or None if isinstance(sha256, str) else None,
        )
        if selected_split not in {EvaluationSplit.TRAIN, EvaluationSplit.VALIDATION}:
            raise EvaluationUIError("AVeriTeC supports its official train and dev/validation splits only.")
    except (EvaluationSchemaError, TypeError, ValueError) as exc:
        if isinstance(exc, EvaluationUIError):
            raise
        raise EvaluationUIError(f"Dataset manifest or selection is invalid: {exc}") from exc

    # Check every reported size before reading any uploaded bytes.
    train_bytes = _upload_contents(train_upload, "AVeriTeC train dataset")
    dev_bytes = _upload_contents(dev_upload, "AVeriTeC dev dataset")
    prediction_bytes = _upload_contents(prediction_upload, "prediction bundle")
    try:
        with tempfile.TemporaryDirectory(prefix="ai-reality-check-averitec-") as directory:
            root = Path(directory)
            train_path = root / f"train{train_suffix}"
            dev_path = root / f"dev{dev_suffix}"
            prediction_path = root / f"predictions{prediction_suffix}"
            train_path.write_bytes(train_bytes)
            dev_path.write_bytes(dev_bytes)
            prediction_path.write_bytes(prediction_bytes)
            return run_averitec_classification(
                train_path,
                dev_path,
                manifest,
                prediction_path,
                split=selected_split,
            )
    except (AVeriTeCDataError, EvaluationRunError, PredictionBundleError):
        raise
    except OSError as exc:
        raise EvaluationUIError(f"Could not stage the uploaded AVeriTeC files: {exc}") from exc


def format_metric(metric: Any, *, digits: int = 3) -> str:
    """Format a metric without turning an undefined value into zero."""
    if metric.value is None:
        reason = metric.undefined_reason or "No denominator is available."
        return f"Unavailable (denominator={metric.denominator}): {reason}"
    return f"{metric.value:.{digits}f} (denominator={metric.denominator})"


def _render_classification(title: str, metrics: Any) -> None:
    st.markdown(f"#### {title}")
    col_accuracy, col_f1 = st.columns(2)
    with col_accuracy:
        st.metric("Accuracy", format_metric(metrics.accuracy))
    with col_f1:
        st.metric("Macro F1", format_metric(metrics.macro_f1))

    class_rows = []
    for item in metrics.per_class:
        class_rows.append({
            "Class": item.label,
            "Precision": format_metric(item.precision),
            "Recall": format_metric(item.recall),
            "F1": format_metric(item.f1),
            "Gold support": item.support,
            "Predicted": item.predicted_count,
        })
    st.caption(
        "Per-class precision, recall, and F1 show denominators and undefined reasons; "
        "the table also includes gold support and predicted counts."
    )
    st.table(class_rows)

    matrix_rows = []
    for gold_label, row in zip(metrics.labels, metrics.confusion_matrix, strict=True):
        matrix_rows.append({"Gold \\ Predicted": gold_label, **dict(zip(metrics.labels, row, strict=True))})
    st.caption("Confusion matrix: rows are gold labels; columns are predicted labels.")
    st.table(matrix_rows)


def render_prediction_alignment_error(error: PredictionAlignmentError) -> None:
    """Display input coverage and the IDs that prevent a valid evaluation run."""
    st.error(str(error))
    coverage = "Unavailable" if error.coverage is None else f"{error.coverage:.1%}"
    col_expected, col_matched, col_coverage = st.columns(3)
    col_expected.metric("Expected prediction IDs", error.expected_count)
    col_matched.metric("Matched prediction IDs", error.matched_count)
    col_coverage.metric("Prediction-file coverage", coverage)
    st.caption(
        "Prediction-file coverage is an input-alignment check. No metrics were calculated. "
        "It is distinct from insufficient-evidence coverage below."
    )
    if error.missing_ids:
        with st.expander(f"Missing IDs ({len(error.missing_ids)})"):
            st.code("\n".join(error.missing_ids), language=None)
    if error.unexpected_ids:
        with st.expander(f"Unexpected IDs ({len(error.unexpected_ids)})"):
            st.code("\n".join(error.unexpected_ids), language=None)


def render_evaluation_result(result: EvaluationRunResult) -> None:
    """Render all existing evaluation metrics and provide the JSON export."""
    origin = result.run["evaluation_origin_declaration"]
    st.subheader("Evaluation results")
    st.caption(f"Prediction bundle origin declaration: {origin} (self-reported).")
    if origin == "synthetic_test":
        st.info("Synthetic test data: these results are not benchmark results.")
    elif origin == "benchmark_candidate":
        st.warning("Benchmark provenance is self-reported and has not been independently verified.")

    st.write(
        f"Dataset family: **{result.dataset['family']}** · "
        f"Version: **{result.dataset['version']}** · "
        f"Split: **{result.run['split']}**"
    )
    if result.dataset.get("family") == DatasetFamily.AI_SPECIFIC.value:
        status = result.dataset.get("eligibility_status") or "pending"
        if result.dataset.get("eligibility_status_is_user_attested"):
            st.caption(f"Eligibility status: {status} (user-attested; not independently verified).")
        else:
            st.caption(f"Eligibility status: {status}; synthetic test path is not an approval.")

    expected_predictions = result.counts["selected_split_examples"]
    matched_predictions = result.counts["prediction_records"]
    prediction_coverage = (
        matched_predictions / expected_predictions if expected_predictions else None
    )
    coverage_text = (
        "Unavailable"
        if prediction_coverage is None
        else f"{matched_predictions}/{expected_predictions} ({prediction_coverage:.1%})"
    )
    st.metric("Prediction-file coverage", coverage_text)
    st.caption(
        "Prediction-file coverage is an input-alignment count; insufficient-evidence coverage "
        "below measures verdict abstention behavior."
    )
    with st.expander("Evaluation counts and provenance"):
        st.json({
            "counts": dict(result.counts),
            "dataset": dict(result.dataset),
            "prediction_bundle": dict(result.predictions),
            "run": dict(result.run),
        })

    st.markdown("### Retrieval")
    retrieval = result.retrieval
    st.caption(
        f"Precision@{retrieval.precision_k}, Recall@{retrieval.recall_k}, "
        f"MRR@{retrieval.mrr_k}; {retrieval.query_count} queries, "
        f"{retrieval.queries_without_relevant_evidence} without relevant gold evidence."
    )
    retrieval_columns = st.columns(3)
    retrieval_items = (
        ("Precision@K", retrieval.precision_at_k),
        ("Recall@K", retrieval.recall_at_k),
        ("MRR@K", retrieval.mean_reciprocal_rank_at_k),
    )
    for column, (label, metric) in zip(retrieval_columns, retrieval_items, strict=True):
        column.metric(label, format_metric(metric))
    if retrieval.queries:
        with st.expander("Per-query retrieval metrics"):
            st.table([
                {
                    "Query ID": item.query_id,
                    "Precision@K": format_metric(item.precision_at_k),
                    "Recall@K": format_metric(item.recall_at_k),
                    "Reciprocal rank@K": format_metric(item.reciprocal_rank_at_k),
                    "Relevant evidence": item.relevant_evidence_count,
                }
                for item in retrieval.queries
            ])

    st.markdown("### Final verdict")
    _render_classification("Verdict classification", result.final_verdict)

    st.markdown("### NLI classification")
    st.write(
        f"Gold pairs: {result.gold_pair_nli.scored_pair_count} scored of "
        f"{result.gold_pair_nli.gold_pair_count}; "
        f"{result.gold_pair_nli.missing_prediction_count} missing predictions."
    )
    _render_classification("Gold-pair NLI", result.gold_pair_nli.classification)
    st.write(
        f"Retrieved annotated pairs: {result.retrieved_nli.scored_pair_count} scored of "
        f"{result.retrieved_nli.gold_pair_count}; "
        f"{result.retrieved_nli.missing_prediction_count} missing NLI predictions; "
        f"{result.retrieved_nli.unannotated_retrieved_evidence_count} retrieved items lack "
        f"gold annotations; {result.retrieved_nli.unscored_prediction_count} supplied NLI "
        "predictions could not be scored."
    )
    _render_classification("Retrieved-pair NLI", result.retrieved_nli.classification)

    st.markdown("### Insufficient-evidence behavior")
    insufficient = result.insufficient_evidence
    st.metric(
        "Insufficient-evidence coverage",
        format_metric(insufficient.coverage),
        help="Verdict abstention behavior from the evaluation metrics; separate from prediction-file ID coverage.",
    )
    st.write(f"False directional rate: {format_metric(insufficient.false_directional_rate)}")
    st.write(f"Selective error: {format_metric(insufficient.selective_error)}")
    _render_classification("Insufficient-evidence verdict classification", insufficient.classification)
    st.table([
        {
            "Evidence stratum": item.stratum,
            "Count": item.count,
            "False directional rate": format_metric(item.false_directional_rate),
        }
        for item in insufficient.evidence_strata
    ])

    st.markdown("### Evidence attribution")
    attribution = result.evidence_attribution
    attribution_columns = st.columns(4)
    for column, (label, metric) in zip(
        attribution_columns,
        (
            ("Tuple precision", attribution.tuple_precision),
            ("Tuple recall", attribution.tuple_recall),
            ("Tuple F1", attribution.tuple_f1),
            ("Exact assignment accuracy", attribution.exact_assignment_accuracy),
        ),
        strict=True,
    ):
        column.metric(label, format_metric(metric))
    st.caption(
        f"{attribution.annotated_example_count} examples with annotated subclaims; "
        f"{attribution.excluded_example_count} excluded; "
        f"{attribution.eligible_evidence_count} eligible evidence items."
    )

    st.download_button(
        "Download machine-readable JSON",
        data=result.to_json(),
        file_name="ai-reality-check-evaluation-results.json",
        mime="application/json",
        key="evaluation_json_download",
    )


def render_averitec_result(result: AVeriTeCEvaluationResult) -> None:
    """Render AVeriTeC final-verdict classification with other metrics unavailable."""
    st.subheader("AVeriTeC classification-only results")
    st.info(
        "AVeriTeC supplies claim verdicts and question/answer records, but no explicit "
        "per-answer relevance or NLI labels. Only final-verdict classification is scored."
    )
    origin = result.run["evaluation_origin_declaration"]
    st.caption(f"Prediction bundle origin declaration: {origin} (self-reported).")
    if origin == "synthetic_test":
        st.warning("Synthetic test data: these results are not benchmark results.")
    elif origin == "benchmark_candidate":
        st.warning("Benchmark origin is self-reported and has not been independently verified.")
    st.write(
        f"Official partition: **{result.dataset['official_partition']}** · "
        f"Project split: **{result.run['split']}** · "
        f"Conversion: **{result.run['conversion_version']}**"
    )
    st.write(
        f"Included: {result.counts['included_examples']} · "
        f"Quarantined empty claims: {result.counts['quarantined_empty_claims']} · "
        f"Predictions matched: {result.counts['prediction_ids_matched']}"
    )
    with st.expander("Dataset provenance and exclusion counts"):
        st.json({"counts": dict(result.counts), "dataset": dict(result.dataset), "run": dict(result.run)})
    st.markdown("### Final verdict")
    _render_classification("AVeriTeC verdict classification", result.final_verdict)
    st.markdown("### Other metric groups")
    for metric_name, metadata in result.unavailable_metrics.items():
        st.markdown(f"**{metric_name.replace('_', ' ').title()}:** Unavailable")
        st.caption(metadata["reason"])
    st.download_button(
        "Download machine-readable JSON",
        data=result.to_json(),
        file_name="ai-reality-check-averitec-classification-results.json",
        mime="application/json",
        key="averitec_evaluation_json_download",
    )


def render_evaluation_page() -> None:
    """Render a local upload workflow that never invokes verification models."""
    st.title("Evaluation")
    st.write(
        "Score an existing prediction bundle against a local evaluation dataset. "
        "This page does not load models or run claim verification."
    )
    st.caption("Each uploaded file is limited to 50 MiB. Dataset URLs are stored as provenance only; they are never fetched.")

    with st.form("evaluation_upload_form", clear_on_submit=False):
        family = st.selectbox("Dataset family", options=[item.value for item in DatasetFamily])
        if family == DatasetFamily.AVERITEC.value:
            st.caption("Upload both official AVeriTeC partitions. Dev is reported as validation; no rows are reassigned.")
            train_upload = st.file_uploader("Official AVeriTeC train.json", type=["json"], key="averitec_train_upload")
            dev_upload = st.file_uploader("Official AVeriTeC dev.json", type=["json"], key="averitec_dev_upload")
            dataset_upload = None
            split_options = [EvaluationSplit.TRAIN.value, EvaluationSplit.VALIDATION.value]
        else:
            dataset_upload = st.file_uploader(
                "Evaluation dataset (CSV, JSONL, or NDJSON)",
                type=["csv", "jsonl", "ndjson"],
                key="evaluation_dataset_upload",
            )
            train_upload = dev_upload = None
            split_options = [item.value for item in EvaluationSplit]
        prediction_upload = st.file_uploader(
            "Prediction bundle (JSON)", type=["json"], key="evaluation_prediction_upload"
        )
        split = st.selectbox("Evaluation split", options=split_options)
        dataset_id = st.text_input("Dataset ID")
        version = st.text_input(
            "Dataset version",
            help=(
                "For AVeriTeC, use dataset_version from data/processed/averitec/"
                "conversion_manifest.json so prediction IDs are bound to these input hashes."
            ),
        )
        license_name = st.text_input("Dataset license")
        citation = st.text_input("Dataset citation")
        source_url = st.text_input("Dataset source URL (provenance only)")
        eligibility_status = None
        if family == DatasetFamily.AI_SPECIFIC.value:
            eligibility_status = st.selectbox(
                "AI-specific dataset eligibility",
                options=[item.value for item in EligibilityStatus],
                index=0,
                help=(
                    "User-reviewed status from the governance checklist. Approval is self-attested; "
                    "the application does not independently verify permissions. Each source in the "
                    "dataset must also declare eligibility_status='approved'."
                ),
            )
        sha256 = st.text_input(
            "Expected dataset SHA-256 (optional)",
            help=(
                "For AVeriTeC, this is the combined train/dev input hash from "
                "conversion_manifest.json."
            ),
        )
        submitted = st.form_submit_button("Validate and evaluate", type="primary")

    if submitted:
        st.session_state.pop("evaluation_result", None)
        st.session_state.pop("evaluation_alignment_error", None)
        st.session_state.pop("evaluation_error", None)
        try:
            if family == DatasetFamily.AVERITEC.value:
                result = evaluate_averitec_uploaded_files(
                    train_upload,
                    dev_upload,
                    prediction_upload,
                    dataset_id=dataset_id,
                    version=version,
                    license=license_name,
                    citation=citation,
                    source_url=source_url,
                    sha256=sha256,
                    split=split,
                    eligibility_status=eligibility_status,
                )
            else:
                result = evaluate_uploaded_files(
                    dataset_upload,
                    prediction_upload,
                    dataset_id=dataset_id,
                    family=family,
                    version=version,
                    license=license_name,
                    citation=citation,
                    source_url=source_url,
                    sha256=sha256,
                    split=split,
                )
            st.session_state["evaluation_result"] = result
        except PredictionAlignmentError as exc:
            st.session_state["evaluation_alignment_error"] = exc
        except (EvaluationUIError, EvaluationRunError, PredictionBundleError, ValueError, OSError) as exc:
            st.session_state["evaluation_error"] = str(exc)
        except Exception as exc:
            st.session_state["evaluation_error"] = f"Evaluation could not be completed: {exc}"

    alignment_error = st.session_state.get("evaluation_alignment_error")
    if isinstance(alignment_error, PredictionAlignmentError):
        render_prediction_alignment_error(alignment_error)
    error_message = st.session_state.get("evaluation_error")
    if error_message:
        st.error(error_message)
    result = st.session_state.get("evaluation_result")
    if isinstance(result, AVeriTeCEvaluationResult):
        render_averitec_result(result)
    elif isinstance(result, EvaluationRunResult):
        render_evaluation_result(result)
