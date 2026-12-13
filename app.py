"""Streamlit dashboard for the AI Reality Check project."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

from src.evaluation_ui import render_evaluation_page
from src.data_loader import EvidenceCorpusSnapshot
from src.ui_logic import MAX_CLAIM_LENGTH, submission_message, validate_claim

if TYPE_CHECKING:
    from src.config import VerificationSettings
    from src.report_generator import EvidenceReportItem
    from src.verdict_engine import VerificationResult

LOGGER = logging.getLogger(__name__)


@st.cache_resource(
    show_spinner=False,
    max_entries=1,
    hash_funcs={EvidenceCorpusSnapshot: lambda snapshot: snapshot.sha256},
)
def get_verification_engine(
    settings: VerificationSettings, corpus_snapshot: EvidenceCorpusSnapshot
):
    """Cache one local corpus index by settings and the captured corpus digest."""
    from src.verification_engine import ClaimVerificationEngine

    return ClaimVerificationEngine.from_records(
        corpus_snapshot.records,
        embedding_model=settings.embedding_model,
        nli_model=settings.nli_model,
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
        nli_min_probability=settings.nli_min_probability,
        nli_min_margin=settings.nli_min_margin,
    )


def configure_page() -> None:
    """Set dashboard metadata and apply a theme-aware visual style."""
    st.set_page_config(
        page_title="AI Reality Check",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1180px; padding-top: 2.5rem; padding-bottom: 4rem; }
        .arc-eyebrow { color: #51d6c2; font-size: .76rem; font-weight: 700;
            letter-spacing: .16em; text-transform: uppercase; margin-bottom: .55rem; }
        .arc-title { font-size: clamp(2.2rem, 5vw, 3.45rem); font-weight: 750;
            letter-spacing: -.05em; line-height: 1.08; margin: 0; }
        .arc-subtitle { font-size: 1.04rem; line-height: 1.65; max-width: 760px;
            margin-top: .8rem; opacity: .78; }
        div[data-testid="stTextArea"] textarea { border-radius: 12px; }
        div.stButton > button[kind="primary"] { border-radius: 10px; font-weight: 650;
            padding: .55rem 1.15rem; }
        @media (max-width: 700px) {
            .block-container { padding-top: 1.35rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render project branding and a concise purpose statement."""
    st.markdown('<div class="arc-eyebrow">Evidence first · Open source · Transparent</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="arc-title">AI REALITY CHECK</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="arc-subtitle">A transparent workspace for examining claims about artificial '
        'intelligence. Conclusions are designed to be grounded in traceable evidence.</p>',
        unsafe_allow_html=True,
    )
    st.divider()


def render_claim_input() -> VerificationResult | None:
    """Render claim input and run the configured evidence pipeline when available."""
    from src.config import VerificationSettings
    from src.data_loader import EvidenceDataError, load_evidence_snapshot
    from src.embeddings import ModelLoadError
    from src.evidence_retrieval import EvidenceRetrievalError
    from src.nli_classifier import NLIError

    st.subheader("Submit a claim")
    st.caption("Enter a specific, checkable statement about artificial intelligence.")
    with st.form("claim_form", clear_on_submit=False):
        claim = st.text_area(
            "Claim",
            placeholder="Example: A specific, verifiable statement about an AI system…",
            height=135,
            max_chars=MAX_CLAIM_LENGTH + 1,
            help=f"Maximum {MAX_CLAIM_LENGTH:,} characters.",
        )
        submitted = st.form_submit_button("Analyze claim", type="primary")

    if submitted:
        error = validate_claim(claim)
        if error:
            st.error(error)
        else:
            try:
                submission_message(claim)
                settings = VerificationSettings.from_environment()
                evidence_path = Path(settings.evidence_file)
                if not evidence_path.is_file():
                    st.info(
                        "Your claim was accepted, but no analysis was performed because an evidence "
                        f"file is not configured or present at `{evidence_path}`. Add a local CSV or "
                        "JSONL file with `text` and `source` fields, then try again. No verdict was produced."
                    )
                    return None
                with st.spinner("Retrieving and assessing sourced evidence…"):
                    settings = replace(settings, evidence_file=str(evidence_path.resolve()))
                    corpus_snapshot = load_evidence_snapshot(evidence_path)
                    engine = get_verification_engine(settings, corpus_snapshot)
                    return engine.verify(claim)
            except (EvidenceDataError, ModelLoadError, EvidenceRetrievalError, NLIError, ValueError) as exc:
                LOGGER.exception("Claim verification failed; no verdict was produced.")
                st.error(f"Analysis could not be completed; no verdict was produced. {exc}")
            except Exception as exc:
                LOGGER.exception("Unexpected verification failure; no verdict was produced.")
                st.error(
                    "An unexpected error prevented analysis; no verdict was produced. "
                    f"Details: {exc}"
                )
    return None


def render_results(result: VerificationResult | None = None) -> None:
    """Render a sourced result, or honest placeholders when no analysis ran."""
    from src.report_generator import create_report

    st.divider()
    st.subheader("Verification results")
    st.caption("Every displayed result is tied to evidence retrieved from the configured local corpus.")
    if result is not None:
        report = create_report(result)
        st.subheader(report.verdict)
        st.write(report.explanation)
        st.caption(f"Claim: {report.claim}")
        st.markdown("#### Retrieved evidence by claim")
        if report.subclaims:
            for subclaim in report.subclaims:
                with st.expander(f"{subclaim.claim} — {subclaim.verdict}", expanded=True):
                    st.caption(subclaim.explanation)
                    for record in subclaim.evidence:
                        _render_evidence_record(record)
        else:
            for record in report.evidence:
                _render_evidence_record(record)
        return

    st.caption("No analysis result is available until a configured corpus and models can be run.")
    result_cols = st.columns(3, gap="medium")
    cards = (
        ("Verdict", "Not available yet", "No analysis has been run for this session."),
        ("Evidence", "None retrieved", "This dashboard does not generate or assume supporting material."),
        ("Sources", "None available", "Sources will appear only when retrieved and traceable."),
    )
    for col, (label, value, help_text) in zip(result_cols, cards, strict=True):
        with col:
            with st.container(border=True):
                st.caption(label)
                st.metric(label, value, help=help_text, label_visibility="collapsed")
    st.markdown("#### Evidence and citations")
    with st.container(border=True):
        st.info("No evidence or source citations are displayed because no retrieval has taken place.")


def _render_evidence_record(record: EvidenceReportItem) -> None:
    """Render one passage with its original source and safe source link."""
    from src.report_generator import is_safe_source_url

    with st.container(border=True):
        st.markdown(f"**NLI relation:** {record.relation.title()}")
        st.write(record.text)
        st.caption(f"Source: {record.source}")
        if is_safe_source_url(record.url):
            st.link_button("Open source", record.url)
        for key, value in record.metadata.items():
            st.caption(f"{key}: {value}")


def render_methodology() -> None:
    """Explain the planned method and current limitations."""
    st.divider()
    st.subheader("Methodology and limitations")
    st.write(
        "The planned workflow preprocesses a user claim, extracts checkable statements, creates "
        "embeddings, retrieves candidate evidence, classifies evidence as entailment, contradiction, "
        "or neutral, then aggregates findings and generates a sourced report."
    )
    st.caption(
        "Initial safeguards (configurable, not scientifically validated): cosine similarity ≥ 0.35, "
        "NLI top probability ≥ 0.60, and top-two prediction margin ≥ 0.15."
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Evidence standard**")
            st.write(
                "A verdict must be supported by retrieved evidence. If evidence is missing or "
                "inconclusive, the system should return insufficient evidence."
            )
    with right:
        with st.container(border=True):
            st.markdown("**Current limitation**")
            st.write(
                "The pipeline requires a local, properly sourced evidence corpus and access to the "
                "configured open-source models. NLI classifications can be wrong and are not a "
                "substitute for reviewing the cited source material."
            )


def main() -> None:
    """Build and run the dashboard."""
    configure_page()
    render_header()
    section = st.radio(
        "Application section",
        options=("Dashboard", "Evaluation"),
        horizontal=True,
        label_visibility="collapsed",
        key="application_section",
    )
    if section == "Evaluation":
        render_evaluation_page()
    else:
        result = render_claim_input()
        render_results(result)
        render_methodology()


if __name__ == "__main__":
    main()
