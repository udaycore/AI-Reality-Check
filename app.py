"""Streamlit dashboard for the AI Reality Check project."""

import streamlit as st

from src.ui_logic import MAX_CLAIM_LENGTH, submission_message, validate_claim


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


def render_claim_input() -> None:
    """Render claim entry and report receipt without implying verification."""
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
                st.info(submission_message(claim))
            except (TypeError, ValueError) as exc:
                st.error(f"The claim could not be accepted: {exc}")


def render_results() -> None:
    """Show honest placeholders for results and citations until the engine exists."""
    st.divider()
    st.subheader("Verification results")
    st.caption("Results will appear here after the evidence verification pipeline is implemented.")
    result_cols = st.columns(3, gap="medium")
    cards = (
        ("Verdict", "Not available yet", "The verification engine has not been implemented."),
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
        st.info(
            "No evidence cards or source citations are displayed because no retrieval has taken place. "
            "When implemented, each evidence item will retain its source and relationship to the claim."
        )


def render_methodology() -> None:
    """Explain the planned method and current limitations."""
    st.divider()
    st.subheader("Methodology and limitations")
    st.write(
        "The planned workflow preprocesses a user claim, extracts checkable statements, creates "
        "embeddings, retrieves candidate evidence, classifies evidence as entailment, contradiction, "
        "or neutral, then aggregates findings and generates a sourced report."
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
                "This milestone provides the interface only. Claim extraction, model inference, "
                "evidence retrieval, verdicts, and citations are not implemented."
            )


def main() -> None:
    """Build and run the dashboard."""
    configure_page()
    render_header()
    render_claim_input()
    render_results()
    render_methodology()


if __name__ == "__main__":
    main()
