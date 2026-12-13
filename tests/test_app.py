"""Streamlit AppTest coverage for the dashboard's user-visible behavior."""

import pytest
from streamlit.testing.v1 import AppTest

from src.config import VerificationSettings
from src.data_loader import EvidenceDataError, load_evidence_snapshot
from src.report_generator import is_safe_source_url
from src.ui_logic import MAX_CLAIM_LENGTH

APP_PATH = __file__.replace("test_app.py", "..\\app.py")


def run_app(claim: str | None = None, *, submit: bool = False) -> AppTest:
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()
    if claim is not None:
        app.text_area[0].input(claim)
    if submit:
        app.button[0].click()
    if claim is not None or submit:
        app.run()
    return app


def rendered_text(app: AppTest) -> str:
    """Collect text-backed AppTest elements for user-facing assertions."""
    parts: list[str] = []
    for element_type in (
        "title", "header", "subheader", "markdown", "caption", "text", "info", "error", "metric"
    ):
        parts.extend(str(element.value) for element in getattr(app, element_type))
    return "\n".join(parts)


@pytest.fixture
def clear_cached_verification_engine():
    from app import get_verification_engine

    get_verification_engine.clear()
    yield get_verification_engine
    get_verification_engine.clear()


def _verification_settings(evidence_path) -> VerificationSettings:
    return VerificationSettings(
        evidence_file=str(evidence_path.resolve()),
        embedding_model="synthetic-embedding-model",
        nli_model="synthetic-nli-model",
    )


def test_unchanged_corpus_content_reuses_cached_engine(
    tmp_path, monkeypatch, clear_cached_verification_engine
) -> None:
    from src.verification_engine import ClaimVerificationEngine

    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text('{"text":"First passage","source":"Source"}\n', encoding="utf-8")
    settings = _verification_settings(evidence_file)
    calls = []

    def fake_from_records(_cls, records, **_kwargs):
        calls.append(tuple(records))
        return object()

    monkeypatch.setattr(ClaimVerificationEngine, "from_records", classmethod(fake_from_records))
    snapshot = load_evidence_snapshot(evidence_file)
    engine_one = clear_cached_verification_engine(settings, snapshot)
    engine_two = clear_cached_verification_engine(settings, load_evidence_snapshot(evidence_file))

    assert engine_two is engine_one
    assert len(calls) == 1


def test_same_path_corpus_replacement_invalidates_cached_engine(
    tmp_path, monkeypatch, clear_cached_verification_engine
) -> None:
    from src.verification_engine import ClaimVerificationEngine

    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text('{"text":"First passage","source":"Source"}\n', encoding="utf-8")
    settings = _verification_settings(evidence_file)
    calls = []

    def fake_from_records(_cls, records, **_kwargs):
        calls.append(records[0].text)
        return object()

    monkeypatch.setattr(ClaimVerificationEngine, "from_records", classmethod(fake_from_records))
    first_snapshot = load_evidence_snapshot(evidence_file)
    first_engine = clear_cached_verification_engine(settings, first_snapshot)
    evidence_file.write_text('{"text":"Replacement passage","source":"Source"}\n', encoding="utf-8")
    replacement_snapshot = load_evidence_snapshot(evidence_file)
    replacement_engine = clear_cached_verification_engine(settings, replacement_snapshot)

    assert replacement_engine is not first_engine
    assert calls == ["First passage", "Replacement passage"]


def test_malformed_same_path_replacement_raises_instead_of_reusing_old_engine(
    tmp_path, monkeypatch, clear_cached_verification_engine
) -> None:
    from src.verification_engine import ClaimVerificationEngine

    evidence_file = tmp_path / "evidence.jsonl"
    evidence_file.write_text('{"text":"First passage","source":"Source"}\n', encoding="utf-8")
    settings = _verification_settings(evidence_file)
    calls = []

    def fake_from_records(_cls, records, **_kwargs):
        calls.append(records)
        return object()

    monkeypatch.setattr(ClaimVerificationEngine, "from_records", classmethod(fake_from_records))
    first_engine = clear_cached_verification_engine(settings, load_evidence_snapshot(evidence_file))
    evidence_file.write_text('{malformed json}\n', encoding="utf-8")

    with pytest.raises(EvidenceDataError, match="line 1: invalid JSON"):
        clear_cached_verification_engine(settings, load_evidence_snapshot(evidence_file))

    assert len(calls) == 1
    assert first_engine is not None


@pytest.mark.parametrize("mutation", ["replace", "modify"])
def test_captured_snapshot_indexes_exact_bytes_after_original_path_changes(
    tmp_path, monkeypatch, clear_cached_verification_engine, mutation
) -> None:
    import hashlib
    import numpy as np

    from src.verification_engine import ClaimVerificationEngine
    import src.verification_engine as verification_engine_module

    evidence_file = tmp_path / "evidence.jsonl"
    original_bytes = b'{"text":"Captured passage","source":"Source"}\n'
    evidence_file.write_bytes(original_bytes)
    snapshot = load_evidence_snapshot(evidence_file)
    settings = _verification_settings(evidence_file)

    class FakeEncoder:
        def __init__(self, *_args, **_kwargs):
            pass

        def encode(self, texts):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    class FakeClassifier:
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(verification_engine_module, "SentenceTransformerEncoder", FakeEncoder)
    monkeypatch.setattr(verification_engine_module, "HuggingFaceNLIClassifier", FakeClassifier)

    if mutation == "replace":
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_text('{"text":"Different corpus","source":"Source"}\n', encoding="utf-8")
        replacement.replace(evidence_file)
    else:
        evidence_file.write_text('{"text":"Modified in place","source":"Source"}\n', encoding="utf-8")

    engine = clear_cached_verification_engine(settings, snapshot)

    assert isinstance(engine, ClaimVerificationEngine)
    assert [record.text for record in engine.evidence] == ["Captured passage"]
    assert engine.retriever.is_ready
    assert snapshot.sha256 == hashlib.sha256(original_bytes).hexdigest()


def test_initial_dashboard_renders_with_transparent_placeholders() -> None:
    app = run_app()
    text = rendered_text(app)

    assert not app.exception
    assert "AI REALITY CHECK" in text
    assert "Submit a claim" in text
    assert "Verification results" in text
    assert "Not available yet" in text
    assert "None retrieved" in text
    assert "None available" in text


def test_evaluation_navigation_does_not_initialize_verification_engine(monkeypatch) -> None:
    from src.verification_engine import ClaimVerificationEngine

    def fail_if_initialized(*_args, **_kwargs):
        raise AssertionError("Evaluation navigation must not initialize verification.")

    monkeypatch.setattr(ClaimVerificationEngine, "from_file", fail_if_initialized)
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()
    app.radio[0].set_value("Evaluation")
    app.run()
    text = rendered_text(app)

    assert not app.exception
    assert "Evaluation" in text
    assert "does not load models or run claim verification" in text


def test_averitec_evaluation_navigation_explains_official_partitions_and_scope() -> None:
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()
    app.radio[0].set_value("Evaluation")
    app.run()
    text = rendered_text(app)

    assert not app.exception
    assert "Upload both official AVeriTeC partitions" in text
    assert "dev is reported as validation" in text.lower()
    assert "does not load models or run claim verification" in text


def test_navigation_back_to_dashboard_restores_claim_ui_without_engine_init(monkeypatch) -> None:
    from src.verification_engine import ClaimVerificationEngine

    def fail_if_initialized(*_args, **_kwargs):
        raise AssertionError("Navigation must not initialize the verification engine.")

    monkeypatch.setattr(ClaimVerificationEngine, "from_file", fail_if_initialized)
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()

    assert app.radio[0].value == "Dashboard"
    assert len(app.text_area) == 1
    app.radio[0].set_value("Evaluation")
    app.run()
    assert not app.exception
    assert app.radio[0].value == "Evaluation"
    assert len(app.text_area) == 0

    app.radio[0].set_value("Dashboard")
    app.run()
    text = rendered_text(app)

    assert not app.exception
    assert app.radio[0].value == "Dashboard"
    assert len(app.text_area) == 1
    assert app.text_area[0].label == "Claim"
    assert "Submit a claim" in text
    assert "Verification results" in text
    assert "Not available yet" in text
    assert "None retrieved" in text
    assert "None available" in text


def test_empty_claim_submission_shows_validation_error() -> None:
    app = run_app("", submit=True)

    assert not app.exception
    assert any("Enter a claim" in element.value for element in app.error)


def test_whitespace_only_claim_submission_shows_validation_error() -> None:
    app = run_app(" \t ", submit=True)

    assert not app.exception
    assert any("Enter a claim" in element.value for element in app.error)


def test_valid_claim_submission_without_corpus_explains_no_analysis_was_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AI_RC_EVIDENCE_FILE", str(tmp_path / "not-configured.jsonl"))
    app = run_app("AI systems can make mistakes.", submit=True)
    messages = [element.value for element in app.info]

    assert not app.exception
    assert any("no analysis was performed" in message for message in messages)
    assert any("No verdict was produced" in message for message in messages)


def test_overly_long_claim_submission_shows_friendly_error() -> None:
    app = run_app("x" * (MAX_CLAIM_LENGTH + 1), submit=True)

    assert not app.exception
    assert any("characters or fewer" in element.value for element in app.error)


def test_dashboard_does_not_display_fabricated_verdict_or_evidence() -> None:
    app = run_app("A claim that has not been checked.", submit=True)
    text = rendered_text(app).lower()

    assert not app.exception
    assert "no verdict was produced" in text
    assert "none retrieved" in text
    assert "none available" in text
    assert "verified true" not in text
    assert "verified false" not in text
    assert "confidence score" not in text


def test_render_results_displays_actual_claim_evidence_and_source() -> None:
    script = """
from app import render_results
from src.data_loader import Evidence
from src.evidence_retrieval import EvidenceHit
from src.nli_classifier import NLIResult
from src.verdict_engine import ClassifiedEvidence, SubclaimResult, Verdict, VerificationResult
item = ClassifiedEvidence(
    EvidenceHit(Evidence('doc-1', 'Retrieved passage text.', 'Verified publisher', 'https://source.example/page'), 0.9),
    NLIResult('entailment', 0.9, 0.05, 0.05),
    'Specific subclaim.',
)
subclaim = SubclaimResult(
    'Specific subclaim.', Verdict.SUPPORTED, 'Evidence entails this statement.', (item,)
)
render_results(VerificationResult(
    'Specific subclaim.', Verdict.SUPPORTED, (item,), 'Evidence supports the claim.', (subclaim,)
))
"""
    app = AppTest.from_string(script, default_timeout=10).run()
    text = rendered_text(app)

    assert not app.exception
    assert "Supported by retrieved evidence" in text
    assert "Specific subclaim." in text
    assert "Retrieved passage text." in text
    assert "Verified publisher" in text


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://publisher.example/article", True),
        ("http://publisher.example/article", True),
        ("https://user@publisher.example/article", False),
        ("https://:password@publisher.example/article", False),
        ("https://user:password@publisher.example/article", False),
        ("http://user@publisher.example/article", False),
        ("http://:password@publisher.example/article", False),
        ("http://user:password@publisher.example/article", False),
        ("javascript:alert(1)", False),
        ("data:text/html,<h1>unsafe</h1>", False),
        ("file:///etc/passwd", False),
        ("//publisher.example/article", False),
        ("https:///missing-host", False),
        (None, False),
    ],
)
def test_source_url_scheme_filter(url, expected) -> None:
    assert is_safe_source_url(url) is expected
