"""Streamlit AppTest coverage for the dashboard's user-visible behavior."""

from streamlit.testing.v1 import AppTest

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


def test_empty_claim_submission_shows_validation_error() -> None:
    app = run_app("", submit=True)

    assert not app.exception
    assert any("Enter a claim" in element.value for element in app.error)


def test_whitespace_only_claim_submission_shows_validation_error() -> None:
    app = run_app(" \t ", submit=True)

    assert not app.exception
    assert any("Enter a claim" in element.value for element in app.error)


def test_valid_claim_submission_explains_engine_is_unavailable() -> None:
    app = run_app("AI systems can make mistakes.", submit=True)
    messages = [element.value for element in app.info]

    assert not app.exception
    assert any("not implemented yet" in message for message in messages)
    assert any("no evidence was retrieved" in message for message in messages)
    assert any("no verdict was produced" in message for message in messages)


def test_overly_long_claim_submission_shows_friendly_error() -> None:
    app = run_app("x" * (MAX_CLAIM_LENGTH + 1), submit=True)

    assert not app.exception
    assert any("characters or fewer" in element.value for element in app.error)


def test_dashboard_does_not_display_fabricated_verdict_or_evidence() -> None:
    app = run_app("A claim that has not been checked.", submit=True)
    text = rendered_text(app).lower()

    assert not app.exception
    assert "no verdict was produced" in text
    assert "no evidence was retrieved" in text
    assert "verified true" not in text
    assert "verified false" not in text
    assert "confidence score" not in text
