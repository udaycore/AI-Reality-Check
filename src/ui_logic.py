"""Small, testable helpers for the Streamlit interface."""

MAX_CLAIM_LENGTH = 2_000


def validate_claim(claim: object) -> str | None:
    """Return a user-facing validation error, or ``None`` for a valid claim."""
    if not isinstance(claim, str):
        return "Enter your claim as text."
    if not claim.strip():
        return "Enter a claim before requesting an analysis."
    if len(claim) > MAX_CLAIM_LENGTH:
        return f"Keep your claim to {MAX_CLAIM_LENGTH:,} characters or fewer."
    return None


def submission_message(claim: object) -> str:
    """Describe what happens to a submitted claim at the current project stage."""
    error = validate_claim(claim)
    if error:
        raise ValueError(error)
    return (
        "Your claim was received by the interface. The verification engine is not "
        "implemented yet, so no evidence was retrieved and no verdict was produced."
    )
