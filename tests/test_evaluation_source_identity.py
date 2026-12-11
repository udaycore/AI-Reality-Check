"""Synthetic unit tests for canonical source URL leakage identities."""

from __future__ import annotations

import pytest

from evaluation.source_identity import (
    SOURCE_IDENTITY_POLICY_VERSION,
    SourceIdentityError,
    canonical_source_url,
)


def test_policy_version_is_explicitly_bumped() -> None:
    assert SOURCE_IDENTITY_POLICY_VERSION == "source-url-v2"


def test_scheme_and_hostname_case_are_normalized() -> None:
    assert canonical_source_url("HTTPS://ExAmPlE.Org/Path") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/Path"
    )


def test_http_and_https_versions_share_identity() -> None:
    assert canonical_source_url("http://Example.org:80/a") == canonical_source_url(
        "https://example.org:443/a"
    )


def test_default_ports_are_removed_and_non_default_ports_preserved() -> None:
    assert canonical_source_url("http://example.org:80/a") == canonical_source_url(
        "http://example.org/a"
    )
    assert canonical_source_url("https://example.org:443/a") == canonical_source_url(
        "https://example.org/a"
    )
    assert canonical_source_url("https://example.org:8443/a") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org:8443/a"
    )
    assert canonical_source_url("http://example.org:443/a") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org:443/a"
    )
    assert canonical_source_url("https://example.org:80/a") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org:80/a"
    )


@pytest.mark.parametrize(
    "host",
    [
        "0x7f000001",  # hexadecimal, single-part IPv4
        "0x7f.1",  # hexadecimal and shortened mixed form
        "0177.0.0.1",  # octal and shortened forms
        "127.1",  # shortened decimal form
        "0x7f.00.1",  # mixed hexadecimal and octal form
        "192.168.001.1",  # ambiguous zero-prefixed decimal components
    ],
)
def test_legacy_numeric_ipv4_forms_are_rejected(host: str) -> None:
    with pytest.raises(SourceIdentityError, match="IPv4"):
        canonical_source_url(f"https://{host}/path")


def test_ipv4_and_ipv6_are_canonicalized() -> None:
    assert canonical_source_url("http://192.0.2.1/a") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://192.0.2.1/a"
    )
    assert canonical_source_url("http://[2001:0DB8:0000:0000:0000:0000:0000:0001]/a") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://[2001:db8::1]/a"
    )


def test_idn_hostname_is_normalized_to_ascii() -> None:
    source = "https://b" + chr(252) + "cher.example/path"
    assert canonical_source_url(source) == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://xn--bcher-kva.example/path"
    )


def test_modern_idna_profile_does_not_conflate_sharp_s_with_ss() -> None:
    sharp_s = "https://fa" + chr(223) + ".de/path"
    sharp_s_key = canonical_source_url(sharp_s)
    ss_key = canonical_source_url("https://fass.de/path")

    assert sharp_s_key == f"{SOURCE_IDENTITY_POLICY_VERSION}://xn--fa-hia.de/path"
    assert sharp_s_key != ss_key


def test_terminal_hostname_dot_is_removed() -> None:
    assert canonical_source_url("https://example.org./a") == canonical_source_url(
        "https://example.org/a"
    )


def test_fragment_is_removed_from_identity() -> None:
    assert canonical_source_url("https://example.org/a#section-1") == canonical_source_url(
        "https://example.org/a#section-2"
    )


def test_empty_query_marker_is_distinct_from_absent_query() -> None:
    without_query = canonical_source_url("https://example.org/path")
    empty_query = canonical_source_url("https://example.org/path?")
    nonempty_query = canonical_source_url("https://example.org/path?x=1")

    assert empty_query == f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/path?"
    assert without_query != empty_query
    assert nonempty_query != empty_query
    assert nonempty_query.endswith("?x=1")


def test_empty_query_marker_is_preserved_before_fragment() -> None:
    assert canonical_source_url("https://example.org/path?#section") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/path?"
    )
    assert canonical_source_url("https://example.org/path#?section") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/path"
    )


def test_tracking_only_query_removal_keeps_existing_behavior() -> None:
    assert canonical_source_url("https://example.org/path?utm_source=mail") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/path"
    )


def test_documented_tracking_parameters_are_removed() -> None:
    original = "https://example.org/a?x=1&utm_source=newsletter&GCLID=abc&fbclid=def"
    assert canonical_source_url(original) == canonical_source_url("https://example.org/a?x=1")


def test_only_allowlisted_tracking_parameters_are_removed() -> None:
    assert canonical_source_url("https://example.org/a?ref=mail&campaign=summer") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a?ref=mail&campaign=summer"
    )


def test_unknown_query_parameters_and_values_are_preserved() -> None:
    assert canonical_source_url("https://example.org/a?q=one%2Ftwo&empty=") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a?q=one%2Ftwo&empty="
    )


def test_query_parameter_order_is_preserved() -> None:
    first = canonical_source_url("https://example.org/a?x=1&y=2")
    second = canonical_source_url("https://example.org/a?y=2&x=1")
    assert first != second


def test_duplicate_query_parameters_and_their_order_are_preserved() -> None:
    source = "https://example.org/a?x=1&x=2&ref=a&ref=b"
    assert canonical_source_url(source) == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a?x=1&x=2&ref=a&ref=b"
    )
    assert canonical_source_url("https://example.org/a?x=2&x=1&ref=a&ref=b") != (
        canonical_source_url(source)
    )


def test_tracking_removal_preserves_unrelated_and_duplicate_parameters() -> None:
    source = "https://example.org/a?utm_source=a&utm_source=b&not_utm_source=c&ref=1&ref=2"
    assert canonical_source_url(source) == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a?not_utm_source=c&ref=1&ref=2"
    )


def test_path_case_is_preserved() -> None:
    assert canonical_source_url("https://example.org/Article") != canonical_source_url(
        "https://example.org/article"
    )


@pytest.mark.parametrize(
    ("source", "expected_path"),
    [
        ("https://example.org/a/./b", "/a/b"),
        ("https://example.org/a/c/../b", "/a/b"),
        ("https://example.org/a/%2e%2e/b", "/b"),
        ("https://example.org/a//b", "/a//b"),
    ],
)
def test_dot_segments_are_normalized_without_collapsing_other_path_structure(
    source: str, expected_path: str
) -> None:
    assert canonical_source_url(source) == f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org{expected_path}"


def test_percent_encoding_decodes_only_unreserved_characters() -> None:
    assert canonical_source_url("https://example.org/%7Euser") == canonical_source_url(
        "https://example.org/~user"
    )
    assert canonical_source_url("https://example.org/a%2Fb") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a%2Fb"
    )
    assert canonical_source_url("https://example.org/a%2fb") == canonical_source_url(
        "https://example.org/a%2Fb"
    )
    assert canonical_source_url("https://example.org/a%2Fb") != canonical_source_url(
        "https://example.org/a/b"
    )


@pytest.mark.parametrize("escape", ["%7C", "%5E", "%7B", "%7D"])
def test_encoded_forms_of_rejected_raw_characters_remain_valid(escape: str) -> None:
    assert canonical_source_url(f"https://example.org/a{escape}b") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/a{escape}b"
    )
    assert canonical_source_url(f"https://example.org/?q=a{escape}b") == (
        f"{SOURCE_IDENTITY_POLICY_VERSION}://example.org/?q=a{escape}b"
    )


@pytest.mark.parametrize(
    "source",
    [
        "http://user:pass@example.org/a",
        "http://user@example.org/a",
        "http://example.org%40evil.test/a",
    ],
)
def test_credentials_and_ambiguous_host_encoding_are_rejected(source: str) -> None:
    with pytest.raises(SourceIdentityError):
        canonical_source_url(source)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "example.org/path",
        "http:example.org/path",
        "http:///path",
        "http://",
        "http://example..org/path",
        "http://-example.org/path",
        "http://example-.org/path",
        "http://example.org:80:90/path",
        "http://[2001:db8::1/path",
        "http://2001:db8::1/path",
        "http://[not-ipv6]/path",
        "http://127.0.0.999/path",
        "http://example.org/%GG",
        "http://example.org/%",
        "http://example.org\\private",
        "https://example.org/a|b",
        "https://example.org/a^b",
        "https://example.org/a{b}",
        "https://example.org/a}b",
        "https://example.org/?q=a|b",
        "https://example.org/?q=a^b",
        "https://example.org/?q=a{b}",
        "https://example.org/?q=a}b",
    ],
)
def test_malformed_urls_and_authorities_are_rejected(source: str) -> None:
    with pytest.raises(SourceIdentityError):
        canonical_source_url(source)


def test_www_and_non_www_are_not_assumed_to_be_aliases() -> None:
    assert canonical_source_url("https://www.example.org/a") != canonical_source_url(
        "https://example.org/a"
    )


@pytest.mark.parametrize("source", ["http://example.org:65536/", "http://example.org:-1/", "http://example.org:/"])
def test_invalid_ports_are_rejected(source: str) -> None:
    with pytest.raises(SourceIdentityError):
        canonical_source_url(source)


@pytest.mark.parametrize("source", ["ftp://example.org/a", "file:///tmp/a", "javascript:alert(1)"])
def test_unsupported_schemes_are_rejected(source: str) -> None:
    with pytest.raises(SourceIdentityError):
        canonical_source_url(source)


@pytest.mark.parametrize(
    "source",
    [
        "https://example.org/a\nb",
        " https://example.org/a",
        "https://example.org/a\x7f",
        "https://example.org/a%0A",
        "https://example.org/a%7F",
    ],
)
def test_control_characters_and_whitespace_are_rejected(source: str) -> None:
    with pytest.raises(SourceIdentityError):
        canonical_source_url(source)


def test_output_is_deterministic_and_original_url_is_unchanged() -> None:
    original = "HTTPS://Example.org:443/A/%7E?q=1&utm_campaign=test#fragment"
    original_copy = original[:]
    first = canonical_source_url(original)
    second = canonical_source_url(original)

    assert first == second
    assert original == original_copy
    assert original == "HTTPS://Example.org:443/A/%7E?q=1&utm_campaign=test#fragment"
