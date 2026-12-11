"""Versioned, offline URL normalization for conservative source-leakage checks.

Original citations must remain unchanged in dataset records. This module only
creates a comparison key; it never fetches a URL or asserts that two URLs serve
identical content.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from urllib.parse import urlsplit

import idna

SOURCE_IDENTITY_POLICY_VERSION = "source-url-v2"
_HEX = frozenset("0123456789abcdefABCDEF")
_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)
_HOST_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$", re.ASCII)
_URI_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)
_URI_SUB_DELIMS = frozenset("!$&'()*+,;=")


class SourceIdentityError(ValueError):
    """Raised when a URL cannot safely produce a canonical source identity."""


def _normalize_percent_encoding(value: str, *, field: str) -> str:
    """Decode percent-encoded unreserved ASCII; leave reserved escapes unchanged."""
    output: list[str] = []
    index = 0
    while index < len(value):
        character = value[index]
        if character != "%":
            output.append(character)
            index += 1
            continue
        if (
            index + 2 >= len(value)
            or value[index + 1] not in _HEX
            or value[index + 2] not in _HEX
        ):
            raise SourceIdentityError(f"URL {field} contains a malformed percent escape.")
        encoded = value[index + 1 : index + 3]
        encoded_byte = int(encoded, 16)
        if encoded_byte < 32 or encoded_byte == 127:
            raise SourceIdentityError(f"URL {field} contains a percent-encoded control byte.")
        decoded = chr(encoded_byte)
        if decoded in _UNRESERVED:
            output.append(decoded)
        else:
            # Percent-escape hex digits are case-insensitive. Uppercasing them
            # gives reserved escapes one stable spelling without decoding them.
            output.append("%" + encoded.upper())
        index += 3
    return "".join(output)


def _remove_dot_segments(path: str) -> str:
    """Apply RFC 3986 dot-segment removal while preserving other path structure."""
    remaining = path
    output = ""
    while remaining:
        if remaining.startswith("../"):
            remaining = remaining[3:]
        elif remaining.startswith("./"):
            remaining = remaining[2:]
        elif remaining.startswith("/./"):
            remaining = remaining[2:]
        elif remaining == "/.":
            remaining = "/"
        elif remaining.startswith("/../"):
            remaining = remaining[3:]
            output = output.rsplit("/", 1)[0] if "/" in output else ""
        elif remaining == "/..":
            remaining = "/"
            output = output.rsplit("/", 1)[0] if "/" in output else ""
        elif remaining in {".", ".."}:
            remaining = ""
        else:
            if remaining.startswith("/"):
                next_slash = remaining.find("/", 1)
            else:
                next_slash = remaining.find("/")
            if next_slash == -1:
                output += remaining
                remaining = ""
            else:
                output += remaining[:next_slash]
                remaining = remaining[next_slash:]
    return output


def _tracking_parameter(name: str) -> bool:
    normalized = _normalize_percent_encoding(name, field="query parameter")
    lowered = normalized.casefold()
    return lowered.startswith("utm_") or lowered in {
        "gclid",
        "fbclid",
        "dclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "igshid",
        "mc_cid",
        "mc_eid",
    }


def _normalize_query(query: str) -> str:
    if not query:
        return ""
    retained: list[str] = []
    for component in query.split("&"):
        name = component.partition("=")[0]
        if _tracking_parameter(name):
            continue
        retained.append(_normalize_percent_encoding(component, field="query"))
    return "&".join(retained)


def _normalize_port(raw_port: str | None, *, scheme: str) -> int | None:
    if raw_port is None:
        return None
    if not raw_port or not raw_port.isascii() or not raw_port.isdecimal():
        raise SourceIdentityError("URL authority contains an invalid port.")
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise SourceIdentityError("URL authority contains an invalid port.") from exc
    if not 0 <= port <= 65535:
        raise SourceIdentityError("URL port must be in the range 0 through 65535.")
    default_port = 80 if scheme == "http" else 443
    return None if port == default_port else port


def _parse_legacy_ipv4_number(component: str) -> int | None:
    """Parse the numeric component forms used by WHATWG's IPv4 host parser."""
    radix = 10
    digits = component
    if component[:2].lower() == "0x":
        radix = 16
        digits = component[2:]
        if not digits:
            return 0
    elif len(component) > 1 and component.startswith("0"):
        radix = 8
        digits = component[1:]
        if not digits:
            return 0
    try:
        return int(digits, radix)
    except ValueError:
        return None


def _normalize_hostname(host: str) -> str:
    if not host or "%" in host or any(character.isspace() for character in host):
        raise SourceIdentityError("URL must contain a valid hostname.")
    hostname = host[:-1] if host.endswith(".") else host
    if not hostname or hostname.endswith("."):
        raise SourceIdentityError("URL hostname contains an empty label.")

    try:
        return ipaddress.IPv4Address(hostname).compressed
    except ipaddress.AddressValueError:
        components = hostname.split(".")
        numeric_components = [_parse_legacy_ipv4_number(part) for part in components]
        if re.fullmatch(r"[0-9.]+", hostname, flags=re.ASCII) or all(
            value is not None for value in numeric_components
        ):
            raise SourceIdentityError("URL contains an ambiguous or invalid IPv4 address.")

    try:
        # UTS #46 non-transitional processing with STD3 rules uses modern
        # IDNA2008-compatible behavior; notably, ß is not mapped to "ss".
        ascii_hostname = idna.encode(
            hostname,
            uts46=True,
            transitional=False,
            std3_rules=True,
        ).decode("ascii").lower()
    except (idna.IDNAError, UnicodeError, ValueError) as exc:
        raise SourceIdentityError("URL hostname is not a valid IDN hostname.") from exc
    if len(ascii_hostname) > 253:
        raise SourceIdentityError("URL hostname exceeds the DNS length limit.")
    labels = ascii_hostname.split(".")
    if any(not label or len(label) > 63 or not _HOST_LABEL.fullmatch(label) for label in labels):
        raise SourceIdentityError("URL hostname contains an invalid DNS label.")
    return ascii_hostname


def _validate_uri_component(value: str, *, component: str, allow_question: bool = False) -> None:
    """Reject characters outside the selected RFC 3986 URI component syntax.

    Raw non-ASCII characters are not accepted in path/query/fragment components;
    callers must percent-encode them. Internationalized hostnames are handled
    separately by the IDNA hostname normalizer.
    """
    allowed = _URI_UNRESERVED | _URI_SUB_DELIMS | frozenset(":@/")
    if allow_question:
        allowed = allowed | frozenset("?")
    index = 0
    while index < len(value):
        character = value[index]
        if character == "%":
            # The whole URL was already checked for escape syntax and controls.
            index += 3
            continue
        if character not in allowed:
            raise SourceIdentityError(
                f"URL {component} contains a character not allowed by RFC 3986 URI syntax."
            )
        index += 1


def _authority_identity(authority: str, *, scheme: str) -> str:
    if not authority or "@" in authority:
        raise SourceIdentityError("URL authority must not be empty or contain user-info.")

    if authority.startswith("["):
        closing = authority.find("]")
        if closing < 0 or "]" in authority[closing + 1 :] or "[" in authority[1:]:
            raise SourceIdentityError("URL contains a malformed IP-literal authority.")
        raw_address = authority[1:closing]
        suffix = authority[closing + 1 :]
        if suffix and (not suffix.startswith(":") or len(suffix) == 1):
            raise SourceIdentityError("URL contains malformed text after its IPv6 address.")
        raw_port = suffix[1:] if suffix else None
        if "%" in raw_address:
            raise SourceIdentityError("Scoped IPv6 addresses are not accepted in source URLs.")
        try:
            host = f"[{ipaddress.IPv6Address(raw_address).compressed.lower()}]"
        except ipaddress.AddressValueError as exc:
            raise SourceIdentityError("URL contains an invalid IPv6 address.") from exc
    else:
        if "[" in authority or "]" in authority or authority.count(":") > 1:
            raise SourceIdentityError("IPv6 addresses must use bracketed URL syntax.")
        if ":" in authority:
            raw_host, raw_port = authority.rsplit(":", 1)
            if not raw_port:
                raise SourceIdentityError("URL authority contains an empty port.")
        else:
            raw_host, raw_port = authority, None
        host = _normalize_hostname(raw_host)

    port = _normalize_port(raw_port, scheme=scheme)
    return f"{host}:{port}" if port is not None else host


def canonical_source_url(url: str) -> str:
    """Return a deterministic, scheme-neutral source identity key.

    Policy ``source-url-v2`` lowercases and IDNA-normalizes hosts, removes a
    terminal hostname dot and default ports, canonicalizes IPv4/IPv6, removes
    path dot segments and fragments, and decodes percent escapes only for
    unreserved characters. It removes the documented tracking parameters
    ``utm_*``, ``gclid``, ``fbclid``, ``dclid``, ``gbraid``, ``wbraid``,
    ``msclkid``, ``igshid``, ``mc_cid``, and ``mc_eid``. Unknown query
    parameters, their values, and their order are preserved. Path case is
    preserved. HTTP and HTTPS share an identity key; ``www`` aliases are not
    inferred. Original URLs must remain untouched in source records.

    Hostnames use UTS #46 non-transitional processing with STD3 rules and
    IDNA2008-compatible output. Raw path, query, and fragment text follows
    RFC 3986 URI character syntax; non-ASCII component text must be
    percent-encoded. Reserved percent escapes remain encoded with uppercase
    hexadecimal digits. This policy version differs from ``source-url-v1``;
    keys from the two versions must not be compared as if they were identical.

    No network request or redirect lookup is performed. The returned key is a
    syntactic comparison aid, not proof that two URLs serve the same content.
    """
    if not isinstance(url, str) or not url:
        raise SourceIdentityError("URL must be a non-empty string.")
    if any(character.isspace() or unicodedata.category(character) == "Cc" for character in url):
        raise SourceIdentityError("URL must not contain whitespace or control characters.")
    if "\\" in url:
        raise SourceIdentityError("URL must use forward slashes and valid URL syntax.")
    # Reject malformed percent escapes even in parts omitted from the identity,
    # so malformed source citations do not silently acquire a valid-looking key.
    _normalize_percent_encoding(url, field="URL")

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise SourceIdentityError(f"URL is malformed: {exc}") from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SourceIdentityError("Only absolute HTTP and HTTPS URLs are accepted.")
    if not parsed.netloc:
        raise SourceIdentityError("URL must be absolute and include a hostname.")

    authority = _authority_identity(parsed.netloc, scheme=scheme)
    _validate_uri_component(parsed.path, component="path")
    _validate_uri_component(parsed.query, component="query", allow_question=True)
    _validate_uri_component(parsed.fragment, component="fragment", allow_question=True)
    normalized_path = _normalize_percent_encoding(parsed.path, field="path")
    normalized_path = _remove_dot_segments(normalized_path or "/")
    if not normalized_path.startswith("/"):
        raise SourceIdentityError("URL path must be an absolute path after its authority.")
    query = _normalize_query(parsed.query)
    query_marker_present = "?" in url.split("#", maxsplit=1)[0]
    had_explicit_empty_query = query_marker_present and not parsed.query
    query_suffix = f"?{query}" if query else ("?" if had_explicit_empty_query else "")
    return f"{SOURCE_IDENTITY_POLICY_VERSION}://{authority}{normalized_path}" + (
        query_suffix
    )
