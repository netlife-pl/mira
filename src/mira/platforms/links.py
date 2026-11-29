"""Pagination ``Link`` header parsing shared by platform callers."""

from __future__ import annotations

import re
from collections.abc import Iterator

import httpx

_LINK_PART = re.compile(r"\s*<([^<>]+)>\s*;\s*(.*?)\s*")


def _split_unquoted(text: str, delimiter: str, *, strict: bool = False) -> Iterator[str]:
    """Split on ``delimiter`` outside angle-bracket URIs and quoted strings."""
    part: list[str] = []
    in_angle = False
    in_quote = False
    escaped = False
    for char in text:
        if escaped:
            part.append(char)
            escaped = False
            continue
        if in_quote and char == "\\":
            part.append(char)
            escaped = True
            continue
        if char == '"':
            in_quote = not in_quote
            part.append(char)
            continue
        if not in_quote:
            if char == "<":
                in_angle = True
            elif char == ">":
                in_angle = False
            elif char == delimiter and not in_angle:
                yield "".join(part)
                part = []
                continue
        part.append(char)
    if strict and (in_angle or in_quote or escaped):
        raise ValueError("Unterminated pagination link")
    yield "".join(part)


def _relation_values(params: str, *, strict: bool = False) -> list[str]:
    """Return every ``rel`` token from a Link parameter list."""
    values: list[str] = []
    for param in _split_unquoted(params, ";", strict=strict):
        key, separator, value = param.partition("=")
        if strict and (not separator or not key.strip()):
            raise ValueError("Invalid pagination link parameter")
        if not separator or key.strip().lower() != "rel":
            continue
        value = value.strip()
        if strict and value.startswith('"') and not (
            len(value) >= 2 and value.endswith('"')
        ):
            raise ValueError("Invalid pagination link parameter")
        if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        values.extend(value.split())
    return values


def parse_next_link(link_header: str, *, strict: bool = False) -> str | None:
    """Extract the ``rel="next"`` URL from a ``Link`` header.

    Additional link parameters are ignored. A header that contains no link
    target at all is rejected; unrelated malformed parts are skipped so one
    odd parameter cannot silently truncate a paginated listing. ``strict``
    mode rejects every malformed member, preserving the fail-closed behavior
    repository-tree indexing needs.
    """
    if not link_header:
        return None
    next_url: str | None = None
    parsed_any = False
    for part in _split_unquoted(link_header, ",", strict=strict):
        match = _LINK_PART.fullmatch(part)
        if not match:
            if strict:
                raise ValueError("Invalid pagination link")
            continue
        parsed_any = True
        if "next" in _relation_values(match.group(2), strict=strict):
            if next_url is not None:
                raise ValueError("Multiple pagination next links")
            next_url = match.group(1)
    if not parsed_any:
        raise ValueError("Invalid pagination link")
    return next_url


def same_origin_next_link(
    current_url: str, link_header: str, *, strict: bool = False
) -> str | None:
    """Like :func:`parse_next_link`, but refuse cross-origin redirect targets.

    Pagination URLs come from an untrusted upstream response while the request
    carries credentials, so following them off-site would leak the token.
    """
    next_url = parse_next_link(link_header, strict=strict)
    if next_url is None:
        return None
    try:
        current = httpx.URL(current_url)
        target = httpx.URL(next_url)
    except httpx.InvalidURL as exc:
        raise ValueError("Invalid pagination link") from exc
    if target.userinfo or (target.scheme, target.host, target.port) != (
        current.scheme,
        current.host,
        current.port,
    ):
        raise ValueError("Pagination link leaves the API origin")
    return next_url
