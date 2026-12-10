"""Redact secrets before anything is printed, logged or written to disk.

Used for every config dump (MLflow ``config.json``, trial records), every printed
tracking URI and every JSON record the CLI prints (audit R5).

* :func:`redact_uri` masks the userinfo in ``scheme://user:password@host`` and
  masks credential-looking query parameters (``token``, ``password``, ``sig`` ...).
* :func:`redact` walks dicts and lists: values under secret-looking keys become
  ``"***"``, and every string that looks like a URI goes through :func:`redact_uri`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

MASK = "***"

# Keys whose values are always secret, wherever they appear in a dump.
_SECRET_KEY = re.compile(
    r"(secret|password|passwd|token|api[_-]?key|access[_-]?key|private[_-]?key|"
    r"credential|signature|^sig$|^auth$|authorization)",
    re.IGNORECASE,
)
_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_URI_IN_TEXT = re.compile(r"""[A-Za-z][A-Za-z0-9+.\-]*://[^\s<>"']+""")


def is_secret_key(name: str) -> bool:
    return bool(_SECRET_KEY.search(name))


def _redact_parameters(text: str) -> str:
    pairs = parse_qsl(text, keep_blank_values=True)
    if not any(is_secret_key(key) for key, _ in pairs):
        return text
    return urlencode(
        [(key, MASK if is_secret_key(key) else value) for key, value in pairs], safe="*"
    )


def redact_uri(uri: str) -> str:
    """Mask URL userinfo and sensitive query values."""
    if not _URI.match(uri):
        return redact_text(uri)
    try:
        parts = urlsplit(uri)
    except ValueError:
        return MASK
    netloc = parts.netloc
    if "@" in netloc:
        netloc = f"{MASK}@{netloc.rsplit('@', 1)[1]}"
    return urlunsplit(
        (
            parts.scheme,
            netloc,
            parts.path,
            _redact_parameters(parts.query),
            _redact_parameters(parts.fragment),
        )
    )


def redact_text(text: str) -> str:
    """Redact credentials in URIs embedded in free text (log lines, messages)."""

    def redact_match(match: re.Match[str]) -> str:
        text_uri = match.group(0)
        uri = text_uri.rstrip(".,;:)]}")
        return redact_uri(uri) + text_uri[len(uri) :]

    return _URI_IN_TEXT.sub(redact_match, text)


def redact(obj: Any) -> Any:
    """A copy of ``obj`` with secret values masked (dicts, lists, tuples, strings)."""
    if isinstance(obj, Mapping):
        return {
            k: (MASK if obj[k] not in (None, "") else obj[k])
            if isinstance(k, str) and is_secret_key(k)
            else redact(obj[k])
            for k in obj
        }
    if isinstance(obj, list | tuple):
        return type(obj)(redact(v) for v in obj)
    if isinstance(obj, str):
        return redact_text(obj)
    return obj
