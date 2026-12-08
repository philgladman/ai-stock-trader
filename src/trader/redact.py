"""Redact secrets before anything is printed, logged or written to disk.

Used for every config dump (MLflow ``config.json``, trial records), every printed
tracking URI and every JSON record the CLI prints (audit R5).

* :func:`redact_uri` drops the password from ``scheme://user:password@host`` and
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
# A URI with userinfo embedded anywhere in free text.
_USERINFO_IN_TEXT = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)([^/\s@:]+):([^/\s@]+)@")


def is_secret_key(name: str) -> bool:
    return bool(_SECRET_KEY.search(name))


def redact_uri(uri: str) -> str:
    """``scheme://user:pass@host/path?token=x`` -> ``scheme://user:***@host/path?token=***``."""
    if not _URI.match(uri):
        return _USERINFO_IN_TEXT.sub(lambda m: f"{m.group(1)}{m.group(2)}:{MASK}@", uri)
    try:
        parts = urlsplit(uri)
    except ValueError:
        return MASK
    netloc = parts.netloc
    if "@" in netloc:
        userinfo, host = netloc.rsplit("@", 1)
        user = userinfo.split(":", 1)[0]
        netloc = f"{user}:{MASK}@{host}" if user else f"{MASK}@{host}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        query = urlencode([(k, MASK if is_secret_key(k) else v) for k, v in pairs], safe="*")
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def redact_text(text: str) -> str:
    """Redact credentials in URIs embedded in free text (log lines, messages)."""
    return _USERINFO_IN_TEXT.sub(lambda m: f"{m.group(1)}{m.group(2)}:{MASK}@", text)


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
        return redact_uri(obj) if _URI.match(obj) else redact_text(obj)
    return obj
