"""
Taxonomy-agnostic prompt helpers shared by the LLM-based classifiers.

- ``format_query_fields`` turns a record's fields into labeled lines
  ("Job description: ...") so the model knows what each value is.
- ``resolve_profile`` / ``apply_profile`` fill ``{taxonomy}`` and ``{subject}``
  placeholders in instructions from a per-taxonomy profile, with a generic
  fallback for taxonomies that have no profile.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Mapping, Optional

GENERIC_SUBJECT = "the record"


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return not str(value).strip()


def humanize_field(name: str) -> str:
    """``field_job_description`` -> ``Job description``."""
    for prefix in ("field_", "support_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def format_query_fields(
    fields: Optional[Mapping[str, Any]],
    labels: Optional[Mapping[str, str]] = None,
) -> str:
    """Render non-empty fields as ``Label: value`` lines.

    With ``labels`` only the mapped fields are used, in the mapping's order.
    Without it every ``field_*`` column is used with a humanized label.
    """
    if not fields:
        return ""
    if labels:
        items = [(labels[name], fields.get(name)) for name in labels]
    else:
        items = [
            (humanize_field(name), value)
            for name, value in fields.items()
            if name.startswith("field_")
        ]
    lines = [f"{label}: {str(value).strip()}" for label, value in items if not _is_blank(value)]
    return "\n".join(lines)


def resolve_profile(taxonomy_key: Optional[str], profiles: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Profile for one taxonomy: ``name`` and ``subject`` (what is being classified)."""
    profile = dict((profiles or {}).get(taxonomy_key) or {})
    return {
        "taxonomy": str(profile.get("name") or taxonomy_key or "the taxonomy"),
        "subject": str(profile.get("subject") or GENERIC_SUBJECT),
    }


def _fill(value: Any, profile: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return value.format_map(_SafeDict(profile))
    if isinstance(value, dict):
        return {k: _fill(v, profile) for k, v in value.items()}
    return value


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:  # leave unknown placeholders untouched
        return "{" + key + "}"


def apply_profile(params: Mapping[str, Any], profile: Mapping[str, str]) -> Dict[str, Any]:
    """Copy of ``params`` with ``{taxonomy}`` / ``{subject}`` filled in its instructions."""
    out = copy.deepcopy(dict(params))
    if "instructions" in out:
        out["instructions"] = _fill(out["instructions"], profile)
    out["profile"] = dict(profile)
    return out


def query_prompt_text(query: Mapping[str, Any]) -> str:
    """Text the model reads for one query: labeled fields when present, else the raw text."""
    prompt = query.get("prompt_text")
    if not _is_blank(prompt):
        return str(prompt)
    text = query.get("text")
    return "" if _is_blank(text) else str(text)
