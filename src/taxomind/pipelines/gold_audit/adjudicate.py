"""
Final say on gold labels when the reviewers disagree (e.g. two Sonnet audits).

The adjudicator (e.g. Claude Opus) sees the labeled record, the original gold
code, the systems' predictions and each reviewer's chosen code with its reason,
plus the taxonomy text for every code mentioned. It may pick any code of the
taxonomy, including ones nobody proposed; codes that do not exist are rejected.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .nodes import _candidate_block

logger = logging.getLogger(__name__)


class Adjudication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(description="The code to use as the reference label, at the deepest level the record supports.")
    confidence: float = Field(description="Confidence that this is the right reference label, 0 to 1.")
    reason: str = Field(description="At most 40 words.")


SYSTEM_PROMPT = """You are the final adjudicator for the reference labels of an evaluation set for the hierarchical taxonomy {taxonomy}. Records are coded according to {subject}.

Independent reviewers disagreed about one record. You get the record, the original label, the codes proposed by classification systems, and each reviewer's chosen code with its reason, plus the taxonomy text for these codes. Decide the code that should be the reference label: the right category at the deepest level the record supports. You are not limited to the codes shown: choose any code of the taxonomy if it fits better, including a broader one."""


def build_adjudication_prompt(item: Dict[str, Any], blocks: List[List[str]]) -> str:
    lines = ["Record:", str(item["record"]).strip(), ""]
    lines.append(f"Original label: {item.get('original_code') or '(none)'}")
    for name, code in (item.get("predictions") or {}).items():
        lines.append(f"Prediction ({name}): {code or '(none)'}")
    lines.append("")
    for i, rev in enumerate(item["reviews"], start=1):
        lines.append(
            f"Reviewer {i}: {rev.get('code') or '(no answer)'}; record judged {rev.get('record_quality') or '?'}; "
            f"reason: {rev.get('reason') or '-'}"
        )
    lines += ["", "Codes mentioned:"]
    for b in blocks:
        lines += b
    lines += ["", "Give the reference code, your confidence and a short reason."]
    return "\n".join(lines)


def adjudicate(
    items: List[Dict[str, Any]],
    labels: Dict[str, str],
    anc: Dict[str, Dict[int, str]],
    reference: Dict[str, Dict[str, Any]],
    definitions: Dict[str, str],
    profile: Dict[str, Any],
    chooser: Any,
) -> pd.DataFrame:
    """One adjudication per item; returns query_id, code, confidence, reason, error."""
    system = SYSTEM_PROMPT.format(taxonomy=profile.get("taxonomy"), subject=profile.get("subject"))

    def run(item: Dict[str, Any]) -> Dict[str, Any]:
        mentioned: List[str] = []
        for c in [item.get("original_code"), *(item.get("predictions") or {}).values(),
                  *[r.get("code") for r in item["reviews"]]]:
            if isinstance(c, str) and c in labels and c not in mentioned:
                mentioned.append(c)
        blocks = [_candidate_block(i, c, labels, anc, reference, definitions) for i, c in enumerate(mentioned, start=1)]
        reply = chooser.ask(system, build_adjudication_prompt(item, blocks), Adjudication)
        out = {"query_id": item["query_id"], "adjudicated_code": None, "adjudication_confidence": None,
               "adjudication_reason": None, "adjudication_tokens": reply.tokens, "adjudication_error": None}
        if reply.answer is None:
            out["adjudication_error"] = reply.error or "invalid_output"
            return out
        code = reply.answer.code.strip()
        out.update(adjudication_confidence=float(reply.answer.confidence), adjudication_reason=reply.answer.reason.strip())
        if code in labels:
            out["adjudicated_code"] = code
        else:
            out["adjudication_error"] = f"unknown_code: {code}"
        return out

    with ThreadPoolExecutor(max_workers=max(1, int(getattr(chooser, "max_concurrency", 1)))) as pool:
        rows = list(pool.map(run, items))
    return pd.DataFrame(rows)
