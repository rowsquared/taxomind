"""
Blind review of gold labels with an LLM (e.g. Claude Sonnet).

For each evaluation query the reviewer sees the labeled record and the distinct
codes proposed for it (gold, a path-choice run's prediction, the current engine's
prediction) in a shuffled order, without knowing which is which. Each candidate
gets a verdict:

- ``correct``: right category at a level of detail the record supports;
- ``too_specific``: right branch, but the record does not support that much detail;
- ``too_broad``: right, but the record clearly supports a more specific category;
- ``wrong``.

The reviewer also names the code it would assign (validated against the taxonomy)
and rates how informative the record is. The summary reports these verdicts per
source, so you can see how often the gold label itself is questionable and how
the systems score against the reviewed labels.
"""

from __future__ import annotations

import logging
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from taxomind.pipelines.cascade_evaluation.nodes import _ancestors, _correct_at
from taxomind.pipelines.path_inference.nodes import load_reference_text
from taxomind.utils.choosers import load_backend
from taxomind.utils.prompting import query_prompt_text, resolve_profile

logger = logging.getLogger(__name__)

VERDICTS = ("correct", "too_specific", "too_broad", "wrong")


class CandidateVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate: int = Field(description="Candidate number.")
    fit: Literal["correct", "too_specific", "too_broad", "wrong"]


class AuditAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdicts: List[CandidateVerdict] = Field(description="One verdict per candidate.")
    best_code: str = Field(description="Code you would assign, at the deepest level the record supports.")
    record_quality: Literal["clear", "ambiguous", "insufficient"]
    reason: str = Field(description="At most 30 words.")


SYSTEM_PROMPT = """You review the reference labels of an evaluation set for the hierarchical taxonomy {taxonomy}. Records are coded according to {subject}.

For each record you get its fields and a few candidate categories in random order. Any of them may be right or wrong; judge each one on its own:
- correct: the right category, at a level of detail the record supports
- too_specific: on the right branch, but the record does not give enough information for this level of detail
- too_broad: right branch, but the record clearly supports a more specific category
- wrong: does not describe the record

Then give best_code: the code you would assign, at the deepest level the record supports. It may be a candidate, an ancestor of one, or another code of the taxonomy that you are sure of. Rate record_quality (clear, ambiguous, or insufficient information) and give a short reason."""



def _clean(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return " ".join(str(v).split())


def _candidate_block(
    i: int,
    code: str,
    labels: Dict[str, str],
    anc: Dict[str, Dict[int, str]],
    reference: Dict[str, Dict[str, Any]],
    definitions: Dict[str, str],
) -> List[str]:
    chain = anc.get(code, {})
    path = " > ".join(f"[{lvl}] {labels.get(c, c)}" for lvl, c in sorted(chain.items()))
    ref = reference.get(code) or {}
    lines = [f"{i}. {code} {labels.get(code, code)}", f"   Path: {path}"]
    definition = ref.get("short_definition") or definitions.get(code, "")[:300]
    if definition:
        lines.append(f"   Definition: {definition}")
    if ref.get("positive_examples"):
        lines.append("   Typical records: " + "; ".join(list(ref["positive_examples"])[:3]))
    negs = list(zip(ref.get("negative_examples") or [], ref.get("negative_example_codes") or []))[:2]
    if negs:
        lines.append("   Not: " + "; ".join(f"{t} (→ {labels.get(c, c)})" for t, c in negs))
    return lines


def build_audit_prompt(record: str, blocks: List[List[str]]) -> str:
    parts = ["Record:", record.strip(), "", "Candidates:"]
    for b in blocks:
        parts += b
    parts += ["", f"Give one verdict per candidate (1 to {len(blocks)}), then best_code, record_quality and reason."]
    return "\n".join(parts)


def audit_gold_labels(
    queries_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    taxonomy_index: Dict[str, Any],
    taxonomy_key: str,
    params: Dict[str, Any],
    choice_backends: Dict[str, Any],
    taxonomy_profiles: Optional[Dict[str, Any]] = None,
    chooser: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the blind review; return per-query rows and a summary."""
    loader = taxonomy_index[taxonomy_key]
    tax = (loader() if callable(loader) else loader).copy()
    tax["code"] = tax["code"].astype(str)
    labels = {c: _clean(l) or c for c, l in zip(tax["code"], tax["label"])}
    definitions = {c: _clean(d) for c, d in zip(tax["code"], tax.get("definition", pd.Series([""] * len(tax))))}
    anc = _ancestors(tax)
    reference = load_reference_text(params.get("reference_dir", "data/03_primary/taxonomies/contrastive"), taxonomy_key) \
        if params.get("use_reference", True) else {}

    run = params["predictions_run"]
    comp_path = Path(params.get("predictions_dir", "data/08_reporting/path_eval")) / run / "comparison.csv"
    comp = pd.read_csv(comp_path, dtype={"target_code": str, "path_choice_code": str, "current_code": str})
    sources = {"gold": "target_code", "prediction": "path_choice_code", "current": "current_code"}

    df = queries_df.merge(gold_df[["query_id", "target_code"]], on="query_id")
    df = df.merge(comp[["query_id", "path_choice_code", "current_code"]], on="query_id", how="left")
    if params.get("limit") is not None:
        df = df.head(int(params["limit"]))

    profile = resolve_profile(taxonomy_key, taxonomy_profiles)
    system = SYSTEM_PROMPT.format(**profile)
    if chooser is None:
        chooser = load_backend(params["backend"], choice_backends)
    seed = int(params.get("seed", 7))

    def run_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        cands: List[str] = []
        for col in sources.values():
            c = rec.get(col)
            if isinstance(c, str) and c and c != "nan" and c in labels and c not in cands:
                cands.append(c)
        random.Random(seed * 100003 + int(rec["query_id"])).shuffle(cands)
        out: Dict[str, Any] = {
            "query_id": rec["query_id"],
            "record": query_prompt_text(rec),
            "candidates": cands,
            **{f"{s}_code": rec.get(col) for s, col in sources.items()},
            **{f"{s}_verdict": None for s in sources},
            "best_code": None, "best_code_valid": None, "record_quality": None, "reason": None,
            "tokens": 0, "error": None,
        }
        if not cands:
            out["error"] = "no_candidates"
            return out
        blocks = [_candidate_block(i, c, labels, anc, reference, definitions) for i, c in enumerate(cands, start=1)]
        reply = chooser.ask(system, build_audit_prompt(out["record"], blocks), AuditAnswer)
        out["tokens"] = reply.tokens
        if reply.answer is None:
            out["error"] = reply.error or "invalid_output"
            return out
        ans: AuditAnswer = reply.answer
        fit = {v.candidate: v.fit for v in ans.verdicts if 1 <= v.candidate <= len(cands)}
        by_code = {c: fit.get(i) for i, c in enumerate(cands, start=1)}
        for s, col in sources.items():
            out[f"{s}_verdict"] = by_code.get(rec.get(col))
        best = ans.best_code.strip()
        out.update(best_code=best, best_code_valid=best in labels, record_quality=ans.record_quality,
                   reason=ans.reason.strip())
        if len(fit) < len(cands):
            out["error"] = "missing_verdicts"
        return out

    records = df.to_dict("records")
    with ThreadPoolExecutor(max_workers=max(1, int(getattr(chooser, "max_concurrency", 1)))) as pool:
        rows = list(pool.map(run_one, records))
    audit = pd.DataFrame(rows)
    audit["target_label"] = audit["gold_code"].map(labels.get)
    audit["best_label"] = audit["best_code"].map(lambda c: labels.get(c) if c else None)
    summary = summarize_audit(audit, anc, run)
    summary.update(
        reviewer=getattr(chooser, "describe", lambda: {})().get("model") or params.get("backend"),
        input_tokens=getattr(chooser, "prompt_tokens", None),
        output_tokens=getattr(chooser, "completion_tokens", None),
    )
    logger.info(f"Gold audit ({run}): gold verdicts {summary['verdict_share']['gold']}")
    return audit, summary


def summarize_audit(audit: pd.DataFrame, anc: Dict[str, Dict[int, str]], run: str) -> Dict[str, Any]:
    ok = audit[audit["error"].isna()]
    n = len(ok)

    def share(col: str) -> Dict[str, Optional[float]]:
        vals = ok[col].dropna()
        return {v: (float((vals == v).sum()) / len(vals) if len(vals) else None) for v in VERDICTS}

    def agree_with_best(col: str) -> Optional[float]:
        rows = ok[ok["best_code_valid"] == True]  # noqa: E712
        if rows.empty:
            return None
        hits = 0
        for _, r in rows.iterrows():
            best, pred = r["best_code"], r[col]
            level = max(anc[best]) if best in anc else None
            hits += bool(level) and isinstance(pred, str) and _correct_at(pred, best, level, anc)
        return hits / len(rows)

    return {
        "predictions_run": run,
        "n_reviewed": n,
        "errors": int(audit["error"].notna().sum()),
        "verdict_share": {s: share(f"{s}_verdict") for s in ("gold", "prediction", "current")},
        "gold_questionable_rate": (
            float(ok["gold_verdict"].isin(["too_specific", "wrong"]).sum()) / n if n else None
        ),
        "record_quality_share": {
            k: float(v) for k, v in ok["record_quality"].value_counts(normalize=True).items()
        },
        "best_code_valid_rate": float((ok["best_code_valid"] == True).mean()) if n else None,  # noqa: E712
        # Accuracy against the reviewer's own code (same rule as the benchmark: right at its level)
        "accuracy_vs_reviewed": {
            "gold": agree_with_best("gold_code"),
            "prediction": agree_with_best("prediction_code"),
            "current": agree_with_best("current_code"),
        },
    }
