"""
Cascade evaluation nodes.

Scores the current ``inference_batch`` engine and the hybrid cascade (Path A,
Path B, final) against gold codes. Correctness is judged at the gold code's
own level via ancestors, so it works for any taxonomy depth and for gold
codes that are not leaves.
"""

from typing import Any, Dict, List, Optional, Tuple
import logging

import numpy as np
import pandas as pd

from taxomind.utils.choosers import describe_steps
from taxomind.utils.prompting import format_query_fields

logger = logging.getLogger(__name__)

SYSTEM_COLUMNS = {
    "current": "current_code",
    "path_a": "code_a",
    "path_b": "code_b",
    "cascade": "predicted_code",
}


# ============================================================================
# Eval set
# ============================================================================


def build_eval_queries(
    gold_targets: pd.DataFrame,
    taxonomy_key: str,
    eval_params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter gold rows to one taxonomy and emit aligned queries + gold frames."""
    df = gold_targets[gold_targets["taxonomy_key"] == taxonomy_key].copy()
    df["query_text"] = df["query_text"].fillna("").astype(str).str.strip()
    df["target_code"] = df["target_code"].fillna("").astype(str).str.strip()
    df = df[(df["query_text"] != "") & (df["target_code"] != "")]

    sample_size = eval_params.get("sample_size")
    if sample_size is not None and int(sample_size) < len(df):
        df = df.sample(n=int(sample_size), random_state=int(eval_params.get("seed", 42)))
    df = df.reset_index(drop=True)

    labels = eval_params.get("query_fields") or None
    if "query_fields" in df.columns:
        prompt_text = [format_query_fields(f if isinstance(f, dict) else {}, labels) for f in df["query_fields"]]
    else:
        prompt_text = [""] * len(df)
    queries = pd.DataFrame(
        {"query_id": range(len(df)), "text": df["query_text"], "prompt_text": prompt_text}
    )
    target_level = (
        pd.to_numeric(df["target_level"], errors="coerce")
        if "target_level" in df.columns
        else pd.Series([np.nan] * len(df))
    )
    gold = pd.DataFrame(
        {
            "query_id": range(len(df)),
            "target_code": df["target_code"],
            "target_level": target_level.astype(float).values,
        }
    )
    logger.info(f"Eval set for {taxonomy_key}: {len(queries)} queries")
    return queries, gold


# ============================================================================
# Metrics helpers
# ============================================================================


def _ancestors(taxonomy_df: pd.DataFrame) -> Dict[str, Dict[int, str]]:
    """code -> {level: ancestor-or-self code}."""
    parent = {}
    for code, p in zip(taxonomy_df["code"], taxonomy_df["parentCode"]):
        parent[code] = None if (p is None or pd.isna(p) or p == "") else p
    level = {c: int(l) for c, l in zip(taxonomy_df["code"], taxonomy_df["level"])}
    result: Dict[str, Dict[int, str]] = {}
    for code in level:
        chain: Dict[int, str] = {}
        current = code
        while current is not None and current in level:
            chain[level[current]] = current
            current = parent.get(current)
        result[code] = chain
    return result


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


def _correct_at(pred: Any, gold: str, level: int, anc: Dict[str, Dict[int, str]]) -> bool:
    if not pred or pred not in anc:
        return False
    return anc[pred].get(level) is not None and anc[pred].get(level) == anc[gold].get(level)


def _first_error_level(path: Any, gold: str, gold_level: int, anc: Dict[str, Dict[int, str]]) -> str:
    steps = path if isinstance(path, list) else []
    for level in range(1, gold_level + 1):
        step = next((s for s in steps if s.get("level") == level), None)
        if step is None or step.get("code") != anc[gold].get(level):
            return str(level)
    return "none"


def add_gold_columns(df: pd.DataFrame, anc: Dict[str, Dict[int, str]]) -> pd.DataFrame:
    """Add ``gold_known`` and ``gold_level`` (object dtype keeps Python ints)."""
    df = df.copy()
    df["gold_known"] = df["target_code"].map(lambda c: c in anc)
    df["gold_level"] = pd.Series(
        [
            max(anc[code]) if known_code else None
            for code, known_code in zip(df["target_code"], df["gold_known"])
        ],
        index=df.index,
        dtype=object,
    )
    return df


def system_metrics(
    known: pd.DataFrame,
    col: str,
    anc: Dict[str, Dict[int, str]],
    max_depth: int,
) -> Dict[str, Any]:
    """Accuracy and depth diagnostics for one prediction column.

    ``accuracy_at_gold_level``: the prediction's ancestor at the gold level is the
    gold code (a deeper prediction under the gold code counts as correct).
    ``exact_match_rate``: prediction == gold code. ``too_shallow_rate`` /
    ``too_deep_rate``: prediction stops above / goes below the gold level.
    """
    n = len(known)
    by_level = {}
    for level in range(1, max_depth + 1):
        eligible = known[known["gold_level"] >= level]
        hits = sum(
            _correct_at(r[col], r["target_code"], level, anc)
            for _, r in eligible.iterrows()
        )
        by_level[str(level)] = _ratio(hits, len(eligible))
    correct = sum(
        _correct_at(r[col], r["target_code"], r["gold_level"], anc) for _, r in known.iterrows()
    )
    pred_levels = [
        max(anc[p]) if p in anc else None for p in known[col]
    ]
    pairs = [(p, g) for p, g in zip(pred_levels, known["gold_level"]) if p is not None]
    return {
        "accuracy_at_gold_level": _ratio(correct, n),
        "accuracy_by_level": by_level,
        "exact_match_rate": _ratio(sum(p == g for p, g in zip(known[col], known["target_code"])), n),
        "too_shallow_rate": _ratio(sum(p < g for p, g in pairs), n),
        "too_deep_rate": _ratio(sum(p > g for p, g in pairs), n),
        "null_rate": _ratio(known[col].isna().sum(), n),
    }


# ============================================================================
# Metrics
# ============================================================================


def compute_cascade_metrics(
    gold_df: pd.DataFrame,
    inference_predictions_df: pd.DataFrame,
    cascade_predictions_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    cascade_params: Optional[Dict[str, Any]] = None,
    choice_backends: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Accuracy per system and level, plus cascade agreement/arbiter diagnostics."""
    anc = _ancestors(taxonomy_df)
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    max_depth = int(taxonomy_df["level"].max())

    current = inference_predictions_df[["query_id", "predicted_code"]].rename(
        columns={"predicted_code": "current_code"}
    )
    df = gold_df.merge(current, on="query_id", how="left").merge(
        cascade_predictions_df, on="query_id", how="left"
    )
    df = add_gold_columns(df.astype(object).where(df.notna(), None), anc)

    for system, col in SYSTEM_COLUMNS.items():
        df[f"{system}_correct"] = df.apply(
            lambda r: _correct_at(r[col], r["target_code"], r["gold_level"], anc)
            if r["gold_known"] else None,
            axis=1,
        )

    known = df[df["gold_known"]]
    n = len(known)

    systems: Dict[str, Any] = {
        system: system_metrics(known, col, anc, max_depth)
        for system, col in SYSTEM_COLUMNS.items()
    }

    both = known[known["code_a"].notna() & known["code_b"].notna()]
    agree = both[both["code_a"] == both["code_b"]]
    disagree = both[both["code_a"] != both["code_b"]]
    arbitrated = known[known["arbiter_used"] == True]  # noqa: E712 - object dtype

    def _recall(row: pd.Series) -> bool:
        cands = row["candidates_b"] if isinstance(row["candidates_b"], list) else []
        return any(
            anc.get(c["code"], {}).get(row["gold_level"]) == row["target_code"]
            for c in cands
        )

    first_errors = (
        known.apply(
            lambda r: _first_error_level(r["path"], r["target_code"], r["gold_level"], anc),
            axis=1,
        ).value_counts().to_dict()
        if n else {}
    )
    total_calls = float(pd.to_numeric(known["model_calls"], errors="coerce").fillna(0).sum()) if n else 0.0
    total_latency = float(pd.to_numeric(known["latency_ms"], errors="coerce").fillna(0).sum()) if n else 0.0
    latencies = pd.to_numeric(known["latency_ms"], errors="coerce").dropna()
    total_tokens = (
        float(pd.to_numeric(known["tokens"], errors="coerce").fillna(0).sum())
        if n and "tokens" in known.columns else 0.0
    )
    errored = int(known["error"].notna().sum()) if n and "error" in known.columns else 0

    cascade = {
        "agreement_rate": _ratio(len(agree), n),
        "accuracy_when_agree": _ratio(agree["cascade_correct"].sum(), len(agree)),
        "accuracy_when_disagree": _ratio(disagree["cascade_correct"].sum(), len(disagree)),
        "arbiter_accuracy": _ratio(arbitrated["cascade_correct"].sum(), len(arbitrated)),
        "oracle_accuracy_on_disagreement": _ratio(
            (disagree["path_a_correct"] | disagree["path_b_correct"]).sum(), len(disagree)
        ),
        "winner_share": {
            str(k): float(v) for k, v in known["winner"].value_counts(normalize=True).items()
        },
        "path_b_recall_at_k": _ratio(known.apply(_recall, axis=1).sum() if n else 0, n),
        "path_a_first_error_level": {str(k): int(v) for k, v in first_errors.items()},
        "model_calls_per_query_mean": _ratio(total_calls, n),
        "latency_ms_per_call_mean": _ratio(total_latency, total_calls),
        "latency_ms_per_query_p50": float(np.percentile(latencies, 50)) if len(latencies) else None,
        "latency_ms_per_query_p95": float(np.percentile(latencies, 95)) if len(latencies) else None,
        "tokens_per_query_mean": _ratio(total_tokens, n),
        "tokens_total": int(total_tokens),
        "error_rate": _ratio(errored, n),
    }

    metrics = {
        "run": run_name,
        "strategy": "cascade",
        "backends": (
            describe_steps(cascade_params.get("steps") or {}, choice_backends or {})
            if cascade_params else None
        ),
        "n_queries": n,
        "gold_unknown": int((~df["gold_known"].astype(bool)).sum()),
        "systems": systems,
        "cascade": cascade,
    }

    comparison = pd.DataFrame(
        {
            "query_id": df["query_id"],
            "query": df["query"],
            "target_code": df["target_code"],
            "target_label": df["target_code"].map(labels.get),
            **{
                f"{system}_code": df[col] for system, col in SYSTEM_COLUMNS.items()
            },
            **{
                f"{system}_correct": df[f"{system}_correct"] for system in SYSTEM_COLUMNS
            },
            "conf_a": df["conf_a"],
            "conf_b": df["conf_b"],
            "score": df["score"],
            "winner": df["winner"],
        }
    )
    logger.info(
        "Cascade eval: "
        + ", ".join(
            f"{s}={v['accuracy_at_gold_level']}" for s, v in systems.items()
        )
    )
    return metrics, comparison
