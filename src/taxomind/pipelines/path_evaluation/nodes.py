"""
Path-choice evaluation: scores the current ``inference_batch`` engine and the
LLM path choice against gold codes, with the same accuracy definitions as the
cascade evaluation (so runs are comparable).
"""

from typing import Any, Dict, Optional, Tuple
import logging

import numpy as np
import pandas as pd

from taxomind.pipelines.cascade_evaluation.nodes import (
    _ancestors,
    _correct_at,
    _ratio,
    add_gold_columns,
    system_metrics,
)
from taxomind.utils.choosers import describe_backend

logger = logging.getLogger(__name__)

SYSTEM_COLUMNS = {"current": "current_code", "path_choice": "predicted_code"}
SWEEP_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def threshold_sweep(known: pd.DataFrame, anc: Dict[str, Dict[int, str]]) -> Optional[Dict[str, Any]]:
    """Accuracy and mean depth per stop threshold, from the stored chain masses (Laya)."""
    from taxomind.pipelines.path_inference.nodes import stop_depth

    if "level_masses" not in known.columns:
        return None
    rows = known[known["level_masses"].map(lambda m: isinstance(m, (list, np.ndarray)) and len(m) > 0)]
    if rows.empty:
        return None
    out = {}
    for t in SWEEP_THRESHOLDS:
        hits, depths = 0, []
        for _, r in rows.iterrows():
            d = stop_depth(list(r["level_masses"]), t)
            code = list(r["chosen_path"])[d - 1]
            depths.append(d)
            hits += _correct_at(code, r["target_code"], r["gold_level"], anc)
        out[str(t)] = {"accuracy_at_gold_level": _ratio(hits, len(known)), "mean_depth": float(np.mean(depths))}
    return out


def compute_path_metrics(
    gold_df: pd.DataFrame,
    inference_predictions_df: pd.DataFrame,
    path_predictions_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    path_params: Optional[Dict[str, Any]] = None,
    choice_backends: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Accuracy per system and level, plus retrieval, depth and confidence diagnostics."""
    anc = _ancestors(taxonomy_df)
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    max_depth = int(taxonomy_df["level"].max())

    current = inference_predictions_df[["query_id", "predicted_code"]].rename(
        columns={"predicted_code": "current_code"}
    )
    df = gold_df.merge(current, on="query_id", how="left").merge(
        path_predictions_df, on="query_id", how="left"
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
    systems = {s: system_metrics(known, c, anc, max_depth) for s, c in SYSTEM_COLUMNS.items()}

    def _recall(row: pd.Series) -> bool:
        cands = row["candidates"] if isinstance(row["candidates"], list) else []
        return any(row["target_code"] in c["path"] for c in cands)

    def _path_has_gold(row: pd.Series) -> bool:
        return isinstance(row["chosen_path"], list) and row["target_code"] in row["chosen_path"]

    calls = pd.to_numeric(known["model_calls"], errors="coerce").fillna(0) if n else pd.Series([], dtype=float)
    tokens = pd.to_numeric(known["tokens"], errors="coerce").fillna(0) if n else pd.Series([], dtype=float)
    latencies = pd.to_numeric(known["latency_ms"], errors="coerce").dropna() if n else pd.Series([], dtype=float)
    conf = pd.to_numeric(known["score"], errors="coerce") if n else pd.Series([], dtype=float)
    correct = known["path_choice_correct"].astype(bool) if n else pd.Series([], dtype=bool)
    depth_counts = (
        known["predicted_level"].dropna().astype(int).value_counts().sort_index() if n else pd.Series([], dtype=int)
    )

    path_choice = {
        "recall_at_k": _ratio(known.apply(_recall, axis=1).sum() if n else 0, n),
        "chosen_path_contains_gold": _ratio(known.apply(_path_has_gold, axis=1).sum() if n else 0, n),
        "predicted_level_share": {str(k): _ratio(v, n) for k, v in depth_counts.items()},
        "gold_level_share": {
            str(k): _ratio(v, n)
            for k, v in known["gold_level"].astype(int).value_counts().sort_index().items()
        } if n else {},
        "confidence_mean_when_correct": float(conf[correct].mean()) if correct.any() else None,
        "confidence_mean_when_wrong": float(conf[~correct].mean()) if (~correct).any() else None,
        "model_calls_per_query_mean": _ratio(float(calls.sum()), n),
        "tokens_per_query_mean": _ratio(float(tokens.sum()), n),
        "tokens_total": int(tokens.sum()),
        "latency_ms_per_query_p50": float(np.percentile(latencies, 50)) if len(latencies) else None,
        "latency_ms_per_query_p95": float(np.percentile(latencies, 95)) if len(latencies) else None,
        "error_rate": _ratio(int(known["error"].notna().sum()) if n else 0, n),
    }
    sweep = threshold_sweep(known, anc) if n else None
    if sweep:
        path_choice["stop_threshold_sweep"] = sweep
    params = dict(path_params or {})
    metrics = {
        "run": run_name,
        "strategy": "path_choice",
        "backends": {"path_choice": describe_backend(params.get("backend"), choice_backends or {})},
        "settings": {k: params.get(k) for k in ("top_k", "path_scoring", "node_views", "option_text", "definition_max_chars", "stop_threshold")},
        "n_queries": n,
        "gold_unknown": int((~df["gold_known"].astype(bool)).sum()),
        "systems": systems,
        "path_choice": path_choice,
    }

    comparison = pd.DataFrame(
        {
            "query_id": df["query_id"],
            "query": df["query"],
            "target_code": df["target_code"],
            "target_label": df["target_code"].map(labels.get),
            "current_code": df["current_code"],
            "current_correct": df["current_correct"],
            "path_choice_code": df["predicted_code"],
            "path_choice_label": df["predicted_code"].map(lambda c: labels.get(c) if c else None),
            "path_choice_correct": df["path_choice_correct"],
            "chosen_path": df["chosen_path"].map(lambda p: " > ".join(p) if isinstance(p, (list, np.ndarray)) else None),
            "chosen_depth": df["chosen_depth"],
            "confidence": df["score"],
            "error": df["error"],
        }
    )
    logger.info(
        "Path eval: "
        + ", ".join(f"{s}={v['accuracy_at_gold_level']}" for s, v in systems.items())
        + f", recall@k={path_choice['recall_at_k']}"
    )
    return metrics, comparison
