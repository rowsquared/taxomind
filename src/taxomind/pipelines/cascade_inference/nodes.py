"""
Hybrid cascade inference nodes.

Path A walks the taxonomy top-down with one model choice per level.
Path B retrieves top-K leaves by embedding similarity and lets the model pick one.
An arbiter choice resolves disagreements. Each step's model is a configurable
backend (local Laya or a prompted LLM, see ``taxomind.utils.choosers``).
All logic is taxonomy-agnostic: structure comes from ``parentCode`` /
``isLeaf``, never from code formats.

Spec: docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import logging

import numpy as np
import pandas as pd

from taxomind.utils.choosers import Chooser, load_step_choosers
from taxomind.utils.laya_utils import ChoiceResult
from taxomind.utils.prompting import apply_profile, query_prompt_text, resolve_profile

logger = logging.getLogger(__name__)

ROOT = "__root__"


# ============================================================================
# Helpers
# ============================================================================


def _clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def build_option_texts(
    taxonomy_df: pd.DataFrame,
    option_text: str = "label_definition",
    definition_max_chars: int = 200,
) -> Dict[str, str]:
    """Map each code to the description shown to the model as a choice option."""
    has_definition = "definition" in taxonomy_df.columns
    texts: Dict[str, str] = {}
    for _, row in taxonomy_df.iterrows():
        label = _clean_text(row["label"]) or str(row["code"])
        text = label
        if option_text == "label_definition" and has_definition:
            definition = _clean_text(row["definition"])[: int(definition_max_chars)]
            if definition:
                text = f"{label}: {definition}"
        texts[row["code"]] = text
    return texts


def leaf_codes(
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
) -> Set[str]:
    """Leaves come from ``isLeaf`` when present, otherwise from the graph."""
    if "isLeaf" in taxonomy_df.columns:
        mask = taxonomy_df["isLeaf"].fillna(False).astype(bool)
        return set(taxonomy_df.loc[mask, "code"])
    return {code for code in taxonomy_df["code"] if not taxonomy_graph.get(code)}


def _normalize(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return arr / norm if norm > 0 else arr


def top_by_similarity(
    query_vec: Any,
    codes: List[str],
    retrieval_index: Dict[str, Any],
    k: int,
) -> List[Tuple[str, float]]:
    """Return the ``k`` codes most similar to the query (cosine on label embeddings)."""
    if not codes:
        return []
    positions = [retrieval_index["code_to_pos"][code] for code in codes]
    sims = retrieval_index["embeddings"][positions] @ _normalize(query_vec)
    order = np.argsort(-sims, kind="stable")[: int(k)]
    return [(codes[i], float(sims[i])) for i in order]


def _conf(result: ChoiceResult) -> Optional[float]:
    """Probability of the chosen option; None when the backend gave none."""
    if not result.code or result.code not in result.probs:
        return None
    return float(result.probs[result.code])


def _map_queries(
    func: Callable[[pd.Series], Dict[str, Any]],
    queries_df: pd.DataFrame,
    workers: int,
) -> List[Dict[str, Any]]:
    """Apply ``func`` to each query row, in parallel when the backend allows it."""
    rows = [row for _, row in queries_df.iterrows()]
    if workers <= 1 or len(rows) <= 1:
        return [func(row) for row in rows]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(func, rows))


def _log_over_length(chooser: Chooser, before: int, step: str, collapsed_before: int = 0) -> None:
    added = chooser.over_length - before
    if added > 0:
        logger.warning(
            f"{step}: {added} Laya inputs likely exceed max_len={chooser.max_len} "
            "and were truncated"
        )
    collapsed = chooser.options_collapsed - collapsed_before
    if collapsed > 0:
        logger.warning(
            f"{step}: {collapsed} Laya calls had options cut to identical token spans; "
            "raise cascade.head_max_len or shorten option text"
        )


# ============================================================================
# Path A: top-down
# ============================================================================


def route_topdown(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: Chooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Descend from the root with one model choice per level until a leaf."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    leaves = leaf_codes(taxonomy_df, taxonomy_graph)
    level_of = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    max_options = int(cascade_params["max_options"])
    max_depth = int(cascade_params["max_depth"])
    instructions = cascade_params["instructions"]["topdown"]
    over_before = chooser.over_length
    collapsed_before = chooser.options_collapsed

    def _route(query: pd.Series) -> Dict[str, Any]:
        current = ROOT
        path: List[Dict[str, Any]] = []
        calls = 0
        tokens = 0
        latency = 0.0
        error: Optional[str] = None

        for _ in range(max_depth):
            children = taxonomy_graph.get(current, [])
            if not children:
                break
            narrowed = len(children) > max_options
            if narrowed:
                children = [
                    code
                    for code, _ in top_by_similarity(
                        query["embedding"], children, retrieval_index, max_options
                    )
                ]
            result = chooser.choose(
                query_prompt_text(query),
                {code: option_texts[code] for code in children},
                instructions,
            )
            calls += int(result.model_called)
            tokens += result.tokens
            latency += result.latency_ms
            if result.error:
                error = result.error
                break
            path.append(
                {
                    "level": int(level_of[result.code]),
                    "code": result.code,
                    "prob": _conf(result),
                    "conf_source": result.conf_source,
                    "narrowed": narrowed,
                    "auto": not result.model_called,
                }
            )
            current = result.code
            if current in leaves:
                break

        # Confidence of the last real decision: auto-selected single children are 1.0
        decided = [step for step in path if not step["auto"]]
        return {
            "query_id": query["query_id"],
            "code_a": None if current == ROOT else current,
            "conf_a": decided[-1]["prob"] if decided else (1.0 if path else None),
            "conf_source_a": decided[-1]["conf_source"] if decided else None,
            "path_a": path,
            "model_calls_a": calls,
            "tokens_a": tokens,
            "latency_ms_a": latency,
            "path_a_error": error,
        }

    rows = _map_queries(_route, queries_embedded_df, chooser.max_concurrency)
    _log_over_length(chooser, over_before, "Path A", collapsed_before)
    logger.info(f"Path A routed {len(rows)} queries")
    return pd.DataFrame(rows)


# ============================================================================
# Path B: retrieval -> flat choice
# ============================================================================


def retrieve_and_choose(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: Chooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Retrieve top-K leaves by label similarity, then one flat model choice."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    leaves = sorted(
        leaf_codes(taxonomy_df, taxonomy_graph),
        key=lambda code: retrieval_index["code_to_pos"][code],
    )
    top_k = int(cascade_params["top_k"])
    instructions = cascade_params["instructions"]["bottomup"]
    over_before = chooser.over_length
    collapsed_before = chooser.options_collapsed

    def _choose(query: pd.Series) -> Dict[str, Any]:
        candidates = top_by_similarity(query["embedding"], leaves, retrieval_index, top_k)
        result = chooser.choose(
            query_prompt_text(query),
            {code: option_texts[code] for code, _ in candidates},
            instructions,
        )
        return {
            "query_id": query["query_id"],
            "code_b": result.code,
            "conf_b": _conf(result),
            "conf_source_b": result.conf_source,
            "candidates_b": [{"code": c, "sim": s} for c, s in candidates],
            "model_calls_b": int(result.model_called),
            "tokens_b": result.tokens,
            "latency_ms_b": result.latency_ms,
            "path_b_error": result.error,
        }

    rows = _map_queries(_choose, queries_embedded_df, chooser.max_concurrency)
    _log_over_length(chooser, over_before, "Path B", collapsed_before)
    logger.info(f"Path B classified {len(rows)} queries (top_k={top_k})")
    return pd.DataFrame(rows)


# ============================================================================
# Arbitration
# ============================================================================


def _decide(row: pd.Series, chooser: Chooser, option_texts: Dict[str, str], instructions: str) -> Dict[str, Any]:
    code_a, code_b = row["code_a"], row["code_b"]
    conf_a = row["conf_a"] if code_a else None
    conf_b = row["conf_b"] if code_b else None

    if code_a and code_b and code_a == code_b:
        known = [c for c in (conf_a, conf_b) if c is not None]
        return {"final_code": code_a, "final_conf": max(known) if known else None, "winner": "agree",
                "stopping_reason": "agree", "arbiter_used": False}
    if code_a and code_b:
        result = chooser.choose(
            query_prompt_text(row),
            {code_a: option_texts[code_a], code_b: option_texts[code_b]},
            instructions,
        )
        if result.error:
            pick_a = (conf_a or 0.0) >= (conf_b or 0.0)
            return {"final_code": code_a if pick_a else code_b,
                    "final_conf": conf_a if pick_a else conf_b,
                    "winner": "fallback_conf", "stopping_reason": "fallback_conf",
                    "arbiter_used": True, "arbiter_error": result.error,
                    "arbiter_calls": int(result.model_called), "arbiter_tokens": result.tokens,
                    "arbiter_latency": result.latency_ms}
        return {"final_code": result.code,
                "final_conf": _conf(result),
                "winner": "A" if result.code == code_a else "B",
                "stopping_reason": "arbiter", "arbiter_used": True,
                "arbiter_probs": result.probs,
                "arbiter_calls": int(result.model_called), "arbiter_tokens": result.tokens,
                "arbiter_latency": result.latency_ms}
    if code_a:
        return {"final_code": code_a, "final_conf": conf_a, "winner": "A_only",
                "stopping_reason": "single_path", "arbiter_used": False}
    if code_b:
        return {"final_code": code_b, "final_conf": conf_b, "winner": "B_only",
                "stopping_reason": "single_path", "arbiter_used": False}
    return {"final_code": None, "final_conf": None, "winner": "none",
            "stopping_reason": "model_error", "arbiter_used": False}


def arbitrate(
    path_a_df: pd.DataFrame,
    path_b_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    chooser: Chooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Accept agreeing paths; otherwise a binary model choice between A and B."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    instructions = cascade_params["instructions"]["arbiter"]
    query_cols = [c for c in ("query_id", "text", "prompt_text") if c in queries_df.columns]
    merged = (
        queries_df[query_cols]
        .merge(path_a_df, on="query_id", how="left")
        .merge(path_b_df, on="query_id", how="left")
    )
    merged = merged.astype(object).where(merged.notna(), None)

    def _arbitrate_row(row: pd.Series) -> Dict[str, Any]:
        decision = _decide(row, chooser, option_texts, instructions)
        errors = []
        if row["path_a_error"]:
            errors.append(f"A: {row['path_a_error']}")
        if row["path_b_error"]:
            errors.append(f"B: {row['path_b_error']}")
        if decision.get("arbiter_error"):
            errors.append(f"arbiter: {decision['arbiter_error']}")
        out = row.to_dict()
        out.update(
            {
                "final_code": decision["final_code"],
                "final_conf": decision["final_conf"],
                "winner": decision["winner"],
                "stopping_reason": decision["stopping_reason"],
                "arbiter_used": decision["arbiter_used"],
                "arbiter_probs": decision.get("arbiter_probs"),
                "model_calls": int(row["model_calls_a"] or 0)
                + int(row["model_calls_b"] or 0)
                + decision.get("arbiter_calls", 0),
                "tokens": int(row.get("tokens_a") or 0)
                + int(row.get("tokens_b") or 0)
                + decision.get("arbiter_tokens", 0),
                "latency_ms": float(row["latency_ms_a"] or 0.0)
                + float(row["latency_ms_b"] or 0.0)
                + decision.get("arbiter_latency", 0.0),
                "error": "; ".join(errors) if errors else None,
            }
        )
        return out

    result = pd.DataFrame(_map_queries(_arbitrate_row, merged, chooser.max_concurrency))
    logger.info(
        f"Arbitration: {result['winner'].value_counts().to_dict()}"
    )
    return result


# ============================================================================
# Output formatting
# ============================================================================

CORE_COLUMNS = [
    "query_id", "query", "predicted_code", "predicted_label",
    "predicted_level", "score", "path", "stopping_reason",
]
CASCADE_COLUMNS = [
    "code_a", "conf_a", "code_b", "conf_b", "agreed", "arbiter_used",
    "winner", "arbiter_probs", "candidates_b", "model_calls", "tokens", "latency_ms", "error",
]


def format_cascade_predictions(
    arbitrated_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Shape the cascade output like ``inference_predictions_df`` plus cascade columns."""
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    levels = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    df = arbitrated_df.copy()
    df["query"] = df["text"]
    df["predicted_code"] = df["final_code"]
    df["predicted_label"] = df["final_code"].map(lambda c: labels.get(c) if c else None)
    df["predicted_level"] = df["final_code"].map(
        lambda c: int(levels[c]) if c in levels else None
    )
    df["score"] = df["final_conf"]
    df["path"] = df["path_a"]
    df["agreed"] = df["winner"] == "agree"
    out = df[CORE_COLUMNS + CASCADE_COLUMNS]
    return out.astype(object).where(out.notna(), None)


# ============================================================================
# Model loading
# ============================================================================


def build_cascade_settings(
    cascade_params: Dict[str, Any],
    taxonomy_key: Optional[str],
    taxonomy_profiles: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fill {taxonomy}/{subject} in the cascade instructions for this taxonomy."""
    return apply_profile(cascade_params, resolve_profile(taxonomy_key, taxonomy_profiles))


def load_choosers(
    cascade_params: Dict[str, Any],
    choice_backends: Dict[str, Any],
) -> Tuple[Chooser, Chooser, Chooser]:
    """Build the (topdown, bottomup, arbiter) backends once per run."""
    return load_step_choosers(cascade_params.get("steps") or {}, choice_backends)
