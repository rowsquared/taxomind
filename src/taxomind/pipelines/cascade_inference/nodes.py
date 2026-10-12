"""
Hybrid cascade inference nodes (Laya).

Path A walks the taxonomy top-down with one Laya choice per level.
Path B retrieves top-K leaves by embedding similarity and lets Laya pick one.
A Laya arbiter resolves disagreements. All logic is taxonomy-agnostic:
structure comes from ``parentCode`` / ``isLeaf``, never from code formats.

Spec: docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import logging

import numpy as np
import pandas as pd

from taxomind.utils.laya_utils import LayaChooser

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
    """Map each code to the description shown to Laya as a choice option."""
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


def _log_over_length(chooser: LayaChooser, before: int, step: str) -> None:
    added = chooser.over_length - before
    if added > 0:
        logger.warning(
            f"{step}: {added} Laya inputs likely exceed max_len={chooser.max_len} "
            "and were truncated"
        )


# ============================================================================
# Path A: Laya top-down
# ============================================================================


def route_topdown_laya(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: LayaChooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Descend from the root with one Laya choice per level until a leaf."""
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

    rows = []
    for _, query in queries_embedded_df.iterrows():
        current = ROOT
        path: List[Dict[str, Any]] = []
        calls = 0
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
                query["text"],
                {code: option_texts[code] for code in children},
                instructions,
            )
            calls += int(result.model_called)
            latency += result.latency_ms
            if result.error:
                error = result.error
                break
            path.append(
                {
                    "level": int(level_of[result.code]),
                    "code": result.code,
                    "prob": float(result.probs.get(result.code, 1.0)),
                    "narrowed": narrowed,
                }
            )
            current = result.code
            if current in leaves:
                break

        rows.append(
            {
                "query_id": query["query_id"],
                "code_a": None if current == ROOT else current,
                "conf_a": path[-1]["prob"] if path else None,
                "path_a": path,
                "laya_calls_a": calls,
                "latency_ms_a": latency,
                "path_a_error": error,
            }
        )

    _log_over_length(chooser, over_before, "Path A")
    logger.info(f"Path A routed {len(rows)} queries")
    return pd.DataFrame(rows)


# ============================================================================
# Path B: retrieval -> Laya
# ============================================================================


def retrieve_and_choose_laya(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: LayaChooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Retrieve top-K leaves by label similarity, then one flat Laya choice."""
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

    rows = []
    for _, query in queries_embedded_df.iterrows():
        candidates = top_by_similarity(query["embedding"], leaves, retrieval_index, top_k)
        result = chooser.choose(
            query["text"],
            {code: option_texts[code] for code, _ in candidates},
            instructions,
        )
        rows.append(
            {
                "query_id": query["query_id"],
                "code_b": result.code,
                "conf_b": (
                    float(result.probs.get(result.code, 1.0)) if result.code else None
                ),
                "candidates_b": [{"code": c, "sim": s} for c, s in candidates],
                "laya_calls_b": int(result.model_called),
                "latency_ms_b": result.latency_ms,
                "path_b_error": result.error,
            }
        )

    _log_over_length(chooser, over_before, "Path B")
    logger.info(f"Path B classified {len(rows)} queries (top_k={top_k})")
    return pd.DataFrame(rows)
