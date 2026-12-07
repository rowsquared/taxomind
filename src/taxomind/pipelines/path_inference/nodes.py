"""
LLM path choice: retrieve candidate root-to-leaf paths, let the LLM pick a path
and how deep along it the record's information supports.

1. Every leaf defines one path (its ancestor chain from the top level).
2. Each node's similarity to the query is the mean cosine similarity over its
   embedding views (``node_views``, e.g. label, definition and examples; views a
   node lacks are skipped). A path combines its nodes' similarities
   (``path_scoring``: mean, max or leaf only); the ``top_k`` best paths are
   candidates.
3. One LLM call shows the labeled record fields and the numbered candidate
   paths, and asks for the path number, the deepest supported level on it and a
   confidence. The prediction is the path's node at that level, so a record with
   too little detail gets a broader code instead of a guessed leaf.

With a Laya backend (``type: laya``) step 3 is one Laya choice over the candidate
paths instead. Each node gets the summed probability of the candidate paths through
it; the chain follows the most probable child per level, and the prediction is the
deepest node whose probability mass is at least ``stop_threshold``.

Nothing here depends on a specific taxonomy: structure comes from
``parentCode`` / ``isLeaf``, levels are positions along each path, and the
wording comes from ``taxonomy_profiles``.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from taxomind.pipelines.cascade_inference.nodes import (
    _clean_text,
    _map_queries,
    _normalize,
    leaf_codes,
)
from taxomind.utils.choosers import load_backend
from taxomind.utils.llm_chooser import LLMChooser, clamp_confidence
from taxomind.utils.prompting import apply_profile, query_prompt_text, resolve_profile

logger = logging.getLogger(__name__)

PATH_SCORING = ("mean", "max", "leaf")


class PathAnswer(BaseModel):
    """The model's pick: a candidate path and how deep along it to go."""

    model_config = ConfigDict(extra="forbid")

    path: int = Field(description="Number of the chosen candidate path.")
    level: int = Field(description="Deepest level of that path supported by the record (1 = broadest).")
    confidence: float = Field(description="Confidence that the category at that level is correct, 0 to 1.")


# ============================================================================
# Paths and retrieval
# ============================================================================


def build_taxonomy_paths(
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
) -> List[List[str]]:
    """One path per leaf: codes from the top level down to the leaf."""
    parent: Dict[str, Optional[str]] = {}
    for code, p in zip(taxonomy_df["code"], taxonomy_df["parentCode"]):
        parent[code] = None if (p is None or pd.isna(p) or str(p).strip() == "") else str(p)
    level = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))

    paths = []
    for leaf in sorted(leaf_codes(taxonomy_df, taxonomy_graph), key=lambda c: (level.get(c, 0), c)):
        chain, current, seen = [], leaf, set()
        while current is not None and current in level and current not in seen:
            seen.add(current)
            chain.append(current)
            current = parent.get(current)
        paths.append(list(reversed(chain)))
    return paths


def _path_matrix(paths: List[List[str]], code_to_pos: Dict[str, int]) -> np.ndarray:
    """(n_paths, max_depth) matrix of node positions, -1 padded."""
    depth = max((len(p) for p in paths), default=0)
    matrix = np.full((len(paths), depth), -1, dtype=np.int64)
    for i, path in enumerate(paths):
        for j, code in enumerate(path):
            matrix[i, j] = code_to_pos[code]
    return matrix


def node_view_matrix(
    taxonomy_df: pd.DataFrame,
    columns: List[str],
    code_to_pos: Dict[str, int],
) -> np.ndarray:
    """(n_views, n_nodes, dim) unit vectors, rows ordered by ``code_to_pos``.

    A node without a vector for a view (missing or empty) gets a NaN row, so it is
    skipped for that view instead of counting as zero similarity.
    """
    missing = [c for c in columns if c not in taxonomy_df.columns]
    if missing:
        raise ValueError(f"path_choice.node_views: taxonomy has no column(s) {missing}")
    dim = None
    views = []
    for col in columns:
        vecs: Dict[int, np.ndarray] = {}
        for code, v in zip(taxonomy_df["code"], taxonomy_df[col]):
            if code not in code_to_pos or v is None:
                continue
            arr = np.asarray(v, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(arr)) if arr.size else 0.0
            if norm == 0.0:
                continue
            vecs[code_to_pos[code]] = arr / norm
            dim = arr.size
        views.append(vecs)
    if dim is None:
        raise ValueError(f"path_choice.node_views {columns}: no embeddings found")
    out = np.full((len(columns), len(code_to_pos), dim), np.nan, dtype=np.float32)
    for i, vecs in enumerate(views):
        for pos, vec in vecs.items():
            out[i, pos] = vec
    return out


def score_paths(
    query_vec: Any,
    path_matrix: np.ndarray,
    embeddings: np.ndarray,
    method: str = "mean",
) -> np.ndarray:
    """Similarity of each path to the query from its nodes' cosine similarities.

    ``embeddings`` is (n_nodes, dim) for one view, or (n_views, n_nodes, dim);
    with several views a node's similarity is the mean over the views it has.
    """
    if method not in PATH_SCORING:
        raise ValueError(f"path_scoring must be one of {PATH_SCORING}, got {method!r}")
    q = _normalize(query_vec)
    if embeddings.ndim == 3:
        with np.errstate(invalid="ignore"):
            per_view = embeddings @ q
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            node_sims = np.nanmean(per_view, axis=0)
        node_sims = np.nan_to_num(node_sims, nan=-1.0)
    else:
        node_sims = embeddings @ q
    mask = path_matrix >= 0
    sims = np.where(mask, node_sims[np.clip(path_matrix, 0, None)], np.nan)
    if method == "mean":
        return np.nanmean(sims, axis=1)
    if method == "max":
        return np.nanmax(sims, axis=1)
    last = mask.sum(axis=1) - 1
    return sims[np.arange(len(sims)), last]


# ============================================================================
# Prompt
# ============================================================================


def _node_notes(
    code: str,
    labels: Dict[str, str],
    reference: Dict[str, Dict[str, Any]],
    n_positive: int,
    n_negative: int,
) -> List[str]:
    ref = reference.get(code) or {}
    lines = [f"- {labels.get(code) or code}: {ref.get('short_definition') or ''}".rstrip(": ")]
    pos = [p for p in (ref.get("positive_examples") or [])][:n_positive]
    if pos:
        lines.append("  e.g. " + "; ".join(pos))
    negs = list(zip(ref.get("negative_examples") or [], ref.get("negative_example_codes") or []))[:n_negative]
    if negs:
        lines.append("  not: " + "; ".join(f"{t} (→ {labels.get(c) or c})" for t, c in negs))
    return lines


def build_path_prompt(
    record_text: str,
    candidates: List[List[str]],
    labels: Dict[str, str],
    definitions: Optional[Dict[str, str]] = None,
    reference: Optional[Dict[str, Dict[str, Any]]] = None,
    n_positive: int = 3,
    n_negative: int = 2,
) -> str:
    """User message: labeled record, numbered paths, then notes on each node once.

    ``reference`` (code -> short_definition / positive_examples / negative_examples /
    negative_example_codes) replaces ``definitions`` when given.
    """
    lines = []
    for i, path in enumerate(candidates, start=1):
        steps = " > ".join(f"[{j}] {labels.get(code) or code}" for j, code in enumerate(path, start=1))
        lines.append(f"{i}. {steps}")
    parts = [
        "Record:",
        record_text.strip(),
        "",
        "Candidate paths (level number in brackets, broadest first):",
        *lines,
    ]
    seen: List[str] = []
    for path in candidates:
        for code in path:
            if code not in seen:
                seen.append(code)
    if reference:
        notes = [line for code in seen for line in _node_notes(code, labels, reference, n_positive, n_negative)]
        shown = ["definition"] + (["example records"] if n_positive > 0 else []) + (
            ["records that belong elsewhere"] if n_negative > 0 else []
        )
        parts += ["", f"Category notes ({', '.join(shown)}):", *notes]
    elif definitions:
        described = [code for code in seen if definitions.get(code)]
        if described:
            parts += ["", "Category definitions:"]
            parts += [f"- {labels.get(code) or code}: {definitions[code]}" for code in described]
    parts += [
        "",
        f"Answer with the path number (1 to {len(candidates)}), the deepest level of that path "
        "supported by the record, and your confidence.",
    ]
    return "\n".join(parts)


def load_reference_text(reference_dir: str, taxonomy_key: str) -> Dict[str, Dict[str, Any]]:
    """code -> reference text from an ``enrich_taxonomy_contrastive`` parquet."""
    path = Path(reference_dir) / f"{taxonomy_key}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `kedro run --pipeline=enrich_taxonomy_contrastive "
            f"--params=taxonomy_key={taxonomy_key}` or set path_choice.option_text to label_definition"
        )
    df = pd.read_parquet(path)
    keep = ["short_definition", "positive_examples", "negative_examples", "negative_example_codes"]
    out = {}
    for rec in df.to_dict("records"):
        if rec.get("error"):
            continue
        out[str(rec["code"])] = {
            k: (list(rec[k]) if k != "short_definition" and rec.get(k) is not None else rec.get(k))
            for k in keep
        }
    return out


# ============================================================================
# Probability-mass stopping (Laya)
# ============================================================================


def mass_chain(candidates: List[List[str]], probs: List[float]) -> List[Tuple[str, float]]:
    """Most probable chain of nodes with each node's summed path probability.

    At each level the child with the largest mass (sum of probabilities of the
    candidate paths through it) is followed, starting from the best level-1 node.
    """
    mass: Dict[Tuple[str, ...], float] = {}
    for path, p in zip(candidates, probs):
        for d in range(1, len(path) + 1):
            mass[tuple(path[:d])] = mass.get(tuple(path[:d]), 0.0) + float(p)
    chain: List[Tuple[str, float]] = []
    prefix: Tuple[str, ...] = ()
    while True:
        children = [(k, m) for k, m in mass.items() if len(k) == len(prefix) + 1 and k[: len(prefix)] == prefix]
        if not children:
            return chain
        best, m = max(children, key=lambda km: (round(km[1], 12), -candidates_index(candidates, km[0])))
        chain.append((best[-1], m))
        prefix = best


def candidates_index(candidates: List[List[str]], prefix: Tuple[str, ...]) -> int:
    """Rank of the first candidate path starting with ``prefix`` (ties go to the better-retrieved)."""
    for i, path in enumerate(candidates):
        if tuple(path[: len(prefix)]) == prefix:
            return i
    return len(candidates)


def stop_depth(masses: List[float], threshold: float) -> int:
    """Deepest depth (1-based) whose mass is >= threshold; at least 1."""
    depth = 1
    for d, m in enumerate(masses, start=1):
        if m >= threshold:
            depth = d
        else:
            break
    return depth


# ============================================================================
# Nodes
# ============================================================================


def build_path_settings(
    path_params: Dict[str, Any],
    taxonomy_key: Optional[str],
    taxonomy_profiles: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fill {taxonomy}/{subject} in the instructions; load reference text if asked for."""
    profile = resolve_profile(taxonomy_key, taxonomy_profiles)
    settings = apply_profile(path_params, profile)
    if "laya_instructions" in settings:
        settings["laya_instructions"] = apply_profile(
            {"instructions": settings["laya_instructions"]}, profile
        )["instructions"]
    if settings.get("option_text") == "contrastive":
        settings["reference"] = load_reference_text(
            settings.get("reference_dir", "data/03_primary/taxonomies/contrastive"), taxonomy_key
        )
    return settings


def load_path_chooser(path_params: Dict[str, Any], choice_backends: Dict[str, Any]) -> Any:
    """Build the backend named in ``path_choice.backend`` (llm, or laya with mass stopping)."""
    name = path_params.get("backend")
    config = (choice_backends or {}).get(name) or {}
    if config.get("type") not in ("llm", "laya"):
        raise ValueError(
            f"path_choice.backend = {name!r} must name a `type: llm` or `type: laya` backend in choice_backends"
        )
    return load_backend(name, choice_backends)


def choose_paths(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: Any,
    path_settings: Dict[str, Any],
) -> pd.DataFrame:
    """Retrieve top-K paths per query, then pick a path and a depth.

    LLM backends (``ask``) return path + level directly. Laya backends (``choose``)
    give probabilities over the paths; the depth comes from probability-mass
    stopping (``stop_threshold``), and ``level_masses`` keeps the chain's masses so
    other thresholds can be evaluated without rerunning.
    """
    top_k = int(path_settings["top_k"])
    method = path_settings.get("path_scoring", "mean")
    system = str(path_settings["instructions"]).strip()
    reference = path_settings.get("reference") if path_settings.get("option_text") == "contrastive" else None
    n_pos = int(path_settings.get("n_positive_shown", 3))
    n_neg = int(path_settings.get("n_negative_shown", 2))
    use_laya = not hasattr(chooser, "ask")
    laya_instructions = str(path_settings.get("laya_instructions") or system).strip()
    threshold = float(path_settings.get("stop_threshold", 0.5))
    labels = {c: (_clean_text(l) or str(c)) for c, l in zip(taxonomy_df["code"], taxonomy_df["label"])}
    level_of = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    definitions = None
    if path_settings.get("option_text", "label_definition") == "label_definition" and "definition" in taxonomy_df.columns:
        max_chars = int(path_settings.get("definition_max_chars", 150))
        definitions = {
            c: _clean_text(d)[:max_chars]
            for c, d in zip(taxonomy_df["code"], taxonomy_df["definition"])
            if _clean_text(d)
        }

    paths = build_taxonomy_paths(taxonomy_df, taxonomy_graph)
    code_to_pos = retrieval_index["code_to_pos"]
    matrix = _path_matrix(paths, code_to_pos)
    views = path_settings.get("node_views")
    embeddings = (
        node_view_matrix(taxonomy_df, list(views), code_to_pos) if views
        else retrieval_index["embeddings"]
    )

    def _choose(query: pd.Series) -> Dict[str, Any]:
        record = query_prompt_text(query)
        scores = score_paths(query["embedding"], matrix, embeddings, method)
        order = np.argsort(-scores, kind="stable")[:top_k]
        candidates = [paths[i] for i in order]
        row: Dict[str, Any] = {
            "query_id": query["query_id"],
            "predicted_code": None,
            "predicted_level": None,
            "chosen_path": None,
            "chosen_depth": None,
            "confidence": None,
            "conf_source": None,
            "candidates": [{"path": paths[i], "score": float(scores[i])} for i in order],
            "model_calls": 0,
            "tokens": 0,
            "latency_ms": 0.0,
            "error": None,
            "level_masses": None,
        }
        if not record:
            row["error"] = "empty_query"
            return row
        if not candidates:
            row["error"] = "no_candidates"
            return row

        if use_laya:
            return _choose_laya(record, candidates, row)
        prompt = build_path_prompt(record, candidates, labels, definitions, reference, n_pos, n_neg)
        reply = chooser.ask(system, prompt, PathAnswer)
        row.update(model_calls=1, tokens=reply.tokens, latency_ms=reply.latency_ms)
        if reply.answer is None:
            row["error"] = reply.error or "invalid_output"
            return row
        answer = reply.answer
        if not 1 <= answer.path <= len(candidates):
            row["error"] = f"invalid_path: {answer.path}"
            return row
        path = candidates[answer.path - 1]
        if not 1 <= answer.level <= len(path):
            row["error"] = f"invalid_level: {answer.level} (path has {len(path)} levels)"
            return row
        code = path[answer.level - 1]
        row.update(
            predicted_code=code,
            predicted_level=int(level_of[code]),
            chosen_path=path,
            chosen_depth=int(answer.level),
            confidence=clamp_confidence(answer.confidence),
            conf_source="self_reported",
        )
        return row

    def _laya_option(path: List[str]) -> str:
        text = " > ".join(labels.get(c) or c for c in path)
        if reference:
            leaf_def = (reference.get(path[-1]) or {}).get("short_definition")
            if leaf_def:
                text += f": {leaf_def[: int(path_settings.get('laya_definition_chars', 120))]}"
        return text

    def _choose_laya(record: str, candidates: List[List[str]], row: Dict[str, Any]) -> Dict[str, Any]:
        options = {str(i): _laya_option(p) for i, p in enumerate(candidates, start=1)}
        result = chooser.choose(record, options, laya_instructions)
        row.update(model_calls=int(bool(result.model_called)), tokens=result.tokens, latency_ms=result.latency_ms)
        if result.error or not result.probs:
            row["error"] = result.error or "no_probabilities"
            return row
        probs = [float(result.probs.get(str(i), 0.0)) for i in range(1, len(candidates) + 1)]
        chain = mass_chain(candidates, probs)
        masses = [m for _, m in chain]
        depth = stop_depth(masses, threshold)
        code = chain[depth - 1][0]
        row.update(
            predicted_code=code,
            predicted_level=int(level_of[code]),
            chosen_path=[c for c, _ in chain],
            chosen_depth=depth,
            confidence=float(masses[depth - 1]),
            conf_source="laya_mass",
            level_masses=[round(m, 6) for m in masses],
        )
        return row

    rows = _map_queries(_choose, queries_embedded_df, getattr(chooser, "max_concurrency", 1))
    result = pd.DataFrame(rows)
    errors = int(result["error"].notna().sum()) if len(result) else 0
    logger.info(
        f"Path choice: {len(result)} queries, top_k={top_k}, scoring={method}, "
        f"views={views or 'label'}, errors={errors}"
    )
    return result


PATH_CORE_COLUMNS = [
    "query_id", "query", "predicted_code", "predicted_label",
    "predicted_level", "score", "path", "stopping_reason",
]
PATH_EXTRA_COLUMNS = [
    "chosen_path", "chosen_depth", "conf_source", "candidates",
    "model_calls", "tokens", "latency_ms", "error", "level_masses",
]


def format_path_predictions(
    path_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Shape the output like ``inference_predictions_df`` plus path-choice columns."""
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    levels = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    df = queries_df[["query_id", "text"]].merge(path_df, on="query_id", how="left")
    if "level_masses" not in df.columns:
        df["level_masses"] = None
    df = df.astype(object).where(df.notna(), None)
    df["query"] = df["text"]
    df["predicted_label"] = df["predicted_code"].map(lambda c: labels.get(c) if c else None)
    df["score"] = df["confidence"]
    df["path"] = df.apply(
        lambda r: [
            {"level": int(levels[c]), "code": c, "label": labels.get(c)}
            for c in (r["chosen_path"] or [])[: int(r["chosen_depth"] or 0)]
        ],
        axis=1,
    )
    df["stopping_reason"] = df.apply(
        lambda r: "model_error" if r["error"] else (
            "leaf" if r["chosen_path"] and r["chosen_depth"] == len(r["chosen_path"]) else "stopped_early"
        ),
        axis=1,
    )
    out = df[PATH_CORE_COLUMNS + PATH_EXTRA_COLUMNS]
    return out.astype(object).where(out.notna(), None)
