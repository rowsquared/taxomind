"""
Contrastive taxonomy enrichment: short definitions plus positive and hard-negative
examples written by an LLM (e.g. Claude Sonnet), for any hierarchical taxonomy.

For each node:

1. **Neighbours.** Its most similar nodes *at the same level* by embedding (mean
   of the label / definition / examples views it has), excluding itself. Among the
   top ``pool`` by similarity, at most ``max_siblings`` share its parent and at
   least ``min_other_branch`` come from a different top-level branch when there are
   any, so the confusable categories in far-away parts of the tree (Cooks vs
   Chefs vs Bakers) are included, not just siblings.
2. **One LLM call** with the node's path, definition, task examples and children,
   and the neighbours' paths and definitions. It returns a validated
   ``NodeEnrichment``: a short definition, positive examples written like real
   records, and negative examples that each belong to one named neighbour.
3. Negatives that name a code outside the neighbour list are dropped.

The output is one row per node with list columns, written as parquet.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from taxomind.utils.choosers import load_backend
from taxomind.utils.prompting import resolve_profile

logger = logging.getLogger(__name__)

DEFAULT_VIEWS = ["embedding_label", "embedding_definition", "embedding_examples"]


class NegativeExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="A short record that belongs to the neighbour, not to this category.")
    belongs_to: str = Field(description="Code of the neighbouring category the record belongs to.")


class NodeEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    short_definition: str = Field(description="One sentence that says what the category covers and what sets it apart.")
    positive_examples: List[str] = Field(description="Short records that belong to this category.")
    negative_examples: List[NegativeExample] = Field(description="Short records that belong to a neighbour instead.")


SYSTEM_PROMPT = """You write reference material for coders who classify records into the hierarchical taxonomy {taxonomy}, according to {subject}.

For one category you get its path in the taxonomy, its official text and the most similar categories elsewhere in the taxonomy. Write:

1. short_definition: one plain sentence (at most {definition_words} words) saying what the category covers, phrased to set it apart from the similar categories. No codes, no cross-references.
2. positive_examples: {n_positive} records that belong to this category, written the way real records look: short (2 to 10 words), informal, varied wording, mostly without the category's own label words. Cover different typical cases.{non_leaf_rule}
3. negative_examples: {n_negative} records that a coder could easily confuse with this category but that belong to one of the similar categories. Each must clearly belong to the neighbour you name in belongs_to (use its code exactly as given), and should differ from this category in the detail that matters (the task, the product, the setting or the level of responsibility). Spread them over different neighbours, preferring the most confusable ones.

Write examples in the language of the category text. Do not copy the official examples word for word."""

NON_LEAF_RULE = (
    " This category has subcategories: include at least {n_vague} records that clearly belong here"
    " but are too vague to place in a single subcategory."
)


# ============================================================================
# Neighbours
# ============================================================================


def _unit(v: Any) -> Optional[np.ndarray]:
    if v is None:
        return None
    arr = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(arr)) if arr.size else 0.0
    return arr / n if n else None


def node_vectors(taxonomy_df: pd.DataFrame, views: List[str]) -> np.ndarray:
    """One unit vector per row: mean of the unit vectors of the views it has."""
    cols = [c for c in views if c in taxonomy_df.columns]
    if not cols:
        raise ValueError(f"taxonomy has none of the embedding columns {views}")
    rows = []
    for _, r in taxonomy_df[cols].iterrows():
        vecs = [u for u in (_unit(r[c]) for c in cols) if u is not None]
        rows.append(_unit(np.mean(vecs, axis=0)) if vecs else None)
    dim = next((v.size for v in rows if v is not None), None)
    if dim is None:
        raise ValueError("no node has an embedding")
    return np.vstack([v if v is not None else np.zeros(dim, np.float32) for v in rows])


def _ancestors(taxonomy_df: pd.DataFrame) -> Dict[str, List[str]]:
    """code -> [root, ..., parent, code]."""
    parent = {
        c: (None if p is None or pd.isna(p) or str(p).strip() == "" else str(p))
        for c, p in zip(taxonomy_df["code"], taxonomy_df["parentCode"])
    }
    out = {}
    for code in parent:
        chain, cur, seen = [], code, set()
        while cur is not None and cur in parent and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = parent[cur]
        out[code] = list(reversed(chain))
    return out


def select_neighbours(
    taxonomy_df: pd.DataFrame,
    n_neighbours: int = 6,
    pool: int = 25,
    max_siblings: int = 2,
    min_other_branch: int = 2,
    views: Optional[List[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """code -> neighbours [{code, similarity, shared_levels}], most similar first.

    ``shared_levels`` is how many levels of the path the two nodes share (0 =
    different top-level branch, level-1 = siblings).
    """
    df = taxonomy_df.reset_index(drop=True)
    vecs = node_vectors(df, views or DEFAULT_VIEWS)
    anc = _ancestors(df)
    codes = df["code"].tolist()
    levels = df["level"].astype(int).tolist()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for level in sorted(set(levels)):
        idx = [i for i, l in enumerate(levels) if l == level]
        sims = vecs[idx] @ vecs[idx].T
        for a, i in enumerate(idx):
            me = anc[codes[i]]
            order = [b for b in np.argsort(-sims[a], kind="stable") if idx[b] != i][:pool]
            cands = []
            for b in order:
                other = anc[codes[idx[b]]]
                shared = 0
                while shared < min(len(me), len(other)) and me[shared] == other[shared]:
                    shared += 1
                cands.append({"code": codes[idx[b]], "similarity": float(sims[a, b]), "shared_levels": shared})
            sibling_level = level - 1
            chosen: List[Dict[str, Any]] = []
            far = [c for c in cands if c["shared_levels"] == 0]
            for c in far[:min_other_branch] if level > 1 else []:
                chosen.append(c)
            siblings = 0
            for c in cands:
                if len(chosen) >= n_neighbours:
                    break
                if c in chosen:
                    continue
                is_sibling = level > 1 and c["shared_levels"] == sibling_level
                if is_sibling and siblings >= max_siblings:
                    continue
                siblings += is_sibling
                chosen.append(c)
            out[codes[i]] = sorted(chosen, key=lambda c: -c["similarity"])
    return out


# ============================================================================
# Prompt
# ============================================================================


def _text(v: Any, max_chars: Optional[int] = None) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = " ".join(str(v).split()) if "\n" not in str(v) else "; ".join(
        x.strip() for x in str(v).splitlines() if x.strip()
    )
    return s[:max_chars] if max_chars else s


def build_node_prompt(
    code: str,
    df: pd.DataFrame,
    anc: Dict[str, List[str]],
    children: Dict[str, List[str]],
    neighbours: List[Dict[str, Any]],
    max_chars: int = 400,
) -> str:
    row = df.loc[code]
    label = lambda c: _text(df.at[c, "label"]) or c  # noqa: E731
    path = " > ".join(label(c) for c in anc[code])
    lines = [
        f"Category {code} (level {int(row['level'])}): {label(code)}",
        f"Path: {path}",
        f"Official definition: {_text(row.get('definition_clean') or row.get('definition'), max_chars) or '(none)'}",
    ]
    tasks = _text(row.get("examples_clean") or row.get("examples"), max_chars)
    if tasks:
        lines.append(f"Official examples / tasks: {tasks}")
    kids = children.get(code) or []
    if kids:
        lines.append("Subcategories: " + "; ".join(label(c) for c in kids[:20]) + (" …" if len(kids) > 20 else ""))
    lines += ["", "Similar categories (for the negative examples):"]
    for n in neighbours:
        c = n["code"]
        npath = " > ".join(label(x) for x in anc[c])
        lines.append(f"- {c}: {npath}")
        d = _text(df.at[c, "definition_clean"] if "definition_clean" in df.columns else df.at[c, "definition"], 250)
        if d:
            lines.append(f"  {d}")
    return "\n".join(lines)


# ============================================================================
# Node
# ============================================================================


def _load_partition(partitions: Dict[str, Callable[[], pd.DataFrame]], key: str) -> pd.DataFrame:
    if key not in partitions:
        raise ValueError(f"taxonomy {key!r} not found; available: {sorted(partitions)}")
    loader = partitions[key]
    return loader() if callable(loader) else loader


def enrich_taxonomy_contrastive(
    taxonomy_index: Dict[str, Callable[[], pd.DataFrame]],
    taxonomy_key: str,
    params: Dict[str, Any],
    choice_backends: Dict[str, Any],
    taxonomy_profiles: Optional[Dict[str, Any]] = None,
    chooser: Any = None,
) -> Dict[str, pd.DataFrame]:
    """Generate short definitions and positive / hard-negative examples per node."""
    df = _load_partition(taxonomy_index, taxonomy_key).copy()
    df["code"] = df["code"].astype(str)
    neighbours = select_neighbours(
        df,
        n_neighbours=int(params.get("n_neighbours", 6)),
        pool=int(params.get("pool", 25)),
        max_siblings=int(params.get("max_siblings", 2)),
        min_other_branch=int(params.get("min_other_branch", 2)),
        views=params.get("views"),
    )
    anc = _ancestors(df)
    children: Dict[str, List[str]] = {}
    for c, p in zip(df["code"], df["parentCode"]):
        if p is not None and not pd.isna(p) and str(p).strip():
            children.setdefault(str(p), []).append(c)
    by_code = df.set_index("code", drop=False)

    profile = resolve_profile(taxonomy_key, taxonomy_profiles)
    n_pos, n_neg = int(params.get("n_positive", 6)), int(params.get("n_negative", 4))
    n_vague = int(params.get("n_vague", 2))

    def system_for(code: str) -> str:
        rule = NON_LEAF_RULE.format(n_vague=n_vague) if children.get(code) else ""
        return SYSTEM_PROMPT.format(
            taxonomy=profile["taxonomy"], subject=profile["subject"],
            definition_words=int(params.get("definition_words", 30)),
            n_positive=n_pos, n_negative=n_neg, non_leaf_rule=rule,
        )

    # Resume: keep rows of a previous run that have no error.
    previous: Dict[str, Dict[str, Any]] = {}
    resume_dir = params.get("resume_from")
    if resume_dir and (Path(resume_dir) / f"{taxonomy_key}.parquet").exists():
        prev = pd.read_parquet(Path(resume_dir) / f"{taxonomy_key}.parquet")
        previous = {r["code"]: r for r in prev.to_dict("records") if not r.get("error")}
        logger.info(f"Resuming: {len(previous)} nodes already done")

    todo = [c for c in df["code"] if c not in previous]
    if params.get("codes"):
        codes = params["codes"]
        # CLI-friendly: "5120 9112" (kedro --params splits on commas)
        wanted = set(str(codes).replace(";", " ").split()) if isinstance(codes, str) else {str(c) for c in codes}
        todo = [c for c in todo if c in wanted]
    if params.get("limit") is not None:
        todo = todo[: int(params["limit"])]

    if chooser is None:
        chooser = load_backend(params["backend"], choice_backends)
    description = chooser.describe() if hasattr(chooser, "describe") else {}

    def run(code: str) -> Dict[str, Any]:
        nbrs = neighbours.get(code, [])
        prompt = build_node_prompt(code, by_code, anc, children, nbrs, int(params.get("max_chars", 400)))
        reply = chooser.ask(system_for(code), prompt, NodeEnrichment)
        row: Dict[str, Any] = {
            "code": code,
            "neighbour_codes": [n["code"] for n in nbrs],
            "neighbour_similarity": [round(n["similarity"], 4) for n in nbrs],
            "neighbour_shared_levels": [int(n["shared_levels"]) for n in nbrs],
            "short_definition": None,
            "positive_examples": [],
            "negative_examples": [],
            "negative_example_codes": [],
            "dropped_negatives": 0,
            "tokens": reply.tokens,
            "error": None,
        }
        if reply.answer is None:
            row["error"] = reply.error or "invalid_output"
            return row
        ans: NodeEnrichment = reply.answer
        allowed = set(row["neighbour_codes"])
        negs = [n for n in ans.negative_examples if n.belongs_to.strip() in allowed and n.text.strip()]
        row.update(
            short_definition=ans.short_definition.strip(),
            positive_examples=[p.strip() for p in ans.positive_examples if p.strip()],
            negative_examples=[n.text.strip() for n in negs],
            negative_example_codes=[n.belongs_to.strip() for n in negs],
            dropped_negatives=len(ans.negative_examples) - len(negs),
        )
        if not row["positive_examples"]:
            row["error"] = "no_positive_examples"
        return row

    started = time.time()
    workers = max(1, int(getattr(chooser, "max_concurrency", 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool_:
        fresh = list(pool_.map(run, todo))
    fresh_by_code = {r["code"]: r for r in fresh}

    meta = df[["code", "level", "label", "parentCode"] + [c for c in ("isLeaf", "definition") if c in df.columns]]
    rows = []
    for rec in meta.to_dict("records"):
        gen = fresh_by_code.get(rec["code"]) or previous.get(rec["code"])
        if gen is None:
            continue
        gen = {k: v for k, v in gen.items() if k not in rec}
        rows.append({**rec, "path_labels": " > ".join(_text(by_code.at[c, "label"]) for c in anc[rec["code"]]), **gen})
    out = pd.DataFrame(rows)
    out["taxonomyKey"] = taxonomy_key
    out["generator"] = description.get("model") or params.get("backend")

    errors = int(out["error"].notna().sum()) if len(out) else 0
    logger.info(
        f"Contrastive enrichment {taxonomy_key}: {len(fresh)} generated, {len(previous)} reused, "
        f"{errors} errors, {time.time() - started:.0f}s, input tokens "
        f"{getattr(chooser, 'prompt_tokens', 0)}, output tokens {getattr(chooser, 'completion_tokens', 0)}"
    )
    return {taxonomy_key: out}
