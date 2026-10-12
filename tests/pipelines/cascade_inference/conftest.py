"""Synthetic, deliberately non-ISCO taxonomy with uneven depth and a wide node."""

import numpy as np
import pandas as pd
import pytest

from taxomind.pipelines.inference.nodes import build_retrieval_index, load_taxonomy_graph

DIM = 16


def _rows():
    rows = [
        ("A", 1, "", "Alpha", "Alpha things", False),
        ("A1", 2, "A", "Alpha one", "First alpha", True),
        ("A2", 2, "A", "Alpha two", float("nan"), True),
        ("B", 1, "", "Beta", "", False),
        ("B1", 2, "B", "Beta one", "Wide beta group", False),
        ("B2", 2, "B", "Beta two", "Narrow beta group", False),
        ("B2_0", 3, "B2", "Beta two only", "Single child", True),
    ]
    for i in range(30):
        rows.append((f"B1_{i:02d}", 3, "B1", f"Beta one item {i}", f"Item {i}", True))
    return rows


@pytest.fixture
def taxonomy_df():
    rng = np.random.default_rng(0)
    records = []
    for code, level, parent, label, definition, is_leaf in _rows():
        vec = rng.normal(size=DIM)
        records.append(
            {
                "code": code,
                "level": level,
                "parentCode": parent,
                "label": label,
                "definition": definition,
                "isLeaf": is_leaf,
                "embedding_label": vec / np.linalg.norm(vec),
            }
        )
    return pd.DataFrame(records)


@pytest.fixture
def taxonomy_graph(taxonomy_df):
    return load_taxonomy_graph(taxonomy_df)


@pytest.fixture
def retrieval_index(taxonomy_df):
    return build_retrieval_index(taxonomy_df)


@pytest.fixture
def cascade_params():
    return {
        "top_k": 5,
        "max_options": 25,
        "max_depth": 10,
        "option_text": "label_definition",
        "definition_max_chars": 200,
        "instructions": {
            "topdown": "TD",
            "bottomup": "BU",
            "arbiter": "ARB",
        },
    }


@pytest.fixture
def make_queries(taxonomy_df):
    """Build an embedded queries frame; each query's vector copies a taxonomy code's embedding."""
    vectors = dict(zip(taxonomy_df["code"], taxonomy_df["embedding_label"]))

    def _make(texts, vector_codes=None):
        vector_codes = vector_codes or ["A1"] * len(texts)
        return pd.DataFrame(
            {
                "query_id": list(range(len(texts))),
                "text": texts,
                "embedding": [vectors[c] for c in vector_codes],
            }
        )

    return _make
