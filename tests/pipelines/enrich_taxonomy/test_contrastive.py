import numpy as np
import pandas as pd
import pytest

from taxomind.pipelines.enrich_taxonomy import contrastive as C
from taxomind.utils.llm_chooser import LLMReply


def _tax():
    # Two top-level branches; X1/X2 and Y1 are leaves at level 2.
    vec = {"X": [1, 0, 0], "Y": [0, 1, 0], "X1": [1, 0.1, 0], "X2": [1, 0.3, 0], "Y1": [1, 0.2, 0]}
    rows = [("X", 1, None), ("Y", 1, None), ("X1", 2, "X"), ("X2", 2, "X"), ("Y1", 2, "Y")]
    return pd.DataFrame({
        "code": [r[0] for r in rows],
        "level": [r[1] for r in rows],
        "parentCode": [r[2] for r in rows],
        "label": [f"label {r[0]}" for r in rows],
        "definition": [f"definition of {r[0]}" for r in rows],
        "isLeaf": [0, 0, 1, 1, 1],
        "embedding_label": [np.array(vec[r[0]], dtype=float) for r in rows],
        "embedding_definition": [None] * 5,
    })


def test_neighbours_same_level_with_branch_info():
    nb = C.select_neighbours(_tax(), n_neighbours=2, views=["embedding_label", "embedding_definition"])
    assert [n["code"] for n in nb["X1"]] == ["Y1", "X2"]       # most similar first
    assert {n["code"]: n["shared_levels"] for n in nb["X1"]} == {"Y1": 0, "X2": 1}
    assert [n["code"] for n in nb["X"]] == ["Y"]               # level 1 only sees level 1


def test_neighbours_cap_siblings_and_keep_other_branch():
    nb = C.select_neighbours(_tax(), n_neighbours=2, max_siblings=0, min_other_branch=1,
                             views=["embedding_label"])
    assert [n["code"] for n in nb["X1"]] == ["Y1"]


class FakeChooser:
    max_concurrency = 2
    prompt_tokens = completion_tokens = 0

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = []

    def describe(self):
        return {"model": "fake-sonnet"}

    def ask(self, system, prompt, schema):
        code = prompt.split()[1]
        self.calls.append((code, system, prompt))
        if code in self.fail:
            return LLMReply(error="boom")
        return LLMReply(tokens=10, answer=schema(
            short_definition=f"short {code}",
            positive_examples=[f"pos {code}", " "],
            negative_examples=[
                {"text": "belongs elsewhere", "belongs_to": "Y1" if code != "Y1" else "X1"},
                {"text": "made-up code", "belongs_to": "ZZZ"},
            ],
        ))


def test_enrichment_rows_validation_and_resume(tmp_path):
    tax = _tax()
    params = {"backend": "x", "n_neighbours": 2, "views": ["embedding_label"], "resume_from": str(tmp_path)}
    chooser = FakeChooser(fail={"X2"})
    out = C.enrich_taxonomy_contrastive({"T": lambda: tax}, "T", params, {}, None, chooser=chooser)["T"]

    row = out.set_index("code").loc["X1"]
    assert row["short_definition"] == "short X1"
    assert row["positive_examples"] == ["pos X1"]                 # blanks dropped
    assert row["negative_example_codes"] == ["Y1"] and row["dropped_negatives"] == 1
    assert row["path_labels"] == "label X > label X1"
    assert out.set_index("code").loc["X2", "error"] == "boom"
    assert set(out["generator"]) == {"fake-sonnet"}

    system = dict((c, s) for c, s, _ in chooser.calls)
    assert "too vague" in system["X"] and "too vague" not in system["X1"]   # non-leaf rule
    assert "the record" in system["X1"]                                     # generic profile

    out.to_parquet(tmp_path / "T.parquet")
    again = FakeChooser()
    out2 = C.enrich_taxonomy_contrastive({"T": lambda: tax}, "T", params, {}, None, chooser=again)["T"]
    assert [c for c, _, _ in again.calls] == ["X2"]               # only the failed node is redone
    assert out2["error"].isna().all() and len(out2) == 5


def test_codes_filter_accepts_cli_string():
    chooser = FakeChooser()
    params = {"backend": "x", "views": ["embedding_label"], "codes": "X1 Y1"}
    out = C.enrich_taxonomy_contrastive({"T": lambda: _tax()}, "T", params, {}, None, chooser=chooser)["T"]
    assert sorted(out["code"]) == ["X1", "Y1"]
    with pytest.raises(ValueError, match="not found"):
        C.enrich_taxonomy_contrastive({"T": lambda: _tax()}, "Q", params, {}, None, chooser=chooser)
