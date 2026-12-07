import numpy as np
import pandas as pd
import pytest

from taxomind.pipelines.path_inference import nodes
from taxomind.utils.llm_chooser import LLMReply

PARAMS = {
    "backend": "fake",
    "top_k": 5,
    "path_scoring": "mean",
    "option_text": "label_definition",
    "definition_max_chars": 150,
    "instructions": "Classify into {taxonomy} by {subject}.",
}


class FakePathChooser:
    """Answers with a fixed (path, level) and records prompts."""

    max_concurrency = 1

    def __init__(self, path=1, level=None, confidence=0.6, error=None):
        self.answer = (path, level, confidence)
        self.error = error
        self.prompts = []

    def ask(self, system, prompt, schema):
        self.prompts.append((system, prompt))
        if self.error:
            return LLMReply(error=self.error, latency_ms=3.0)
        path, level, conf = self.answer
        # default level: last line's depth is unknown here, use 2
        return LLMReply(
            answer=schema(path=path, level=level or 2, confidence=conf), tokens=120, latency_ms=5.0
        )


def _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, texts, codes, params=PARAMS):
    queries = make_queries(texts, vector_codes=codes)
    return nodes.choose_paths(queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, params)


def test_paths_run_from_top_level_to_each_leaf(taxonomy_df, taxonomy_graph):
    paths = nodes.build_taxonomy_paths(taxonomy_df, taxonomy_graph)
    leaves = taxonomy_df.loc[taxonomy_df["isLeaf"], "code"]
    assert len(paths) == len(leaves)
    assert ["A", "A1"] in paths and ["B", "B2", "B2_0"] in paths and ["B", "B1", "B1_07"] in paths


def test_score_paths_methods(taxonomy_df, taxonomy_graph, retrieval_index):
    paths = [["B", "B1", "B1_07"], ["A", "A1"]]
    matrix = nodes._path_matrix(paths, retrieval_index["code_to_pos"])
    assert matrix[1].tolist() == [retrieval_index["code_to_pos"]["A"], retrieval_index["code_to_pos"]["A1"], -1]
    emb = retrieval_index["embeddings"]
    q = emb[retrieval_index["code_to_pos"]["B1_07"]]
    sims = {c: float(emb[retrieval_index["code_to_pos"][c]] @ q) for c in ["A", "A1", "B", "B1", "B1_07"]}
    mean = nodes.score_paths(q, matrix, emb, "mean")
    assert mean[0] == pytest.approx((sims["B"] + sims["B1"] + sims["B1_07"]) / 3, abs=1e-5)
    assert mean[1] == pytest.approx((sims["A"] + sims["A1"]) / 2, abs=1e-5)
    assert nodes.score_paths(q, matrix, emb, "leaf")[1] == pytest.approx(sims["A1"], abs=1e-5)
    assert nodes.score_paths(q, matrix, emb, "max")[0] == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="path_scoring"):
        nodes.score_paths(q, matrix, emb, "median")


def test_choose_paths_stops_at_chosen_level(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    chooser = FakePathChooser(path=1, level=2, confidence=0.6)
    queries = make_queries(["raw"], vector_codes=["B1_07"])
    queries["prompt_text"] = ["Job description: Beta one work\nIndustry / workplace: Beta"]
    out = nodes.choose_paths(queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser,
                             dict(PARAMS, path_scoring="leaf"))
    row = out.iloc[0]
    assert row["chosen_path"] == ["B", "B1", "B1_07"]          # best leaf first
    assert (row["predicted_code"], row["predicted_level"], row["chosen_depth"]) == ("B1", 2, 2)
    assert row["confidence"] == 0.6 and row["conf_source"] == "self_reported"
    assert (row["model_calls"], row["tokens"], row["error"]) == (1, 120, None)
    assert len(row["candidates"]) == PARAMS["top_k"]

    system, prompt = chooser.prompts[0]
    assert system == PARAMS["instructions"]          # settings are filled by build_path_settings
    assert prompt.startswith("Record:\nJob description: Beta one work\nIndustry / workplace: Beta")
    assert "1. [1] Beta > [2] Beta one > [3] Beta one item 7" in prompt
    assert prompt.count("- Beta one: Wide beta group") == 1   # definitions listed once
    assert "path number (1 to 5)" in prompt


def test_choose_paths_rejects_out_of_range_answers(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    out = _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index,
               FakePathChooser(path=9, level=1), ["q"], ["A1"])
    assert out.iloc[0]["predicted_code"] is None and out.iloc[0]["error"] == "invalid_path: 9"
    out = _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index,
               FakePathChooser(path=1, level=7), ["q"], ["A1"])
    assert out.iloc[0]["error"].startswith("invalid_level: 7")


def test_choose_paths_records_model_errors_and_empty_queries(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    out = _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index,
               FakePathChooser(error="RateLimitError: slow down"), ["q", "  "], ["A1", "A1"])
    assert out.iloc[0]["error"] == "RateLimitError: slow down" and out.iloc[0]["model_calls"] == 1
    assert out.iloc[1]["error"] == "empty_query" and out.iloc[1]["model_calls"] == 0


def test_label_only_prompt_has_no_definitions(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    chooser = FakePathChooser(path=1, level=1)
    _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, ["q"], ["A1"],
         dict(PARAMS, option_text="label"))
    assert "Category definitions" not in chooser.prompts[0][1]


def test_format_path_predictions(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    queries = make_queries(["q1", "q2"], vector_codes=["B1_07", "A1"])
    path_df = pd.DataFrame([
        {"query_id": 0, "predicted_code": "B1", "predicted_level": 2, "chosen_path": ["B", "B1", "B1_07"],
         "chosen_depth": 2, "confidence": 0.6, "conf_source": "self_reported", "candidates": [],
         "model_calls": 1, "tokens": 10, "latency_ms": 1.0, "error": None},
        {"query_id": 1, "predicted_code": None, "predicted_level": None, "chosen_path": None,
         "chosen_depth": None, "confidence": None, "conf_source": None, "candidates": [],
         "model_calls": 1, "tokens": 0, "latency_ms": 1.0, "error": "boom"},
    ])
    out = nodes.format_path_predictions(path_df, queries, taxonomy_df)
    assert list(out.columns) == nodes.PATH_CORE_COLUMNS + nodes.PATH_EXTRA_COLUMNS
    first, second = out.iloc[0], out.iloc[1]
    assert (first["predicted_label"], first["score"], first["stopping_reason"]) == ("Beta one", 0.6, "stopped_early")
    assert [s["code"] for s in first["path"]] == ["B", "B1"]
    assert second["predicted_code"] is None and second["stopping_reason"] == "model_error"


def test_settings_and_backend_checks():
    settings = nodes.build_path_settings(PARAMS, "T", {"T": {"name": "Tax", "subject": "the job"}})
    assert settings["instructions"] == "Classify into Tax by the job."
    with pytest.raises(ValueError, match="type: llm"):
        nodes.load_path_chooser({"backend": "x"}, {"x": {"type": "magic"}})
    laya = nodes.build_path_settings(dict(PARAMS, laya_instructions="Pick for {subject}."), "T",
                                     {"T": {"name": "Tax", "subject": "the job"}})
    assert laya["laya_instructions"] == "Pick for the job."


def test_node_view_matrix_skips_missing_views():
    tax = pd.DataFrame({
        "code": ["A", "B"],
        "v1": [np.array([2.0, 0.0]), np.array([0.0, 3.0])],
        "v2": [np.array([0.0, 1.0]), None],
    })
    views = nodes.node_view_matrix(tax, ["v1", "v2"], {"A": 0, "B": 1})
    assert views.shape == (2, 2, 2)
    assert views[0, 0].tolist() == [1.0, 0.0]                 # normalized
    assert np.isnan(views[1, 1]).all()                        # B has no v2
    with pytest.raises(ValueError, match="no column"):
        nodes.node_view_matrix(tax, ["v3"], {"A": 0, "B": 1})


def test_score_paths_averages_views_a_node_has():
    views = np.array([
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [np.nan, np.nan]],
    ])
    matrix = np.array([[0], [1]])
    scores = nodes.score_paths(np.array([1.0, 0.0]), matrix, views, "leaf")
    assert scores[0] == pytest.approx(0.5)    # mean of 1 and 0
    assert scores[1] == pytest.approx(0.0)    # only v1 counts


def test_choose_paths_uses_node_views(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    tax = taxonomy_df.copy()
    tax["embedding_label"] = list(retrieval_index["embeddings"][[retrieval_index["code_to_pos"][c] for c in tax["code"]]])
    out = _run(make_queries, tax, taxonomy_graph, retrieval_index, FakePathChooser(path=1, level=1),
               ["q"], ["B1_07"], dict(PARAMS, path_scoring="leaf", node_views=["embedding_label"]))
    assert out.iloc[0]["chosen_path"] == ["B", "B1", "B1_07"]
    with pytest.raises(ValueError, match="node_views"):
        _run(make_queries, tax, taxonomy_graph, retrieval_index, FakePathChooser(), ["q"], ["A1"],
             dict(PARAMS, node_views=["embedding_nope"]))


def test_mass_chain_and_stop_depth():
    cands = [["A", "A1", "A1a"], ["A", "A1", "A1b"], ["A", "A2", "A2a"], ["B", "B1", "B1a"]]
    chain = nodes.mass_chain(cands, [0.3, 0.3, 0.1, 0.3])
    assert [c for c, _ in chain] == ["A", "A1", "A1a"]          # tie at the leaf: better-retrieved first
    assert [round(m, 3) for _, m in chain] == [0.7, 0.6, 0.3]
    assert nodes.stop_depth([0.7, 0.6, 0.3], 0.5) == 2
    assert nodes.stop_depth([0.4, 0.3], 0.5) == 1                # always at least level 1
    assert nodes.stop_depth([0.9, 0.2, 0.8], 0.5) == 1           # masses only fall; stop at first drop


class FakeLaya:
    max_concurrency = 1

    def __init__(self, probs):
        self.probs = probs
        self.calls = []

    def choose(self, text, options, instructions):
        from taxomind.utils.laya_utils import ChoiceResult
        self.calls.append((text, options, instructions))
        return ChoiceResult(code="1", probs=self.probs(options), model_called=True, latency_ms=2.0)


def test_choose_paths_with_laya_uses_mass_stopping(make_queries, taxonomy_df, taxonomy_graph, retrieval_index):
    # all probability on the first two candidates, which share the first two levels
    laya = FakeLaya(lambda opts: {k: (0.45 if k in ("1", "2") else 0.1 / (len(opts) - 2)) for k in opts})
    out = _run(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, laya, ["q"], ["B1_07"],
               dict(PARAMS, path_scoring="leaf", stop_threshold=0.6, laya_instructions="Pick."))
    row = out.iloc[0]
    assert row["conf_source"] == "laya_mass" and row["error"] is None
    assert row["chosen_path"][:2] == ["B", "B1"]
    assert row["level_masses"][1] >= 0.9 > 0.6 > row["level_masses"][2]
    assert (row["predicted_code"], row["chosen_depth"]) == ("B1", 2)
    text, options, instructions = laya.calls[0]
    assert instructions == "Pick." and options["1"] == "Beta > Beta one > Beta one item 7"


def test_contrastive_prompt_shows_notes_once():
    labels = {"A": "Alpha", "A1": "Alpha one", "B": "Beta"}
    ref = {
        "A": {"short_definition": "All alpha.", "positive_examples": ["p1", "p2", "p3", "p4"],
              "negative_examples": ["n1", "n2", "n3"], "negative_example_codes": ["B", "B", "B"]},
        "A1": {"short_definition": "First alpha.", "positive_examples": [], "negative_examples": [],
               "negative_example_codes": []},
    }
    prompt = nodes.build_path_prompt("rec", [["A", "A1"], ["B"]], labels, {"A": "long def"}, ref, 3, 2)
    assert prompt.count("- Alpha: All alpha.") == 1
    assert "  e.g. p1; p2; p3\n" in prompt and "p4" not in prompt
    assert "  not: n1 (→ Beta); n2 (→ Beta)\n" in prompt and "n3" not in prompt
    assert "- Alpha one: First alpha." in prompt and "- Beta\n" in prompt
    assert "long def" not in prompt


def test_load_reference_text(tmp_path):
    pd.DataFrame({
        "code": ["A", "B"], "short_definition": ["a", "b"],
        "positive_examples": [["p"], ["q"]], "negative_examples": [["n"], []],
        "negative_example_codes": [["B"], []], "error": [None, "boom"],
    }).to_parquet(tmp_path / "T.parquet")
    ref = nodes.load_reference_text(str(tmp_path), "T")
    assert list(ref) == ["A"] and ref["A"]["negative_example_codes"] == ["B"]
    with pytest.raises(FileNotFoundError, match="enrich_taxonomy_contrastive"):
        nodes.load_reference_text(str(tmp_path), "Q")


def test_contrastive_prompt_without_positives():
    labels = {"A": "Alpha", "B": "Beta"}
    ref = {"A": {"short_definition": "All alpha.", "positive_examples": ["p1"],
                 "negative_examples": ["n1"], "negative_example_codes": ["B"]}}
    prompt = nodes.build_path_prompt("rec", [["A"]], labels, None, ref, 0, 2)
    assert "Category notes (definition, records that belong elsewhere):" in prompt
    assert "e.g." not in prompt and "  not: n1 (→ Beta)" in prompt
