import pandas as pd

from taxomind.pipelines.cascade_inference import nodes
from taxomind.utils.laya_utils import LayaChooser
from tests.conftest import FakeAgent


# ---------------------------------------------------------------- helpers


def test_option_texts_label_definition_with_fallback(taxonomy_df):
    texts = nodes.build_option_texts(taxonomy_df, "label_definition", 200)
    assert texts["A1"] == "Alpha one: First alpha"
    assert texts["A2"] == "Alpha two"          # NaN definition -> label only
    assert texts["B"] == "Beta"                # empty definition -> label only
    assert all("nan" not in t for t in texts.values())


def test_option_texts_label_only_and_truncation(taxonomy_df):
    assert nodes.build_option_texts(taxonomy_df, "label", 200)["A1"] == "Alpha one"
    truncated = nodes.build_option_texts(taxonomy_df, "label_definition", 3)
    assert truncated["A1"] == "Alpha one: Fir"


def test_leaf_codes_uses_isleaf_column(taxonomy_df, taxonomy_graph):
    leaves = nodes.leaf_codes(taxonomy_df, taxonomy_graph)
    assert {"A1", "A2", "B2_0", "B1_00"} <= leaves
    assert not {"A", "B", "B1", "B2"} & leaves


def test_leaf_codes_without_isleaf_column_falls_back_to_graph(taxonomy_df, taxonomy_graph):
    leaves = nodes.leaf_codes(taxonomy_df.drop(columns=["isLeaf"]), taxonomy_graph)
    assert leaves == nodes.leaf_codes(taxonomy_df, taxonomy_graph)


def test_top_by_similarity_ranks_identical_vector_first(taxonomy_df, retrieval_index):
    vec = taxonomy_df.set_index("code").loc["B1_07", "embedding_label"]
    codes = [f"B1_{i:02d}" for i in range(30)]
    top = nodes.top_by_similarity(vec, codes, retrieval_index, 3)
    assert len(top) == 3
    assert top[0][0] == "B1_07"
    assert top[0][1] > top[1][1]


# ---------------------------------------------------------------- Path A


def _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, params, agent=None):
    agent = agent or FakeAgent()
    chooser = LayaChooser(agent)
    out = nodes.route_topdown(
        queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, params
    )
    return out, agent


def test_path_a_reaches_leaf_at_depth_two(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries(["works on A A1"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] == "A1"
    assert [s["code"] for s in row["path_a"]] == ["A", "A1"]
    assert [s["level"] for s in row["path_a"]] == [1, 2]
    assert row["conf_a"] == 0.9
    assert row["model_calls_a"] == 2
    assert row["path_a_error"] is None
    assert agent.calls[0]["instructions"] == "TD"


def test_path_a_reaches_leaf_at_depth_three(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["B B1 B1_07"], vector_codes=["B1_07"])
    out, _ = _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    assert out.iloc[0]["code_a"] == "B1_07"
    assert [s["code"] for s in out.iloc[0]["path_a"]] == ["B", "B1", "B1_07"]


def test_path_a_wide_node_is_narrowed(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    params = {**cascade_params, "max_options": 5}
    queries = make_queries(["B B1 B1_07"], vector_codes=["B1_07"])
    out, agent = _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, params)
    wide_call = agent.calls[2]
    assert len(wide_call["options"]) == 5
    assert "B1_07" in wide_call["options"]
    assert [s["narrowed"] for s in out.iloc[0]["path_a"]] == [False, False, True]
    assert out.iloc[0]["code_a"] == "B1_07"


def test_path_a_single_child_skips_model(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries(["B B2"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] == "B2_0"
    assert row["model_calls_a"] == 2            # root + B's children; B2 -> B2_0 auto
    assert len(agent.calls) == 2
    assert row["path_a"][-1] == {
        "level": 3, "code": "B2_0", "prob": 1.0, "conf_source": None, "narrowed": False, "auto": True,
    }


def test_path_a_confidence_ignores_auto_selected_steps(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    # B2 -> B2_0 is auto-selected (prob 1.0); confidence must come from the B2 choice (0.9)
    out, _ = _run_a(make_queries(["B B2"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    assert out.iloc[0]["code_a"] == "B2_0"
    assert out.iloc[0]["conf_a"] == 0.9


def test_path_a_error_keeps_deepest_code(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: "A1" in criteria)
    out, _ = _run_a(make_queries(["A A1"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params, agent)
    row = out.iloc[0]
    assert row["code_a"] == "A"
    assert row["path_a_error"].startswith("RuntimeError")


def test_path_a_empty_query_yields_null(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries([""]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] is None
    assert row["conf_a"] is None
    assert row["path_a_error"] == "empty_query"
    assert agent.calls == []


def test_path_a_respects_max_depth(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    params = {**cascade_params, "max_depth": 1}
    out, _ = _run_a(make_queries(["B"]), taxonomy_df, taxonomy_graph, retrieval_index, params)
    assert out.iloc[0]["code_a"] == "B"


# ---------------------------------------------------------------- Path B


def _run_b(queries, taxonomy_df, taxonomy_graph, retrieval_index, params, agent=None):
    agent = agent or FakeAgent()
    chooser = LayaChooser(agent)
    out = nodes.retrieve_and_choose(
        queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, params
    )
    return out, agent


def test_path_b_candidates_are_top_k_leaves(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["something B1_07"], vector_codes=["B1_07"])
    out, agent = _run_b(queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    leaves = nodes.leaf_codes(taxonomy_df, taxonomy_graph)
    codes = [c["code"] for c in row["candidates_b"]]
    assert len(codes) == cascade_params["top_k"]
    assert set(codes) <= leaves
    assert codes[0] == "B1_07"
    sims = [c["sim"] for c in row["candidates_b"]]
    assert sims == sorted(sims, reverse=True)
    assert row["code_b"] == "B1_07"
    assert row["conf_b"] == 0.9
    assert row["model_calls_b"] == 1
    assert agent.calls[0]["instructions"] == "BU"


def test_path_b_error_is_recorded(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    out, _ = _run_b(make_queries(["x"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params, agent)
    row = out.iloc[0]
    assert row["code_b"] is None
    assert row["conf_b"] is None
    assert row["path_b_error"].startswith("RuntimeError")
    assert len(row["candidates_b"]) == cascade_params["top_k"]


# ---------------------------------------------------------------- arbitration


def _frames(code_a, code_b, conf_a=0.6, conf_b=0.7, text="pick A2 please"):
    a = pd.DataFrame([{
        "query_id": 0, "code_a": code_a, "conf_a": conf_a if code_a else None,
        "path_a": [{"level": 1, "code": "A", "prob": 0.9, "narrowed": False}] if code_a else [],
        "model_calls_a": 2, "latency_ms_a": 2.0,
        "path_a_error": None if code_a else "RuntimeError: boom",
    }])
    b = pd.DataFrame([{
        "query_id": 0, "code_b": code_b, "conf_b": conf_b if code_b else None,
        "candidates_b": [{"code": "A1", "sim": 0.9}], "model_calls_b": 1, "latency_ms_b": 1.0,
        "path_b_error": None if code_b else "RuntimeError: boom",
    }])
    q = pd.DataFrame([{"query_id": 0, "text": text}])
    return a, b, q


def _arb(a, b, q, taxonomy_df, cascade_params, agent=None):
    agent = agent or FakeAgent()
    out = nodes.arbitrate(a, b, q, taxonomy_df, LayaChooser(agent), cascade_params)
    return out.iloc[0], agent


def test_arbitrate_agree_skips_model(taxonomy_df, cascade_params):
    row, agent = _arb(*_frames("A1", "A1"), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"], row["arbiter_used"]) == ("A1", "agree", False)
    assert row["final_conf"] == 0.7
    assert row["stopping_reason"] == "agree"
    assert row["model_calls"] == 3
    assert agent.calls == []


def test_arbitrate_disagree_calls_binary_arbiter(taxonomy_df, cascade_params):
    row, agent = _arb(*_frames("A1", "A2"), taxonomy_df, cascade_params)
    assert agent.calls[0]["options"] == ["A1", "A2"]
    assert agent.calls[0]["instructions"] == "ARB"
    assert (row["final_code"], row["winner"], row["arbiter_used"]) == ("A2", "B", True)
    assert row["final_conf"] == 0.9
    assert set(row["arbiter_probs"]) == {"A1", "A2"}
    assert row["stopping_reason"] == "arbiter"
    assert row["model_calls"] == 4


def test_arbitrate_only_one_path(taxonomy_df, cascade_params):
    row, _ = _arb(*_frames(None, "A2"), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"], row["stopping_reason"]) == ("A2", "B_only", "single_path")
    row, _ = _arb(*_frames("A1", None), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"]) == ("A1", "A_only")


def test_arbitrate_arbiter_failure_falls_back_to_confidence(taxonomy_df, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    row, _ = _arb(*_frames("A1", "A2", conf_a=0.8, conf_b=0.3), taxonomy_df, cascade_params, agent)
    assert (row["final_code"], row["winner"], row["stopping_reason"]) == ("A1", "fallback_conf", "fallback_conf")
    assert row["error"].startswith("arbiter: RuntimeError")


def test_arbitrate_both_null(taxonomy_df, cascade_params):
    row, _ = _arb(*_frames(None, None), taxonomy_df, cascade_params)
    assert row["final_code"] is None
    assert (row["winner"], row["stopping_reason"]) == ("none", "model_error")
    assert "A: RuntimeError" in row["error"] and "B: RuntimeError" in row["error"]


def test_format_has_inference_core_columns(taxonomy_df, cascade_params):
    arbitrated = nodes.arbitrate(*_frames("A1", "A1"), taxonomy_df, LayaChooser(FakeAgent()), cascade_params)
    out = nodes.format_cascade_predictions(arbitrated, taxonomy_df)
    assert list(out.columns) == nodes.CORE_COLUMNS + nodes.CASCADE_COLUMNS
    row = out.iloc[0]
    assert (row["predicted_code"], row["predicted_label"], row["predicted_level"]) == ("A1", "Alpha one", 2)
    assert row["query"] == "pick A2 please"
    assert row["score"] == 0.7
    assert bool(row["agreed"]) is True


def test_format_null_prediction(taxonomy_df, cascade_params):
    arbitrated = nodes.arbitrate(*_frames(None, None), taxonomy_df, LayaChooser(FakeAgent()), cascade_params)
    row = nodes.format_cascade_predictions(arbitrated, taxonomy_df).iloc[0]
    assert row["predicted_code"] is None
    assert row["predicted_label"] is None
    assert row["predicted_level"] is None


# ---------------------------------------------------------------- backends


class NoProbsChooser:
    """LLM-like backend: picks the option key found in the text, reports no probabilities,
    and allows concurrent calls."""

    max_len = None
    over_length = 0
    options_collapsed = 0

    def __init__(self, concurrency=4, tokens=10):
        self.max_concurrency = concurrency
        self.tokens = tokens
        self.calls = 0

    def choose(self, text, options, instructions):
        from taxomind.utils.laya_utils import ChoiceResult

        if len(options) == 1:
            only = next(iter(options))
            return ChoiceResult(code=only, probs={only: 1.0})
        self.calls += 1
        tokens = set(str(text).split())
        pick = next((k for k in options if k in tokens), next(iter(options)))
        return ChoiceResult(code=pick, model_called=True, tokens=self.tokens, latency_ms=1.0)

    def describe(self):
        return {"type": "fake"}


def test_backend_without_probs_gives_unknown_confidence(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["works on A A1", "B B2"], vector_codes=["A1", "B2_0"])
    chooser = NoProbsChooser()
    a = nodes.route_topdown(queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, cascade_params)
    b = nodes.retrieve_and_choose(queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, cascade_params)

    assert list(a["code_a"]) == ["A1", "B2_0"]
    assert a.iloc[0]["conf_a"] is None
    assert a.iloc[0]["tokens_a"] == 20                 # two real decisions
    assert a.iloc[1]["path_a"][-1]["prob"] == 1.0      # auto-selected single child
    assert b.iloc[0]["conf_b"] is None and b.iloc[0]["tokens_b"] == 10

    out = nodes.arbitrate(a, b, queries[["query_id", "text"]], taxonomy_df, chooser, cascade_params)
    agreed = out[out["winner"] == "agree"]
    assert len(agreed) and agreed["final_conf"].isna().all()
    assert (out["tokens"] >= 10).all()


def test_concurrent_backend_keeps_query_order(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    texts = [("A A1" if i % 2 else "A A2") for i in range(25)]
    queries = make_queries(texts)
    out = nodes.route_topdown(
        queries, taxonomy_df, taxonomy_graph, retrieval_index, NoProbsChooser(concurrency=8), cascade_params
    )
    assert list(out["query_id"]) == list(range(25))
    assert list(out["code_a"]) == [("A1" if i % 2 else "A2") for i in range(25)]


def test_load_choosers_delegates_to_step_config(monkeypatch):
    seen = {}
    def fake(steps, backends):
        seen.update(steps=steps, backends=backends)
        return 1, 2, 3

    monkeypatch.setattr(nodes, "load_step_choosers", fake)
    assert nodes.load_choosers({"steps": {"topdown": "x"}}, {"x": {}}) == (1, 2, 3)
    assert seen == {"steps": {"topdown": "x"}, "backends": {"x": {}}}


def test_cascade_settings_fill_taxonomy_profile(cascade_params):
    params = dict(cascade_params, instructions={"topdown": "Describe {subject} in {taxonomy}"})
    out = nodes.build_cascade_settings(params, "T", {"T": {"name": "Test tax", "subject": "the job"}})
    assert out["instructions"]["topdown"] == "Describe the job in Test tax"
    generic = nodes.build_cascade_settings(params, "OTHER", {"T": {"name": "x"}})
    assert generic["instructions"]["topdown"] == "Describe the record in OTHER"
    assert params["instructions"]["topdown"] == "Describe {subject} in {taxonomy}"   # not mutated


def test_prompt_text_is_what_the_model_reads(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["raw text"])
    queries["prompt_text"] = ["Job: A1 worker\nIndustry: A"]
    agent = FakeAgent()
    nodes.retrieve_and_choose(queries, taxonomy_df, taxonomy_graph, retrieval_index, LayaChooser(agent), cascade_params)
    assert agent.calls[0]["text"] == "Job: A1 worker\nIndustry: A"
