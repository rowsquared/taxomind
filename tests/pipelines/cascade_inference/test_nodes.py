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
    out = nodes.route_topdown_laya(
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
    assert row["laya_calls_a"] == 2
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
    assert row["laya_calls_a"] == 2            # root + B's children; B2 -> B2_0 auto
    assert len(agent.calls) == 2
    assert row["path_a"][-1] == {"level": 3, "code": "B2_0", "prob": 1.0, "narrowed": False}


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
    out = nodes.retrieve_and_choose_laya(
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
    assert row["laya_calls_b"] == 1
    assert agent.calls[0]["instructions"] == "BU"


def test_path_b_error_is_recorded(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    out, _ = _run_b(make_queries(["x"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params, agent)
    row = out.iloc[0]
    assert row["code_b"] is None
    assert row["conf_b"] is None
    assert row["path_b_error"].startswith("RuntimeError")
    assert len(row["candidates_b"]) == cascade_params["top_k"]
