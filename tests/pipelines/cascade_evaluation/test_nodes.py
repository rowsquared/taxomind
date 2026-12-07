import json

import pandas as pd
import pytest

from taxomind.pipelines.cascade_evaluation import nodes

# Tiny tree: X -> X1 -> {X11, X12};  Y -> Y1 -> Y11
TAXONOMY = pd.DataFrame(
    [
        ("X", "", 1, "Ex"), ("X1", "X", 2, "Ex one"),
        ("X11", "X1", 3, "Ex one one"), ("X12", "X1", 3, "Ex one two"),
        ("Y", "", 1, "Why"), ("Y1", "Y", 2, "Why one"), ("Y11", "Y1", 3, "Why one one"),
    ],
    columns=["code", "parentCode", "level", "label"],
)


def test_build_eval_queries_filters_and_renumbers():
    gold = pd.DataFrame(
        {
            "taxonomy_key": ["T", "T", "T", "OTHER", "T"],
            "query_text": ["a", "", "c", "d", None],
            "target_code": ["X11", "X12", "", "Y11", "Y1"],
            "target_level": [3, 3, None, 3, 2],
        }
    )
    queries, gold_df = nodes.build_eval_queries(gold, "T", {"sample_size": None, "seed": 1})
    assert list(queries.columns) == ["query_id", "text", "prompt_text"]
    assert queries["text"].tolist() == ["a"]
    assert queries["prompt_text"].tolist() == [""]
    assert gold_df.to_dict("records") == [{"query_id": 0, "target_code": "X11", "target_level": 3.0}]


def test_build_eval_queries_sampling_is_deterministic():
    gold = pd.DataFrame(
        {"taxonomy_key": ["T"] * 50, "query_text": [f"q{i}" for i in range(50)], "target_code": ["X11"] * 50}
    )
    q1, _ = nodes.build_eval_queries(gold, "T", {"sample_size": 10, "seed": 7})
    q2, _ = nodes.build_eval_queries(gold, "T", {"sample_size": 10, "seed": 7})
    assert len(q1) == 10
    assert q1["text"].tolist() == q2["text"].tolist()
    assert q1["query_id"].tolist() == list(range(10))


def _fixture_frames():
    gold = pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3],
            "target_code": ["X11", "X1", "Y11", "ZZZ"],     # q1 gold is non-leaf; q3 unknown
            "target_level": [3, 2, 3, None],
        }
    )
    current = pd.DataFrame({"query_id": [0, 1, 2, 3], "predicted_code": ["X12", "X12", None, "X11"]})
    cascade = pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3],
            "query": ["q0", "q1", "q2", "q3"],
            "predicted_code": ["X11", "X12", "Y1", "X11"],
            "code_a": ["X11", "X12", "Y1", "X11"],
            "code_b": ["X12", "X12", "Y11", "X11"],
            "conf_a": [0.5, 0.6, 0.7, 0.8],
            "conf_b": [0.4, 0.6, 0.5, 0.8],
            "score": [0.9, 0.6, 0.7, 0.8],
            "winner": ["A", "agree", "A", "agree"],
            "arbiter_used": [True, False, True, False],
            "path": [
                [{"level": 1, "code": "X"}, {"level": 2, "code": "X1"}, {"level": 3, "code": "X11"}],
                [{"level": 1, "code": "X"}, {"level": 2, "code": "X1"}, {"level": 3, "code": "X12"}],
                [{"level": 1, "code": "Y"}, {"level": 2, "code": "Y1"}],
                [{"level": 1, "code": "X"}],
            ],
            "candidates_b": [
                [{"code": "X12", "sim": 0.9}, {"code": "X11", "sim": 0.8}],
                [{"code": "X12", "sim": 0.9}],
                [{"code": "Y11", "sim": 0.9}],
                [{"code": "X11", "sim": 0.9}],
            ],
            "model_calls": [4, 4, 3, 4],
            "latency_ms": [40.0, 40.0, 30.0, 40.0],
            "tokens": [400, 400, 300, 400],
            "error": [None, None, "arbiter: HTTP 500", None],
        }
    )
    return gold, current, cascade


def test_metrics_correctness_at_gold_level_and_unknown_gold():
    metrics, comparison = nodes.compute_cascade_metrics(*_fixture_frames(), TAXONOMY)
    assert metrics["n_queries"] == 3
    assert metrics["gold_unknown"] == 1
    sys = metrics["systems"]
    # cascade: q0 X11 ok, q1 X12 under gold X1 ok, q2 Y1 too shallow for Y11 -> wrong
    assert sys["cascade"]["accuracy_at_gold_level"] == pytest.approx(2 / 3)
    assert sys["cascade"]["accuracy_by_level"] == {"1": 1.0, "2": 1.0, "3": 0.5}
    # current: q0 wrong, q1 ok, q2 null
    assert sys["current"]["accuracy_at_gold_level"] == pytest.approx(1 / 3)
    assert sys["current"]["null_rate"] == pytest.approx(1 / 3)
    assert sys["path_b"]["accuracy_at_gold_level"] == pytest.approx(2 / 3)
    assert set(comparison.columns) >= {
        "query_id", "query", "target_code", "target_label",
        "current_code", "current_correct", "path_a_code", "path_a_correct",
        "path_b_code", "path_b_correct", "cascade_code", "cascade_correct", "winner",
    }
    assert len(comparison) == 4


def test_metrics_cascade_diagnostics():
    metrics, _ = nodes.compute_cascade_metrics(*_fixture_frames(), TAXONOMY)
    c = metrics["cascade"]
    assert c["agreement_rate"] == pytest.approx(1 / 3)
    assert c["accuracy_when_agree"] == 1.0
    assert c["accuracy_when_disagree"] == 0.5
    assert c["arbiter_accuracy"] == 0.5
    assert c["oracle_accuracy_on_disagreement"] == 1.0
    assert c["path_b_recall_at_k"] == 1.0
    assert c["path_a_first_error_level"] == {"none": 2, "3": 1}
    assert c["winner_share"] == {"A": pytest.approx(2 / 3), "agree": pytest.approx(1 / 3)}
    assert c["model_calls_per_query_mean"] == pytest.approx(11 / 3)
    assert c["latency_ms_per_call_mean"] == pytest.approx(110 / 11)
    json.dumps(metrics)  # must be JSON-serialisable


def test_metrics_empty_denominators_are_none():
    gold = pd.DataFrame({"query_id": [0], "target_code": ["ZZZ"], "target_level": [None]})
    current = pd.DataFrame({"query_id": [0], "predicted_code": [None]})
    _, _, cascade = _fixture_frames()
    metrics, _ = nodes.compute_cascade_metrics(gold, current, cascade.iloc[[0]], TAXONOMY)
    assert metrics["systems"]["cascade"]["accuracy_at_gold_level"] is None
    assert metrics["cascade"]["agreement_rate"] is None
    json.dumps(metrics)


def test_metrics_report_cost_errors_and_backends():
    params = {"steps": {"topdown": "laya", "bottomup": "laya", "arbiter": "llm"}}
    backends = {
        "laya": {"type": "laya", "checkpoint": "multilingual"},
        "llm": {"type": "llm", "model": "gpt-x", "api_key_env": "OPENAI_API_KEY"},
    }
    metrics, _ = nodes.compute_cascade_metrics(*_fixture_frames(), TAXONOMY, params, backends, "mixed")
    assert metrics["strategy"] == "cascade"
    assert metrics["run"] == "mixed"
    assert metrics["backends"]["arbiter"]["model"] == "gpt-x"
    assert metrics["backends"]["topdown"]["backend"] == "laya"
    c = metrics["cascade"]
    assert c["tokens_per_query_mean"] == pytest.approx(1100 / 3)
    assert c["tokens_total"] == 1100
    assert c["error_rate"] == pytest.approx(1 / 3)
    json.dumps(metrics)


def test_build_eval_queries_labels_fields():
    gold = pd.DataFrame(
        {
            "taxonomy_key": ["T", "T"],
            "query_text": ["Teaching Education", "fix cars"],
            "query_fields": [
                {"field_job": "Teaching", "field_industry": "Education", "support_age": "40"},
                {"field_job": "fix cars"},
            ],
            "target_code": ["X1", "X11"],
            "target_level": [2, 3],
        }
    )
    labels = {"field_job": "Job description", "field_industry": "Industry / workplace"}
    queries, _ = nodes.build_eval_queries(gold, "T", {"sample_size": None, "query_fields": labels})
    assert queries["prompt_text"].tolist() == [
        "Job description: Teaching\nIndustry / workplace: Education",
        "Job description: fix cars",
    ]
    queries, _ = nodes.build_eval_queries(gold, "T", {"sample_size": None})
    assert queries["prompt_text"].tolist()[0] == "Job: Teaching\nIndustry: Education"


def test_system_metrics_depth_diagnostics():
    anc = nodes._ancestors(TAXONOMY)
    known = nodes.add_gold_columns(
        pd.DataFrame({"target_code": ["X1", "X1", "X11", "X11"], "pred": ["X1", "X11", "X1", None]}).astype(object),
        anc,
    )
    m = nodes.system_metrics(known, "pred", anc, 3)
    assert m["exact_match_rate"] == 0.25
    assert m["accuracy_at_gold_level"] == 0.5          # deeper X11 under gold X1 counts
    assert m["too_deep_rate"] == 0.25 and m["too_shallow_rate"] == 0.25
    assert m["null_rate"] == 0.25
