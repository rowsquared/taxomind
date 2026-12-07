import json

import pandas as pd
import pytest

from taxomind.pipelines.path_evaluation import nodes

TAXONOMY = pd.DataFrame(
    [
        ("X", "", 1, "Ex"), ("X1", "X", 2, "Ex one"),
        ("X11", "X1", 3, "Ex one one"), ("X12", "X1", 3, "Ex one two"),
        ("Y", "", 1, "Why"), ("Y1", "Y", 2, "Why one"), ("Y11", "Y1", 3, "Why one one"),
    ],
    columns=["code", "parentCode", "level", "label"],
)


def _frames():
    gold = pd.DataFrame({"query_id": [0, 1, 2], "target_code": ["X1", "X11", "Y11"], "target_level": [2, 3, 3]})
    current = pd.DataFrame({"query_id": [0, 1, 2], "predicted_code": ["X11", "X12", None]})
    preds = pd.DataFrame({
        "query_id": [0, 1, 2],
        "query": ["teaching", "fix cars", "why"],
        "predicted_code": ["X1", "X1", None],
        "predicted_level": [2, 2, None],
        "score": [0.9, 0.5, None],
        "chosen_path": [["X", "X1", "X11"], ["X", "X1", "X12"], None],
        "chosen_depth": [2, 2, None],
        "candidates": [
            [{"path": ["X", "X1", "X11"], "score": 0.9}],
            [{"path": ["X", "X1", "X12"], "score": 0.8}, {"path": ["X", "X1", "X11"], "score": 0.7}],
            [{"path": ["X", "X1", "X12"], "score": 0.2}],
        ],
        "model_calls": [1, 1, 1],
        "tokens": [100, 100, 0],
        "latency_ms": [10.0, 20.0, 5.0],
        "error": [None, None, "RateLimitError"],
    })
    return gold, current, preds


def test_path_metrics():
    params = {"backend": "haiku", "top_k": 30, "path_scoring": "mean"}
    backends = {"haiku": {"type": "llm", "provider": "anthropic", "model": "claude-haiku-5-5"}}
    metrics, comparison = nodes.compute_path_metrics(*_frames(), TAXONOMY, params, backends, "run1")

    assert metrics["strategy"] == "path_choice" and metrics["run"] == "run1"
    assert metrics["backends"]["path_choice"]["model"] == "claude-haiku-5-5"
    assert metrics["settings"]["top_k"] == 30
    pc_sys = metrics["systems"]["path_choice"]
    assert pc_sys["accuracy_at_gold_level"] == pytest.approx(1 / 3)     # q0 exact at level 2
    assert pc_sys["too_shallow_rate"] == pytest.approx(1 / 3)           # q1 stopped at 2, gold 3
    assert metrics["systems"]["current"]["too_deep_rate"] == pytest.approx(1 / 3)
    pc = metrics["path_choice"]
    assert pc["recall_at_k"] == pytest.approx(2 / 3)
    assert pc["chosen_path_contains_gold"] == pytest.approx(1 / 3)
    assert pc["predicted_level_share"] == {"2": pytest.approx(2 / 3)}
    assert pc["confidence_mean_when_correct"] == pytest.approx(0.9)
    assert pc["confidence_mean_when_wrong"] == pytest.approx(0.5)
    assert pc["tokens_per_query_mean"] == pytest.approx(200 / 3)
    assert pc["error_rate"] == pytest.approx(1 / 3)
    assert list(comparison["path_choice_label"]) == ["Ex one", "Ex one", None]
    json.dumps(metrics)


def test_threshold_sweep_from_level_masses():
    gold, current, preds = _frames()
    preds["level_masses"] = [[0.95, 0.9, 0.4], [0.9, 0.85, 0.7], None]
    metrics, comparison = nodes.compute_path_metrics(gold, current, preds, TAXONOMY, {}, {}, "r")
    sweep = metrics["path_choice"]["stop_threshold_sweep"]
    # t=0.5: q0 -> X1 (gold X1, right), q1 -> X12 (gold X11, wrong)
    assert sweep["0.5"]["accuracy_at_gold_level"] == pytest.approx(1 / 3)
    # t=0.3: q0 -> X11 (under gold X1, right), q1 -> X12 (wrong)
    assert sweep["0.3"]["mean_depth"] == pytest.approx(3.0)
    # t=0.9: q0 -> X1, q1 -> X (too shallow)
    assert sweep["0.9"]["mean_depth"] == pytest.approx(1.5)
    assert comparison.loc[0, "chosen_path"] == "X > X1 > X11"
    assert "stop_threshold_sweep" not in nodes.compute_path_metrics(*_frames(), TAXONOMY, {}, {}, "r")[0]["path_choice"]
