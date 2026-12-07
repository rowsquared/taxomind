import pandas as pd
import pytest

from taxomind.pipelines.gold_audit import nodes
from taxomind.utils.llm_chooser import LLMReply

TAX = pd.DataFrame(
    [("X", None, 1, "Ex"), ("X1", "X", 2, "Ex one"), ("X2", "X", 2, "Ex two"), ("Y", None, 1, "Why")],
    columns=["code", "parentCode", "level", "label"],
)


class FakeReviewer:
    max_concurrency = 1
    prompt_tokens, completion_tokens = 10, 5

    def __init__(self):
        self.prompts = []

    def describe(self):
        return {"model": "fake-sonnet"}

    def ask(self, system, prompt, schema):
        self.prompts.append(prompt)
        # find candidate numbers by code in the prompt
        lines = [l for l in prompt.splitlines() if l[:1].isdigit()]
        num = {l.split()[1]: int(l.split(".")[0]) for l in lines}
        fits = {"X1": "too_specific", "X2": "wrong", "X": "correct", "Y": "wrong"}
        return LLMReply(tokens=7, answer=schema(
            verdicts=[{"candidate": n, "fit": fits[c]} for c, n in num.items()],
            best_code="X", record_quality="insufficient", reason="vague",
        ))


def test_audit_is_blind_and_maps_verdicts_back(tmp_path):
    run = tmp_path / "pe" / "r1"
    run.mkdir(parents=True)
    pd.DataFrame({"query_id": [0, 1], "path_choice_code": ["X", "Y"], "current_code": ["X2", "X1"]}).to_csv(
        run / "comparison.csv", index=False)
    queries = pd.DataFrame({"query_id": [0, 1], "text": ["t0", "t1"], "prompt_text": ["Job: a", "Job: b"]})
    gold = pd.DataFrame({"query_id": [0, 1], "target_code": ["X1", "X1"]})
    params = {"backend": "x", "predictions_run": "r1", "predictions_dir": str(tmp_path / "pe"), "use_reference": False}
    reviewer = FakeReviewer()
    audit, summary = nodes.audit_gold_labels(queries, gold, {"T": lambda: TAX}, "T", params, {}, None, chooser=reviewer)

    assert "gold" not in reviewer.prompts[0].lower() and "Job: a" in reviewer.prompts[0]
    assert "Path: [1] Ex > [2] Ex one" in reviewer.prompts[0]
    row0 = audit.set_index("query_id").loc[0]
    assert (row0["gold_verdict"], row0["prediction_verdict"], row0["current_verdict"]) == ("too_specific", "correct", "wrong")
    assert audit.loc[1, "candidates"].__len__() == 2            # X1 shared by gold and current: shown once
    assert summary["verdict_share"]["gold"]["too_specific"] == 1.0
    assert summary["gold_questionable_rate"] == 1.0
    assert summary["accuracy_vs_reviewed"] == {"gold": 1.0, "prediction": 0.5, "current": 1.0}
    assert summary["reviewer"] == "fake-sonnet" and summary["input_tokens"] == 10

