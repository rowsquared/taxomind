"""Shared pytest fixtures."""

import pytest


class FakeAgent:
    """Stand-in for a Laya agent: picks the option key that appears as a token in the text."""

    def __init__(self, fail_if=None):
        self.calls = []
        self.fail_if = fail_if or (lambda text, criteria: False)

    def predict(self, state, questions, max_len=None, head_max_len=None):
        ((qname, question),) = questions.items()
        criteria = question["criteria"]
        self.calls.append(
            {
                "text": state,
                "options": list(criteria),
                "instructions": question["instructions"],
                "max_len": max_len,
                "head_max_len": head_max_len,
            }
        )
        if self.fail_if(state, criteria):
            raise RuntimeError("boom")
        tokens = set(str(state).split())
        hits = [key for key in criteria if key in tokens]
        pick = hits[0] if hits else next(iter(criteria))
        rest = (1.0 - 0.9) / max(len(criteria) - 1, 1)
        probs = {key: (0.9 if key == pick else rest) for key in criteria}
        return {"answers": {qname: {"choice": pick, "probabilities": probs}}}


@pytest.fixture
def fake_agent():
    return FakeAgent()
