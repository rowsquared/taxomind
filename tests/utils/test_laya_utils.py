import importlib.util

import pytest

from taxomind.utils.laya_utils import ChoiceResult, LayaChooser
from tests.conftest import FakeAgent


def test_choose_returns_selected_key_and_probs(fake_agent):
    chooser = LayaChooser(fake_agent, max_len=512)
    result = chooser.choose("I fix B cars", {"A": "teaching", "B": "repair"}, "pick")
    assert result.code == "B"
    assert result.error is None
    assert result.model_called is True
    assert pytest.approx(sum(result.probs.values())) == 1.0
    assert fake_agent.calls[0]["max_len"] == 512
    assert chooser.calls == 1


def test_single_option_is_auto_selected_without_model_call(fake_agent):
    chooser = LayaChooser(fake_agent)
    result = chooser.choose("anything", {"X": "only"}, "pick")
    assert result == ChoiceResult(code="X", probs={"X": 1.0})
    assert fake_agent.calls == []


def test_no_options_is_an_error(fake_agent):
    result = LayaChooser(fake_agent).choose("text", {}, "pick")
    assert result.code is None and result.error == "no_options"


@pytest.mark.parametrize("text", ["", "   ", None, float("nan")])
def test_empty_query_is_an_error_without_model_call(fake_agent, text):
    result = LayaChooser(fake_agent).choose(text, {"A": "a", "B": "b"}, "pick")
    assert result.code is None and result.error == "empty_query"
    assert fake_agent.calls == []


def test_model_exception_is_captured():
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    result = LayaChooser(agent).choose("text", {"A": "a", "B": "b"}, "pick")
    assert result.code is None
    assert result.error.startswith("RuntimeError: boom")
    assert result.model_called is True


def test_choice_outside_options_is_invalid():
    class RogueAgent:
        def predict(self, state, questions, max_len=None, head_max_len=None):
            ((qname, _),) = questions.items()
            return {"answers": {qname: {"choice": "Z", "probabilities": {"Z": 1.0}}}}

    result = LayaChooser(RogueAgent()).choose("text", {"A": "a", "B": "b"}, "pick")
    assert result.code is None
    assert result.error == "invalid_choice: 'Z'"


def test_over_length_inputs_are_counted(fake_agent):
    chooser = LayaChooser(fake_agent, max_len=10, chars_per_token=1.0)
    chooser.choose("a long query text", {"A": "a", "B": "b"}, "pick")
    assert chooser.over_length == 1


def test_over_length_prefers_sdk_truncation_flag():
    class TruncatingAgent:
        def __init__(self, truncated):
            self.truncated = truncated

        def predict(self, state, questions, max_len=None, head_max_len=None):
            ((qname, _),) = questions.items()
            return {
                "answers": {qname: {"choice": "A", "probabilities": {"A": 0.6, "B": 0.4}}},
                "usage": {"truncated": self.truncated},
            }

    long_but_fits = LayaChooser(TruncatingAgent(False), max_len=1, chars_per_token=1.0)
    long_but_fits.choose("long text", {"A": "a", "B": "b"}, "pick")
    assert long_but_fits.over_length == 0

    short_but_cut = LayaChooser(TruncatingAgent(True), max_len=1024)
    short_but_cut.choose("short", {"A": "a", "B": "b"}, "pick")
    assert short_but_cut.over_length == 1


def test_head_max_len_is_forwarded_to_the_agent(fake_agent):
    LayaChooser(fake_agent, max_len=2048, head_max_len=768).choose("x", {"A": "a", "B": "b"}, "pick")
    LayaChooser(fake_agent).choose("x", {"A": "a", "B": "b"}, "pick")
    assert fake_agent.calls[0]["head_max_len"] == 768
    assert fake_agent.calls[1]["head_max_len"] is None   # None -> checkpoint default


def test_collapsed_options_are_counted():
    class CollapsingAgent:
        def predict(self, state, questions, max_len=None, head_max_len=None):
            ((qname, _),) = questions.items()
            return {
                "answers": {qname: {"choice": "A", "probabilities": {"A": 0.6, "B": 0.4}}},
                "usage": {"truncated": False, "options": {qname: {"total": 2, "distinct": 1, "tokens_per_option": 4}}},
            }

    chooser = LayaChooser(CollapsingAgent())
    chooser.choose("x", {"A": "a", "B": "b"}, "pick")
    assert chooser.options_collapsed == 1
    assert chooser.over_length == 0


def test_from_checkpoint_without_laya_raises_install_hint(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "laya":
            raise ImportError("no laya")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="pip install laya"):
        LayaChooser.from_checkpoint("multilingual")


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("laya") is None, reason="laya not installed")
def test_real_checkpoint_returns_valid_distribution():
    chooser = LayaChooser.from_checkpoint("multilingual", max_len=1024)
    options = {"T": "teacher in a primary school", "D": "software developer", "N": "nurse in a hospital"}
    for text in ["Insegno ai bambini delle elementari", "I write Python backend services", "Cuido pacientes en el hospital"]:
        result = chooser.choose(text, options, "Which occupation does the text describe?")
        assert result.error is None, result.error
        assert result.code in options
        assert pytest.approx(sum(result.probs.values()), abs=1e-3) == 1.0
