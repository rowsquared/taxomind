import pytest

from taxomind.utils import choosers
from taxomind.utils.llm_chooser import LLMChooser


def _params(steps):
    return steps, {
            "laya": {"type": "laya", "checkpoint": "multilingual"},
            "llm": {"type": "llm", "provider": "openai", "model": "m", "api_key_env": None},
        }


class Built:
    def __init__(self, config):
        self.config = config

    def describe(self):
        return dict(self.config)


def test_steps_naming_same_backend_share_one_instance():
    built = []

    def builder(config):
        built.append(config["type"])
        return Built(config)

    td, bu, arb = choosers.load_step_choosers(
        *_params({"topdown": "laya", "bottomup": "laya", "arbiter": "llm"}), builder=builder
    )
    assert td is bu and td is not arb
    assert sorted(built) == ["laya", "llm"]
    assert arb.config["model"] == "m"


def test_unused_backends_are_not_built():
    built = []
    choosers.load_step_choosers(
        *_params({"topdown": "llm", "bottomup": "llm", "arbiter": "llm"}),
        builder=lambda c: built.append(c["type"]) or Built(c),
    )
    assert built == ["llm"]


def test_unknown_step_backend_is_a_clear_error():
    with pytest.raises(ValueError, match="cascade.steps.arbiter = 'gpt'"):
        choosers.load_step_choosers(
            *_params({"topdown": "laya", "bottomup": "laya", "arbiter": "gpt"}), builder=Built
        )


def test_build_chooser_llm_and_unknown_type():
    chooser = choosers.build_chooser({"type": "llm", "provider": "ollama", "model": "q", "api_key_env": None})
    assert isinstance(chooser, LLMChooser)
    with pytest.raises(ValueError, match="backend type"):
        choosers.build_chooser({"type": "magic"})


def test_build_chooser_laya_uses_checkpoint_settings(monkeypatch):
    seen = {}

    def fake_from_checkpoint(checkpoint, max_len, device, head_max_len):
        seen.update(checkpoint=checkpoint, max_len=max_len, device=device, head_max_len=head_max_len)
        return "chooser"

    monkeypatch.setattr(choosers.LayaChooser, "from_checkpoint", staticmethod(fake_from_checkpoint))
    out = choosers.build_chooser({"type": "laya", "checkpoint": "ck", "max_len": 512, "head_max_len": 300})
    assert out == "chooser"
    assert seen == {"checkpoint": "ck", "max_len": 512, "device": None, "head_max_len": 300}


def test_describe_steps_records_backend_per_step():
    desc = choosers.describe_steps(*_params({"topdown": "laya", "bottomup": "llm", "arbiter": "llm"}))
    assert desc["topdown"]["backend"] == "laya"
    assert desc["bottomup"]["model"] == "m"
    assert desc["arbiter"]["type"] == "llm"


def test_load_backend_by_name():
    steps, backends = _params({})
    assert choosers.load_backend("llm", backends, builder=Built).config["model"] == "m"
    with pytest.raises(ValueError, match="'nope'"):
        choosers.load_backend("nope", backends, builder=Built)
