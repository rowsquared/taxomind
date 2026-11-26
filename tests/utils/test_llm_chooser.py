import math

import pytest
import requests

from taxomind.utils.llm_chooser import (
    LLMChooser,
    build_prompt,
    parse_choice,
    probs_from_logprobs,
)


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    """Replays queued responses (or raises queued exceptions) and records requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _openai_payload(content, logprobs=None, prompt_tokens=100, completion_tokens=2):
    choice = {"message": {"content": content}}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {
        "choices": [choice],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _lp(token, p, alts=None):
    alts = alts if alts is not None else [(token, p)]
    return {
        "token": token,
        "logprob": math.log(p),
        "top_logprobs": [{"token": t, "logprob": math.log(q)} for t, q in alts],
    }


def _chooser(session, **kwargs):
    kwargs.setdefault("api_key_env", None)
    kwargs.setdefault("retry_backoff", 0.0)
    return LLMChooser(session=session, **kwargs)


OPTIONS = {"X1": "Cooks", "X2": "Mechanics", "X3": "Teachers"}


# ------------------------------------------------------------------ helpers


def test_build_prompt_numbers_options_in_order():
    prompt, codes = build_prompt("I fix engines", OPTIONS, "Pick one.")
    assert codes == ["X1", "X2", "X3"]
    assert "1. Cooks\n2. Mechanics\n3. Teachers" in prompt
    assert "I fix engines" in prompt and prompt.startswith("Pick one.")
    assert "from 1 to 3" in prompt


@pytest.mark.parametrize(
    "content, expected",
    [("2", 2), (" 3.\n", 3), ('{"choice": 1}', 1), ("Option 2", 2), ("4", None), ("0", None), ("none", None), ("", None)],
)
def test_parse_choice(content, expected):
    assert parse_choice(content, 3) == expected


def test_probs_from_logprobs_renormalises_valid_numbers():
    tokens = [_lp("{", 0.99), _lp("2", 0.6, [("2", 0.6), ("1", 0.2), ("9", 0.1), ("x", 0.1)])]
    probs = probs_from_logprobs(tokens, ["X1", "X2", "X3"])
    assert set(probs) == {"X1", "X2"}
    assert probs["X2"] == pytest.approx(0.75)
    assert probs["X1"] == pytest.approx(0.25)


def test_probs_from_logprobs_without_numeric_token_is_empty():
    assert probs_from_logprobs([_lp("hello", 0.9)], ["X1", "X2"]) == {}
    assert probs_from_logprobs([], ["X1", "X2"]) == {}


# ------------------------------------------------------------------ openai


def test_openai_choice_with_logprobs_and_usage():
    session = FakeSession([FakeResponse(200, _openai_payload("2", [_lp("2", 0.8, [("2", 0.8), ("3", 0.2)])]))])
    chooser = _chooser(session, model="m", base_url="http://llm/v1/")
    result = chooser.choose("I fix engines", OPTIONS, "Pick one.")

    assert result.code == "X2" and result.error is None and result.model_called
    assert result.probs == pytest.approx({"X2": 0.8, "X3": 0.2})
    assert result.tokens == 102
    req = session.requests[0]
    assert req["url"] == "http://llm/v1/chat/completions"
    assert req["json"]["model"] == "m"
    assert req["json"]["temperature"] == 0.0
    assert req["json"]["logprobs"] is True and req["json"]["top_logprobs"] == 20
    assert req["headers"] == {}
    assert chooser.calls == 1 and chooser.prompt_tokens == 100 and chooser.completion_tokens == 2


def test_openai_without_logprobs_gives_empty_probs():
    session = FakeSession([FakeResponse(200, _openai_payload("1"))])
    chooser = _chooser(session, logprobs=False, temperature=None, max_tokens=None,
                       extra_body={"reasoning_effort": "low"})
    result = chooser.choose("text", OPTIONS, "Pick")
    assert result.code == "X1" and result.probs == {}
    body = session.requests[0]["json"]
    assert "temperature" not in body and "max_tokens" not in body and "logprobs" not in body
    assert body["reasoning_effort"] == "low"


def test_api_key_is_read_from_env(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    session = FakeSession([FakeResponse(200, _openai_payload("1"))])
    chooser = LLMChooser(session=session, api_key_env="TEST_LLM_KEY")
    chooser.choose("text", OPTIONS, "Pick")
    assert session.requests[0]["headers"] == {"Authorization": "Bearer secret"}
    assert "secret" not in str(chooser.describe())


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_LLM_KEY"):
        LLMChooser(api_key_env="TEST_LLM_KEY")


def test_unknown_provider_rejected():
    with pytest.raises(ValueError, match="provider"):
        LLMChooser(provider="nope", api_key_env=None)


def test_invalid_answer_is_an_error_not_a_guess():
    session = FakeSession([FakeResponse(200, _openai_payload("7"))])
    result = _chooser(session).choose("text", OPTIONS, "Pick")
    assert result.code is None
    assert result.error.startswith("invalid_choice")
    assert result.model_called


def test_retries_transient_errors_then_succeeds():
    session = FakeSession([
        FakeResponse(429, text="rate limited"),
        requests.ConnectionError("down"),
        FakeResponse(200, _openai_payload("3")),
    ])
    result = _chooser(session, max_retries=3).choose("text", OPTIONS, "Pick")
    assert result.code == "X3"
    assert len(session.requests) == 3


def test_non_retryable_status_fails_without_retry():
    session = FakeSession([FakeResponse(400, text="bad model")])
    result = _chooser(session, max_retries=3).choose("text", OPTIONS, "Pick")
    assert result.code is None
    assert "HTTP 400" in result.error
    assert len(session.requests) == 1


def test_gives_up_after_max_retries():
    session = FakeSession([FakeResponse(503)] * 3)
    result = _chooser(session, max_retries=2).choose("text", OPTIONS, "Pick")
    assert "HTTP 503" in result.error
    assert len(session.requests) == 3


def test_trivial_cases_skip_the_model():
    session = FakeSession([])
    chooser = _chooser(session)
    assert chooser.choose("text", {"X1": "only"}, "Pick").code == "X1"
    assert chooser.choose("text", {}, "Pick").error == "no_options"
    assert chooser.choose("  ", OPTIONS, "Pick").error == "empty_query"
    assert session.requests == [] and chooser.calls == 0


# ------------------------------------------------------------------ ollama


def test_ollama_native_api():
    payload = {
        "message": {"content": "1"},
        "logprobs": [_lp("1", 0.9, [("1", 0.9), ("2", 0.1)])],
        "prompt_eval_count": 50,
        "eval_count": 1,
    }
    session = FakeSession([FakeResponse(200, payload)])
    chooser = _chooser(session, provider="ollama", model="qwen", base_url="http://localhost:11434")
    result = chooser.choose("text", OPTIONS, "Pick")

    assert result.code == "X1"
    assert result.probs == pytest.approx({"X1": 0.9, "X2": 0.1})
    assert result.tokens == 51
    req = session.requests[0]
    assert req["url"] == "http://localhost:11434/api/chat"
    assert req["json"]["stream"] is False
    assert req["json"]["options"] == {"temperature": 0.0, "num_predict": 16}


def test_from_config_ignores_type_key():
    chooser = LLMChooser.from_config({"type": "llm", "provider": "ollama", "model": "q", "api_key_env": None})
    assert chooser.describe()["model"] == "q"
    assert chooser.max_concurrency == 4
