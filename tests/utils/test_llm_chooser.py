import json
import math

import pytest
import requests

from taxomind.utils.llm_chooser import (
    ChoiceAnswer,
    LLMChooser,
    build_prompt,
    clamp_confidence,
    parse_answer,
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


def _answer(choice, confidence=0.7):
    return json.dumps({"choice": choice, "confidence": confidence})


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
    [("2", 2), (" 3.\n", 3), ("Option 2", 2), ("4", None), ("0", None), ("none", None), ("", None)],
)
def test_parse_choice(content, expected):
    assert parse_choice(content, 3) == expected


def test_parse_answer_validates_and_tolerates_surrounding_text():
    assert parse_answer('{"choice": 2, "confidence": 0.5}', ChoiceAnswer).choice == 2
    assert parse_answer('Sure: {"choice": 1, "confidence": 0.9} done', ChoiceAnswer).choice == 1
    with pytest.raises(Exception):
        parse_answer('{"choice": "two"}', ChoiceAnswer)


def test_clamp_confidence():
    assert clamp_confidence(1.7) == 1.0 and clamp_confidence(-1) == 0.0
    assert clamp_confidence("x") is None and clamp_confidence(float("nan")) is None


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


def test_openai_structured_choice_prefers_logprob_confidence():
    tokens = [_lp('{"', 0.99), _lp("choice", 0.99), _lp("2", 0.8, [("2", 0.8), ("3", 0.2)])]
    session = FakeSession([FakeResponse(200, _openai_payload(_answer(2, 0.95), tokens))])
    chooser = _chooser(session, model="m", base_url="http://llm/v1/")
    result = chooser.choose("I fix engines", OPTIONS, "Pick one.")

    assert result.code == "X2" and result.error is None and result.model_called
    assert result.probs == pytest.approx({"X2": 0.8, "X3": 0.2})
    assert result.conf_source == "logprobs"
    assert result.tokens == 102
    req = session.requests[0]
    assert req["url"] == "http://llm/v1/chat/completions"
    body = req["json"]
    assert body["model"] == "m" and body["temperature"] == 0.0
    assert body["logprobs"] is True and body["top_logprobs"] == 20
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["name"] == "ChoiceAnswer"
    assert set(schema["schema"]["required"]) == {"choice", "confidence"}
    assert schema["schema"]["additionalProperties"] is False
    assert req["headers"] == {}
    assert chooser.calls == 1 and chooser.prompt_tokens == 100 and chooser.completion_tokens == 2


def test_self_reported_confidence_when_no_logprobs():
    session = FakeSession([FakeResponse(200, _openai_payload(_answer(1, 0.4)))])
    chooser = _chooser(session, logprobs=False, temperature=None, max_tokens=None,
                       extra_body={"reasoning_effort": "low"})
    result = chooser.choose("text", OPTIONS, "Pick")
    assert result.code == "X1"
    assert result.probs == {"X1": 0.4} and result.conf_source == "self_reported"
    body = session.requests[0]["json"]
    assert "temperature" not in body and "max_tokens" not in body and "logprobs" not in body
    assert body["reasoning_effort"] == "low"


def test_logprobs_requested_but_missing_falls_back_to_self_report():
    session = FakeSession([FakeResponse(200, _openai_payload(_answer(3, 0.6)))])
    chooser = _chooser(session)
    result = chooser.choose("text", OPTIONS, "Pick")
    assert result.conf_source == "self_reported" and result.probs == {"X3": 0.6}
    assert chooser.missing_logprobs == 1


def test_plain_text_mode_accepts_bare_number():
    session = FakeSession([FakeResponse(200, _openai_payload("2"))])
    chooser = _chooser(session, structured_output=False, logprobs=False)
    result = chooser.choose("text", OPTIONS, "Pick")
    assert result.code == "X2" and result.probs == {} and result.conf_source is None
    assert "response_format" not in session.requests[0]["json"]


def test_server_ignoring_schema_still_yields_a_valid_number():
    session = FakeSession([FakeResponse(200, _openai_payload('{"choice": 1}'))])
    result = _chooser(session, logprobs=False).choose("text", OPTIONS, "Pick")
    assert result.code == "X1" and result.conf_source is None


def test_api_key_is_read_from_env(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    session = FakeSession([FakeResponse(200, _openai_payload(_answer(1)))])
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


@pytest.mark.parametrize("content, error", [
    (_answer(7), "invalid_choice"),
    ("not json", "invalid_output"),
    ('{"choice": 9}', "invalid_output"),
])
def test_invalid_answers_are_errors_not_guesses(content, error):
    session = FakeSession([FakeResponse(200, _openai_payload(content))])
    result = _chooser(session).choose("text", OPTIONS, "Pick")
    assert result.code is None
    assert result.error.startswith(error)
    assert result.model_called


def test_retries_transient_errors_then_succeeds():
    session = FakeSession([
        FakeResponse(429, text="rate limited"),
        requests.ConnectionError("down"),
        FakeResponse(200, _openai_payload(_answer(3))),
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
    single = chooser.choose("text", {"X1": "only"}, "Pick")
    assert single.code == "X1" and single.conf_source == "single_option"
    assert chooser.choose("text", {}, "Pick").error == "no_options"
    assert chooser.choose("  ", OPTIONS, "Pick").error == "empty_query"
    assert session.requests == [] and chooser.calls == 0


# ------------------------------------------------------------------ ollama


def test_ollama_native_api_with_schema_format():
    payload = {
        "message": {"content": _answer(1, 0.3)},
        "logprobs": [_lp("1", 0.9, [("1", 0.9), ("2", 0.1)])],
        "prompt_eval_count": 50,
        "eval_count": 1,
    }
    session = FakeSession([FakeResponse(200, payload)])
    chooser = _chooser(session, provider="ollama", model="qwen", base_url="http://localhost:11434")
    result = chooser.choose("text", OPTIONS, "Pick")

    assert result.code == "X1" and result.conf_source == "logprobs"
    assert result.probs == pytest.approx({"X1": 0.9, "X2": 0.1})
    assert result.tokens == 51
    req = session.requests[0]
    assert req["url"] == "http://localhost:11434/api/chat"
    assert req["json"]["stream"] is False
    assert req["json"]["options"] == {"temperature": 0.0, "num_predict": 16}
    assert req["json"]["format"]["required"] == ["choice", "confidence"]


def test_from_config_ignores_type_key():
    chooser = LLMChooser.from_config({"type": "llm", "provider": "ollama", "model": "q", "api_key_env": None})
    assert chooser.describe()["model"] == "q"
    assert chooser.max_concurrency == 4


# ------------------------------------------------------------------ anthropic


class _Block:
    def __init__(self, type_, text=""):
        self.type = type_
        self.text = text


class _Usage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _Message:
    def __init__(self, blocks, stop_reason="end_turn", usage=(80, 5), parsed=None):
        self.content = blocks
        self.stop_reason = stop_reason
        self.usage = _Usage(*usage)
        self.parsed_output = parsed


class FakeAnthropic:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = self

    def _next(self, kind, kwargs):
        self.calls.append((kind, kwargs))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def parse(self, **kwargs):
        return self._next("parse", kwargs)

    def create(self, **kwargs):
        return self._next("create", kwargs)


def _claude(client, **kwargs):
    return LLMChooser(provider="anthropic", model="claude-haiku-5-5", api_key_env=None, client=client, **kwargs)


def test_anthropic_structured_choice_uses_parse_and_self_reported_confidence():
    parsed = ChoiceAnswer(choice=3, confidence=0.85)
    client = FakeAnthropic([_Message([_Block("thinking"), _Block("text", _answer(3, 0.85))], parsed=parsed)])
    chooser = _claude(client, thinking="adaptive", effort="low", max_tokens=1024)
    result = chooser.choose("I teach kids", OPTIONS, "Pick one.")

    assert result.code == "X3" and result.error is None
    assert result.probs == {"X3": 0.85} and result.conf_source == "self_reported"
    assert result.tokens == 85
    kind, call = client.calls[0]
    assert kind == "parse" and call["output_format"] is ChoiceAnswer
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 1024
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_config"] == {"effort": "low"}
    assert call["messages"][0]["role"] == "user" and "3. Teachers" in call["messages"][0]["content"]
    assert "temperature" not in call and "system" in call
    assert chooser.missing_logprobs == 0
    assert chooser.describe()["logprobs"] is False


def test_anthropic_plain_mode_uses_create_and_omits_defaults():
    client = FakeAnthropic([_Message([_Block("text", "1")])])
    result = _claude(client, structured_output=False).choose("text", OPTIONS, "Pick")
    kind, call = client.calls[0]
    assert kind == "create" and result.code == "X1"
    assert "thinking" not in call and "output_config" not in call


def test_anthropic_refusal_and_truncation_are_errors():
    client = FakeAnthropic([
        _Message([], stop_reason="refusal"),
        _Message([_Block("thinking")], stop_reason="max_tokens"),
        RuntimeError("APIConnectionError"),
    ])
    chooser = _claude(client)
    assert "refusal" in chooser.choose("text", OPTIONS, "Pick").error
    assert "max_tokens" in chooser.choose("text", OPTIONS, "Pick").error
    assert "APIConnectionError" in chooser.choose("text", OPTIONS, "Pick").error


def test_anthropic_backend_from_config_builds_sdk_client(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setenv("TEST_CLAUDE_KEY", "sk-ant-test")
    chooser = LLMChooser.from_config({
        "type": "llm", "provider": "anthropic", "model": "claude-haiku-5-5",
        "api_key_env": "TEST_CLAUDE_KEY", "max_retries": 1, "timeout": 5,
    })
    assert isinstance(chooser._client, anthropic.Anthropic)
    assert chooser._client.max_retries == 1


def test_anthropic_workspace_header_from_env(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("TEST_CLAUDE_KEY", "sk-ant-test")
    monkeypatch.setenv("TEST_WORKSPACE", "wrkspc_123")
    chooser = LLMChooser(provider="anthropic", api_key_env="TEST_CLAUDE_KEY",
                         workspace_id_env="TEST_WORKSPACE")
    assert chooser._client.default_headers.get("anthropic-workspace-id") == "wrkspc_123"
