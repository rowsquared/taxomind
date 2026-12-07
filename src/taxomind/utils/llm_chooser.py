"""
Prompted LLM backend for discrete choices.

``LLMChooser.ask`` sends one prompt and returns a reply validated against a
Pydantic model. ``LLMChooser.choose`` builds on it with the same
``choose(text, options, instructions)`` contract as ``LayaChooser``, so the
cascade can use either for any step; the path classifier calls ``ask``
directly with its own answer model.

Providers:
- ``openai``: any OpenAI-compatible ``/chat/completions`` API (OpenAI, Azure
  OpenAI-compatible gateways, OpenRouter, vLLM, LM Studio, Ollama's ``/v1``).
- ``ollama``: Ollama's native ``/api/chat``.
- ``anthropic``: Claude models through the official ``anthropic`` SDK
  (credentials: ``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).

Output validation: with ``structured_output`` on (default) the API is asked
for JSON matching the answer model's schema (Anthropic ``messages.parse``,
OpenAI ``response_format: json_schema``, Ollama ``format``) and the reply is
validated with Pydantic; numbers outside the offered range are errors, never
guesses.

Confidence: when the server returns token log-probabilities (OpenAI-compatible
APIs, Ollama >= 0.12) the option probabilities come from the answer number's
top log-probs (``conf_source="logprobs"``). Otherwise the model's own
``confidence`` field is used (``conf_source="self_reported"``): useful for
ranking, but not calibrated. The Anthropic API has no log-probs.

A ``.env`` file in the project is loaded (without overriding variables that
are already set) so API keys kept there are found by ``kedro run``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from taxomind.utils.laya_utils import ChoiceResult, _is_blank



def _env_or_dotenv(name: Optional[str]) -> Optional[str]:
    """``os.environ[name]``, else that one entry of the project's ``.env``.

    Only the requested variable is read, and ``os.environ`` is not changed, so
    importing this module never alters settings of the API process.
    """
    if not name:
        return None
    value = os.getenv(name)
    if value:
        return value
    try:
        from dotenv import dotenv_values, find_dotenv
    except ImportError:  # pragma: no cover
        return None
    path = find_dotenv(usecwd=True)
    return (dotenv_values(path).get(name) or None) if path else None

logger = logging.getLogger(__name__)

PROVIDERS = ("openai", "ollama", "anthropic")
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
_NUMBER = re.compile(r"\d+")
_JSON_OBJECT = re.compile(r"\{.*\}", re.S)

CHOICE_SYSTEM_PROMPT = (
    "You are a precise classification assistant. You are given a text and a "
    "numbered list of categories. Pick exactly one category and say how "
    "confident you are that it is correct, from 0 (guess) to 1 (certain)."
)


# ============================================================================
# Answer models
# ============================================================================


class ChoiceAnswer(BaseModel):
    """One option picked from a numbered list."""

    model_config = ConfigDict(extra="forbid")

    choice: int = Field(description="Number of the chosen category.")
    confidence: float = Field(description="Confidence that the choice is correct, 0 to 1.")


class LLMError(RuntimeError):
    """A request that failed after all retries, or an unusable reply."""


@dataclass
class LLMReply:
    """Outcome of one ``ask`` call."""

    answer: Optional[BaseModel] = None
    content: str = ""
    token_logprobs: List[Dict[str, Any]] = field(default_factory=list)
    tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None


# ============================================================================
# Helpers
# ============================================================================


def build_prompt(text: str, options: Dict[str, str], instructions: str) -> Tuple[str, List[str]]:
    """Return the user message and the option codes in display order (1-based)."""
    codes = list(options)
    lines = [f"{i}. {options[code]}" for i, code in enumerate(codes, start=1)]
    prompt = (
        f"{instructions.strip()}\n\n"
        f"Text:\n{text.strip()}\n\n"
        "Categories:\n" + "\n".join(lines) + "\n\n"
        f"Answer with the number of one category, from 1 to {len(codes)}, and your confidence."
    )
    return prompt, codes


def parse_choice(content: str, n_options: int) -> Optional[int]:
    """First integer in the reply, if it is a valid 1-based option index."""
    match = _NUMBER.search(content or "")
    if not match:
        return None
    index = int(match.group())
    return index if 1 <= index <= n_options else None


def probs_from_logprobs(
    token_logprobs: List[Dict[str, Any]], codes: List[str]
) -> Dict[str, float]:
    """Option probabilities from the first numeric answer token's top log-probs.

    ``token_logprobs`` is a list of ``{"token", "logprob", "top_logprobs": [...]}``
    (the shape both OpenAI and Ollama return). Candidates that are not valid
    option numbers are dropped and the rest renormalised.
    """
    for entry in token_logprobs or []:
        token = str(entry.get("token", "")).strip()
        if not token.isdigit():
            continue
        alternatives = entry.get("top_logprobs") or [entry]
        mass: Dict[str, float] = {}
        for alt in alternatives:
            alt_token = str(alt.get("token", "")).strip()
            if not alt_token.isdigit():
                continue
            index = int(alt_token)
            if 1 <= index <= len(codes):
                code = codes[index - 1]
                mass[code] = mass.get(code, 0.0) + math.exp(float(alt["logprob"]))
        total = sum(mass.values())
        return {code: p / total for code, p in mass.items()} if total > 0 else {}
    return {}


def _json_schema(model: Type[BaseModel]) -> Dict[str, Any]:
    schema = model.model_json_schema()
    schema.setdefault("additionalProperties", False)
    return schema


def parse_answer(content: str, model: Type[BaseModel]) -> BaseModel:
    """Validate a JSON reply (tolerating text around the object)."""
    try:
        return model.model_validate_json(content)
    except ValidationError:
        match = _JSON_OBJECT.search(content or "")
        if not match:
            raise
        return model.model_validate(json.loads(match.group()))


def clamp_confidence(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return min(1.0, max(0.0, number))


# ============================================================================
# Chooser
# ============================================================================


class LLMChooser:
    """Ask a prompted LLM for validated discrete answers."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4.1-mini",
        base_url: Optional[str] = None,
        api_key_env: Optional[str] = "OPENAI_API_KEY",
        temperature: Optional[float] = 0.0,
        max_tokens: Optional[int] = 16,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
        logprobs: bool = True,
        top_logprobs: int = 20,
        concurrency: int = 4,
        extra_body: Optional[Dict[str, Any]] = None,
        thinking: Optional[str] = None,
        effort: Optional[str] = None,
        structured_output: bool = True,
        workspace_id_env: Optional[str] = "ANTHROPIC_WORKSPACE_ID",
        api_key: Optional[str] = None,
        session: Any = None,
        client: Any = None,
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown LLM provider {provider!r}; use one of {PROVIDERS}")
        self.provider = provider
        self.model = model
        default_url = {
            "openai": "https://api.openai.com/v1",
            "ollama": "http://localhost:11434",
            "anthropic": None,
        }[provider]
        self.base_url = (base_url or default_url or "").rstrip("/") or None
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        # The Anthropic API has no log-probs.
        self.logprobs = bool(logprobs) and provider != "anthropic"
        self.top_logprobs = int(top_logprobs)
        self.max_concurrency = max(1, int(concurrency))
        self.extra_body = dict(extra_body or {})
        # Anthropic only: thinking mode ("adaptive" | "disabled" | None = model default)
        # and output_config.effort ("low" ... "max" | None = model default).
        self.thinking = thinking
        self.effort = effort
        self.structured_output = bool(structured_output)
        self._lock = threading.Lock()

        # An explicit key (e.g. the API caller's own) wins over the environment.
        # It is passed to the client only and never kept on the instance.
        explicit_key = bool(api_key)
        if not explicit_key:
            api_key = _env_or_dotenv(api_key_env)
        if provider == "anthropic":
            if client is None:
                try:
                    import anthropic
                except ImportError as exc:
                    raise ImportError(
                        "The 'anthropic' package is required for provider: anthropic. "
                        "Install it with: pip install anthropic"
                    ) from exc
                # Keys not scoped to a workspace must name one per request.
                # The server's workspace is not applied to a caller's own key.
                workspace_id = (
                    _env_or_dotenv(workspace_id_env) if not explicit_key else None
                )
                # No key in the env var: the SDK resolves ANTHROPIC_API_KEY,
                # ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile itself.
                client = anthropic.Anthropic(
                    api_key=api_key or None,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    max_retries=self.max_retries,
                    default_headers=(
                        {"anthropic-workspace-id": workspace_id} if workspace_id else None
                    ),
                )
            self._client = client
            self._session = None
            self._headers = {}
        elif api_key_env and not api_key and not explicit_key:
            raise ValueError(
                f"Environment variable {api_key_env} is not set; it holds the API key "
                f"for the {provider} backend (set api_key_env: null for servers without auth)"
            )
        else:
            self._client = None
            self._session = session or requests.Session()
            self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        # Counters shared with LayaChooser so the cascade logs the same way.
        self.max_len = None
        self.calls = 0
        self.over_length = 0
        self.options_collapsed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.missing_logprobs = 0

    def __deepcopy__(self, memo):
        # Holds a live model/client: copies (e.g. by a Kedro MemoryDataset when the
        # API injects a backend) share this instance instead of failing.
        return self

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "LLMChooser":
        kwargs = {k: v for k, v in config.items() if k != "type"}
        return cls(**kwargs)

    def describe(self) -> Dict[str, Any]:
        return {
            "type": "llm",
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": None if self.provider == "anthropic" else self.temperature,
            "logprobs": self.logprobs,
            "structured_output": self.structured_output,
            "thinking": self.thinking,
            "effort": self.effort,
        }

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _request_body(self, system: str, prompt: str, schema: Type[BaseModel]) -> Tuple[str, Dict[str, Any]]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        if self.provider == "openai":
            body: Dict[str, Any] = {"model": self.model, "messages": messages}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            if self.max_tokens is not None:
                body["max_tokens"] = int(self.max_tokens)
            if self.logprobs:
                body["logprobs"] = True
                body["top_logprobs"] = self.top_logprobs
            if self.structured_output:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": _json_schema(schema), "strict": True},
                }
            url = f"{self.base_url}/chat/completions"
        else:
            options: Dict[str, Any] = {}
            if self.temperature is not None:
                options["temperature"] = self.temperature
            if self.max_tokens is not None:
                options["num_predict"] = int(self.max_tokens)
            body = {"model": self.model, "messages": messages, "stream": False, "options": options}
            if self.logprobs:
                body["logprobs"] = True
                body["top_logprobs"] = self.top_logprobs
            if self.structured_output:
                body["format"] = _json_schema(schema)
            url = f"{self.base_url}/api/chat"
        body.update(self.extra_body)
        return url, body

    def _post(self, url: str, body: Dict[str, Any]) -> Dict[str, Any]:
        last_error = "no attempt"
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.post(
                    url, json=body, headers=self._headers, timeout=self.timeout
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code < 400:
                    return response.json()
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                if response.status_code not in _RETRY_STATUS:
                    break
            if attempt < self.max_retries:
                time.sleep(self.retry_backoff * (2 ** attempt))
        raise LLMError(last_error)

    def _parse_response(self, payload: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], int, int]:
        if self.provider == "openai":
            choice = (payload.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            token_logprobs = ((choice.get("logprobs") or {}).get("content")) or []
            usage = payload.get("usage") or {}
            return content, token_logprobs, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        content = (payload.get("message") or {}).get("content") or ""
        token_logprobs = payload.get("logprobs") or []
        return (
            content,
            token_logprobs,
            int(payload.get("prompt_eval_count") or 0),
            int(payload.get("eval_count") or 0),
        )

    def _call_anthropic(
        self, system: str, prompt: str, schema: Type[BaseModel]
    ) -> Tuple[Optional[BaseModel], str, int, int]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self.max_tokens or 1024),
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.thinking:
            kwargs["thinking"] = {"type": self.thinking}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.extra_body:
            kwargs["extra_body"] = dict(self.extra_body)
        if self.structured_output:
            response = self._client.messages.parse(output_format=schema, **kwargs)
        else:
            response = self._client.messages.create(**kwargs)
        usage = getattr(response, "usage", None)
        p_tok = int(getattr(usage, "input_tokens", 0) or 0)
        c_tok = int(getattr(usage, "output_tokens", 0) or 0)
        if response.stop_reason == "refusal":
            raise LLMError("refusal")
        content = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        if response.stop_reason == "max_tokens" and not content.strip():
            raise LLMError(f"max_tokens reached before an answer (max_tokens={kwargs['max_tokens']})")
        parsed = getattr(response, "parsed_output", None) if self.structured_output else None
        return parsed, content, p_tok, c_tok

    # ------------------------------------------------------------------
    # Generic validated call
    # ------------------------------------------------------------------

    def ask(self, system: str, prompt: str, schema: Type[BaseModel]) -> LLMReply:
        """One request; the reply is validated against ``schema``.

        Never raises for per-request failures: ``LLMReply.error`` is set instead.
        """
        with self._lock:
            self.calls += 1
        start = time.perf_counter()
        parsed: Optional[BaseModel] = None
        content, token_logprobs, p_tok, c_tok = "", [], 0, 0
        try:
            if self.provider == "anthropic":
                parsed, content, p_tok, c_tok = self._call_anthropic(system, prompt, schema)
            else:
                url, body = self._request_body(system, prompt, schema)
                payload = self._post(url, body)
                content, token_logprobs, p_tok, c_tok = self._parse_response(payload)
        except Exception as exc:  # noqa: BLE001 - isolate per-query failures
            return LLMReply(
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )
        latency = (time.perf_counter() - start) * 1000.0
        with self._lock:
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok
        reply = LLMReply(
            content=content,
            token_logprobs=token_logprobs,
            tokens=p_tok + c_tok,
            latency_ms=latency,
        )
        if parsed is None:
            try:
                parsed = parse_answer(content, schema)
            except (ValidationError, ValueError) as exc:
                reply.error = f"invalid_output: {content.strip()[:60]!r} ({type(exc).__name__})"
                return reply
        reply.answer = parsed
        return reply

    # ------------------------------------------------------------------
    # Choice
    # ------------------------------------------------------------------

    def choose(
        self,
        text: Any,
        options: Dict[str, str],
        instructions: str,
    ) -> ChoiceResult:
        if not options:
            return ChoiceResult(code=None, error="no_options")
        if _is_blank(text):
            return ChoiceResult(code=None, error="empty_query")
        if len(options) == 1:
            only = next(iter(options))
            return ChoiceResult(code=only, probs={only: 1.0}, conf_source="single_option")

        prompt, codes = build_prompt(str(text), options, instructions)
        reply = self.ask(CHOICE_SYSTEM_PROMPT, prompt, ChoiceAnswer)
        base = dict(latency_ms=reply.latency_ms, model_called=True, tokens=reply.tokens)

        index: Optional[int] = None
        confidence: Optional[float] = None
        if reply.answer is not None:
            index = reply.answer.choice if 1 <= reply.answer.choice <= len(codes) else None
            confidence = clamp_confidence(reply.answer.confidence)
        elif reply.content:
            # Plain-text mode, or a server that ignored the schema: accept the
            # first number when it is a valid option (confidence unknown).
            index = parse_choice(reply.content, len(codes))
        if reply.error and index is None:
            return ChoiceResult(code=None, error=reply.error, **base)
        if index is None:
            return ChoiceResult(
                code=None, error=f"invalid_choice: {reply.content.strip()[:50]!r}", **base
            )

        code = codes[index - 1]
        probs = probs_from_logprobs(reply.token_logprobs, codes) if self.logprobs else {}
        if probs and code in probs:
            return ChoiceResult(code=code, probs=probs, conf_source="logprobs", **base)
        if self.logprobs:
            with self._lock:
                self.missing_logprobs += 1
        if confidence is not None:
            return ChoiceResult(code=code, probs={code: confidence}, conf_source="self_reported", **base)
        return ChoiceResult(code=code, **base)
