"""
Prompted LLM backend for the cascade's discrete choices.

``LLMChooser`` has the same ``choose(text, options, instructions)`` contract as
``LayaChooser`` and returns the same ``ChoiceResult``, so the cascade can use
either for any step.

Providers:
- ``openai``: any OpenAI-compatible ``/chat/completions`` API (OpenAI, Azure
  OpenAI-compatible gateways, OpenRouter, vLLM, LM Studio, Ollama's ``/v1``).
- ``ollama``: Ollama's native ``/api/chat``.

Options are shown as a numbered list and the model answers with the number,
so it can never return a code that was not offered. When ``logprobs`` is on
and the server returns them, option probabilities come from the answer
token's top log-probabilities; otherwise ``probs`` is empty and the cascade
treats the confidence as unknown.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from taxomind.utils.laya_utils import ChoiceResult, _is_blank

logger = logging.getLogger(__name__)

PROVIDERS = ("openai", "ollama")
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
_NUMBER = re.compile(r"\d+")

SYSTEM_PROMPT = (
    "You are a precise classification assistant. You are given a text and a "
    "numbered list of categories. Pick exactly one category. Reply with the "
    "category number only, with no other words."
)


class LLMError(RuntimeError):
    """A request that failed after all retries."""


def build_prompt(text: str, options: Dict[str, str], instructions: str) -> Tuple[str, List[str]]:
    """Return the user message and the option codes in display order (1-based)."""
    codes = list(options)
    lines = [f"{i}. {options[code]}" for i, code in enumerate(codes, start=1)]
    prompt = (
        f"{instructions.strip()}\n\n"
        f"Text:\n{text.strip()}\n\n"
        "Categories:\n" + "\n".join(lines) + "\n\n"
        f"Answer with a single number from 1 to {len(codes)}."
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


class LLMChooser:
    """Ask a prompted LLM to pick exactly one option key for a text."""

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
        session: Any = None,
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown LLM provider {provider!r}; use one of {PROVIDERS}")
        self.provider = provider
        self.model = model
        default_url = "https://api.openai.com/v1" if provider == "openai" else "http://localhost:11434"
        self.base_url = (base_url or default_url).rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.logprobs = bool(logprobs)
        self.top_logprobs = int(top_logprobs)
        self.max_concurrency = max(1, int(concurrency))
        self.extra_body = dict(extra_body or {})
        self._session = session or requests.Session()
        self._lock = threading.Lock()

        api_key = os.getenv(api_key_env) if api_key_env else None
        if api_key_env and not api_key:
            raise ValueError(
                f"Environment variable {api_key_env} is not set; it holds the API key "
                f"for the {provider} backend (set api_key_env: null for servers without auth)"
            )
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        # Counters shared with LayaChooser so the cascade logs the same way.
        self.max_len = None
        self.calls = 0
        self.over_length = 0
        self.options_collapsed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.missing_logprobs = 0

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
            "temperature": self.temperature,
            "logprobs": self.logprobs,
        }

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _request_body(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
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
            return ChoiceResult(code=only, probs={only: 1.0})

        prompt, codes = build_prompt(str(text), options, instructions)
        url, body = self._request_body(prompt)
        with self._lock:
            self.calls += 1
        start = time.perf_counter()
        try:
            payload = self._post(url, body)
            content, token_logprobs, p_tok, c_tok = self._parse_response(payload)
        except Exception as exc:  # noqa: BLE001 - isolate per-query failures
            return ChoiceResult(
                code=None,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
                model_called=True,
            )
        latency = (time.perf_counter() - start) * 1000.0
        with self._lock:
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok

        probs = probs_from_logprobs(token_logprobs, codes) if self.logprobs else {}
        if self.logprobs and not probs:
            with self._lock:
                self.missing_logprobs += 1

        index = parse_choice(content, len(codes))
        if index is None:
            return ChoiceResult(
                code=None,
                probs=probs,
                latency_ms=latency,
                error=f"invalid_choice: {content.strip()[:50]!r}",
                model_called=True,
                tokens=p_tok + c_tok,
            )
        return ChoiceResult(
            code=codes[index - 1],
            probs=probs,
            latency_ms=latency,
            model_called=True,
            tokens=p_tok + c_tok,
        )
