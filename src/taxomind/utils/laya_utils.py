"""
Thin wrapper around the Laya decision model.

This is the only module that imports ``laya``. Everything else talks to
``LayaChooser.choose`` so tests can inject a fake agent.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_QUESTION_KEY = "decision"


@dataclass
class ChoiceResult:
    """Outcome of one discrete choice."""

    code: Optional[str]
    probs: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None
    model_called: bool = False
    tokens: int = 0
    # Where the confidence comes from: "laya", "logprobs", "self_reported", "single_option" or None.
    conf_source: Optional[str] = None


def _is_blank(text: Any) -> bool:
    if text is None:
        return True
    if isinstance(text, float) and math.isnan(text):
        return True
    return not str(text).strip()


class LayaChooser:
    """Ask a Laya agent to pick exactly one option key for a text."""

    def __init__(
        self,
        agent: Any,
        max_len: int = 1024,
        chars_per_token: float = 4.0,
        head_max_len: Optional[int] = None,
    ):
        self._agent = agent
        self.max_len = int(max_len)
        # Token budget for the whole option block; None = checkpoint default.
        self.head_max_len = None if head_max_len is None else int(head_max_len)
        self._chars_per_token = chars_per_token
        self.checkpoint: Optional[str] = None
        # Laya runs in-process; calls are made one at a time.
        self.max_concurrency = 1
        self.calls = 0
        self.over_length = 0
        self.options_collapsed = 0

    def describe(self) -> Dict[str, Any]:
        return {
            "type": "laya",
            "checkpoint": self.checkpoint,
            "max_len": self.max_len,
            "head_max_len": self.head_max_len,
        }

    def __deepcopy__(self, memo):
        # Holds a live model/client: copies (e.g. by a Kedro MemoryDataset when the
        # API injects a backend) share this instance instead of failing.
        return self

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str,
        max_len: int = 1024,
        device: Optional[str] = None,
        head_max_len: Optional[int] = None,
    ) -> "LayaChooser":
        """Load a checkpoint by Hub id, local path or Laya alias (e.g. "multilingual")."""
        try:
            import laya
        except ImportError as exc:
            raise ImportError(
                "The 'laya' package is required for cascade inference. "
                "Install it with: pip install laya"
            ) from exc

        agent = laya.load(checkpoint, device=device)
        logger.info(
            f"Loaded Laya checkpoint {checkpoint} (max_len={max_len}, "
            f"head_max_len={head_max_len or agent.cfg.get('head_max_len')})"
        )
        chooser = cls(agent, max_len=max_len, head_max_len=head_max_len)
        chooser.checkpoint = checkpoint
        return chooser

    def _estimate_over_length(self, text: str, options: Dict[str, str], instructions: str) -> bool:
        approx_tokens = (
            len(text)
            + len(instructions)
            + sum(len(k) + len(v) for k, v in options.items())
        ) / self._chars_per_token
        return approx_tokens > self.max_len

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

        text = str(text)
        question = {
            "type": "choice",
            "instructions": instructions,
            "criteria": dict(options),
        }
        self.calls += 1
        start = time.perf_counter()
        try:
            result = self._agent.predict(
                text,
                {_QUESTION_KEY: question},
                max_len=self.max_len,
                head_max_len=self.head_max_len,
            )
            answer = result["answers"][_QUESTION_KEY]
            code = answer.get("choice")
            probs = {
                str(k): float(v)
                for k, v in (answer.get("probabilities") or {}).items()
            }
        except Exception as exc:  # noqa: BLE001 - isolate per-query failures
            latency = (time.perf_counter() - start) * 1000.0
            return ChoiceResult(
                code=None,
                latency_ms=latency,
                error=f"{type(exc).__name__}: {exc}",
                model_called=True,
            )
        latency = (time.perf_counter() - start) * 1000.0

        usage = result.get("usage") if isinstance(result, dict) else None
        if isinstance(usage, dict) and "truncated" in usage:
            truncated = bool(usage["truncated"])
        else:
            truncated = self._estimate_over_length(text, options, instructions)
        if truncated:
            self.over_length += 1
        # Laya reports questions whose options were cut to identical token spans.
        if isinstance(usage, dict) and usage.get("options"):
            self.options_collapsed += 1

        if code not in options:
            return ChoiceResult(
                code=None,
                probs=probs,
                latency_ms=latency,
                error=f"invalid_choice: {code!r}",
                model_called=True,
            )
        return ChoiceResult(
            code=code, probs=probs, latency_ms=latency, model_called=True,
            conf_source="laya" if probs else None,
        )
