"""
Backend selection for the cascade's discrete choices.

``cascade.backends`` defines named backends (``type: laya`` or ``type: llm``)
and ``cascade.steps`` maps each step (``topdown``, ``bottomup``, ``arbiter``)
to one of them. Only backends that a step uses are built, and steps that name
the same backend share one instance (so a Laya checkpoint loads once).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Protocol, Tuple

from taxomind.utils.laya_utils import ChoiceResult, LayaChooser

logger = logging.getLogger(__name__)

STEPS = ("topdown", "bottomup", "arbiter")


class Chooser(Protocol):
    """What the cascade needs from a backend."""

    max_len: Optional[int]
    max_concurrency: int
    calls: int
    over_length: int
    options_collapsed: int

    def choose(self, text: Any, options: Dict[str, str], instructions: str) -> ChoiceResult: ...

    def describe(self) -> Dict[str, Any]: ...


def build_chooser(config: Dict[str, Any]) -> Chooser:
    """Build one backend from its config block."""
    kind = config.get("type")
    if kind == "laya":
        return LayaChooser.from_checkpoint(
            config.get("checkpoint", "multilingual"),
            max_len=int(config.get("max_len", 1024)),
            device=config.get("device"),
            head_max_len=config.get("head_max_len"),
        )
    if kind == "llm":
        from taxomind.utils.llm_chooser import LLMChooser

        return LLMChooser.from_config(config)
    raise ValueError(f"Unknown cascade backend type {kind!r}; use 'laya' or 'llm'")


def load_step_choosers(
    cascade_params: Dict[str, Any],
    builder=build_chooser,
) -> Tuple[Chooser, Chooser, Chooser]:
    """Return the (topdown, bottomup, arbiter) choosers named in ``cascade.steps``."""
    backends = cascade_params.get("backends") or {}
    steps = cascade_params.get("steps") or {}
    built: Dict[str, Chooser] = {}
    out = []
    for step in STEPS:
        name = steps.get(step)
        if name not in backends:
            raise ValueError(
                f"cascade.steps.{step} = {name!r} is not defined in cascade.backends "
                f"(available: {sorted(backends)})"
            )
        if name not in built:
            built[name] = builder(dict(backends[name]))
            logger.info(f"Cascade backend {name!r}: {built[name].describe()}")
        out.append(built[name])
    logger.info("Cascade steps: " + ", ".join(f"{s}={steps[s]}" for s in STEPS))
    return out[0], out[1], out[2]


def describe_steps(cascade_params: Dict[str, Any]) -> Dict[str, Any]:
    """Self-describing record of which backend config ran each step (no secrets)."""
    backends = cascade_params.get("backends") or {}
    steps = cascade_params.get("steps") or {}
    return {
        step: {"backend": steps.get(step), **dict(backends.get(steps.get(step)) or {})}
        for step in STEPS
    }
