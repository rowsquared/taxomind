"""
Backend selection for the model-based classifiers.

``choice_backends`` defines named backends (``type: laya`` or ``type: llm``).
``cascade.steps`` maps each cascade step (``topdown``, ``bottomup``,
``arbiter``) to one of them and ``path_choice.backend`` names the path
classifier's backend. Only backends in use are built, and cascade steps that
name the same backend share one instance (so a Laya checkpoint loads once).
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
    steps: Dict[str, Any],
    backends: Dict[str, Any],
    builder=build_chooser,
) -> Tuple[Chooser, Chooser, Chooser]:
    """Return the (topdown, bottomup, arbiter) choosers named in ``cascade.steps``."""
    backends = backends or {}
    steps = steps or {}
    built: Dict[str, Chooser] = {}
    out = []
    for step in STEPS:
        name = steps.get(step)
        if name not in backends:
            raise ValueError(
                f"cascade.steps.{step} = {name!r} is not defined in choice_backends "
                f"(available: {sorted(backends)})"
            )
        if name not in built:
            built[name] = builder(dict(backends[name]))
            logger.info(f"Backend {name!r}: {built[name].describe()}")
        out.append(built[name])
    logger.info("Cascade steps: " + ", ".join(f"{s}={steps[s]}" for s in STEPS))
    return out[0], out[1], out[2]


def load_backend(name: str, backends: Dict[str, Any], builder=build_chooser) -> Chooser:
    """Build one named backend."""
    backends = backends or {}
    if name not in backends:
        raise ValueError(f"Backend {name!r} is not defined in choice_backends (available: {sorted(backends)})")
    chooser = builder(dict(backends[name]))
    logger.info(f"Backend {name!r}: {chooser.describe()}")
    return chooser


def describe_backend(name: Optional[str], backends: Dict[str, Any]) -> Dict[str, Any]:
    """Config of one named backend, for reports (env var names only, never secrets)."""
    return {"backend": name, **dict((backends or {}).get(name) or {})}


def describe_steps(steps: Dict[str, Any], backends: Dict[str, Any]) -> Dict[str, Any]:
    """Self-describing record of which backend config ran each step (no secrets)."""
    steps = steps or {}
    return {step: describe_backend(steps.get(step), backends) for step in STEPS}
