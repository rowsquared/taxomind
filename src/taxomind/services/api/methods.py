"""Classification methods offered by ``/classify`` besides the trained engine.

The LLM path choice runs on the caller's own provider key, sent in the
``X-LLM-API-Key`` header. The key is used to build the job's LLM client and is
never written to the job store, Kedro parameters or logs.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Any, Dict, Optional

from taxomind.services.api.base_service import PROJECT_PATH
from taxomind.services.api.models.inference import InferenceMethod

logger = logging.getLogger(__name__)


class MethodError(ValueError):
    """The request asks for a method or backend this server cannot run."""


@lru_cache(maxsize=1)
def model_params() -> Dict[str, Any]:
    """``choice_backends`` and ``path_choice`` from the project config (base + local)."""
    from kedro.config import OmegaConfigLoader

    loader = OmegaConfigLoader(
        conf_source=str(PROJECT_PATH / "conf"), base_env="base", default_run_env="local"
    )
    params = loader["parameters"]
    return {
        "choice_backends": dict(params.get("choice_backends") or {}),
        "path_choice": dict(params.get("path_choice") or {}),
    }


def resolve_llm_backend(name: Optional[str], params: Optional[Dict[str, Any]] = None) -> str:
    """The LLM backend to use: the requested one, else ``path_choice.backend``."""
    params = params or model_params()
    backends = params["choice_backends"]
    llm_names = sorted(n for n, c in backends.items() if (c or {}).get("type") == "llm")
    if name:
        if name not in llm_names:
            raise MethodError(f"llmBackend {name!r} is not an LLM backend; use one of {llm_names}")
        return name
    default = params["path_choice"].get("backend")
    if default in llm_names:
        return default
    if "haiku" in llm_names:
        return "haiku"
    raise MethodError("No default LLM backend is configured on this server; set llmBackend")


def needs_llm_key(backend: str, params: Optional[Dict[str, Any]] = None) -> bool:
    """Whether the backend calls an authenticated provider (``api_key_env`` set)."""
    params = params or model_params()
    return bool((params["choice_backends"].get(backend) or {}).get("api_key_env"))


def validate_request(
    method: InferenceMethod,
    llm_backend: Optional[str],
    llm_api_key: Optional[str],
    params: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Check a request before a job is created; return the resolved LLM backend."""
    if method != InferenceMethod.llm_path_choice:
        if llm_backend:
            raise MethodError("llmBackend is only used with method 'llm_path_choice'")
        return None
    backend = resolve_llm_backend(llm_backend, params)
    if needs_llm_key(backend, params) and not llm_api_key:
        raise MethodError(
            "method 'llm_path_choice' needs your LLM provider API key in the X-LLM-API-Key header"
        )
    return backend


def build_llm_chooser(backend: str, api_key: Optional[str], params: Optional[Dict[str, Any]] = None) -> Any:
    """An LLM chooser for one job, authorised with the caller's key."""
    from taxomind.utils.llm_chooser import LLMChooser

    params = params or model_params()
    config = {k: v for k, v in params["choice_backends"][backend].items() if k != "type"}
    return LLMChooser(**config, api_key=api_key)


_laya_lock = threading.Lock()
_laya_chooser: Any = None


def laya_chooser(params: Optional[Dict[str, Any]] = None) -> Any:
    """The local Laya backend, loaded once per process."""
    global _laya_chooser
    if _laya_chooser is None:
        with _laya_lock:
            if _laya_chooser is None:
                from taxomind.utils.choosers import load_backend

                params = params or model_params()
                _laya_chooser = load_backend("laya", params["choice_backends"])
    return _laya_chooser
