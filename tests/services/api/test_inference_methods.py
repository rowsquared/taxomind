"""Tests for the /classify method parameter and the caller's LLM key."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import pytest
from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

from taxomind.services.api import methods
from taxomind.services.api.auth import verify_token
from taxomind.services.api.models.inference import InferenceMethod as M
from taxomind.services.api.routers import inference as inference_router
from taxomind.services.api.services import inference as inference_service
from taxomind.storage.job_store import get_job_store

PARAMS = {
    "choice_backends": {
        "laya": {"type": "laya"},
        "haiku": {"type": "llm", "provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"},
        "local": {"type": "llm", "provider": "ollama", "api_key_env": None},
    },
    "path_choice": {"backend": "haiku"},
}

KEY = "sk-test-caller-key"


@pytest.fixture(autouse=True)
def _params(monkeypatch):
    monkeypatch.setattr(methods, "model_params", lambda: PARAMS)


# -- validation ----------------------------------------------------------------


def test_engine_is_default_and_needs_no_key():
    assert methods.validate_request(M.engine, None, None) is None
    assert methods.validate_request(M.laya_cascade, None, None) is None
    assert methods.validate_request(M.laya_path_choice, None, None) is None


def test_llm_backend_only_with_llm_method():
    with pytest.raises(methods.MethodError, match="only used"):
        methods.validate_request(M.engine, "haiku", None)


def test_llm_path_choice_needs_key():
    with pytest.raises(methods.MethodError, match="X-LLM-API-Key"):
        methods.validate_request(M.llm_path_choice, None, None)
    assert methods.validate_request(M.llm_path_choice, None, KEY) == "haiku"


def test_llm_backend_must_be_an_llm_backend():
    with pytest.raises(methods.MethodError, match="not an LLM backend"):
        methods.validate_request(M.llm_path_choice, "laya", KEY)
    # A backend without api_key_env (local server) needs no key.
    assert methods.validate_request(M.llm_path_choice, "local", None) == "local"


def test_build_llm_chooser_uses_callers_key(monkeypatch):
    seen: Dict[str, Any] = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    import taxomind.utils.llm_chooser as llm_chooser

    monkeypatch.setattr(llm_chooser, "LLMChooser", FakeLLM)
    methods.build_llm_chooser("haiku", KEY)
    assert seen["api_key"] == KEY and seen["provider"] == "anthropic" and "type" not in seen


def test_llm_chooser_explicit_key_skips_env_and_workspace(monkeypatch):
    from taxomind.utils.llm_chooser import LLMChooser

    monkeypatch.setenv("SERVER_KEY", "server-key")
    monkeypatch.setenv("SERVER_WS", "server-ws")
    captured: Dict[str, Any] = {}

    import anthropic

    class FakeAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    chooser = LLMChooser(provider="anthropic", model="m", api_key_env="SERVER_KEY",
                         workspace_id_env="SERVER_WS", api_key=KEY)
    assert captured["api_key"] == KEY
    assert captured["default_headers"] is None
    assert KEY not in str(chooser.describe())


# -- service -------------------------------------------------------------------


class FakeStore:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, job_id, **kw):
        self.jobs[job_id] = {"job_id": job_id, **kw}
        return self.jobs[job_id]

    def update_job(self, job_id, **kw):
        self.jobs.setdefault(job_id, {"job_id": job_id}).update(kw)
        return self.jobs[job_id]

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def cancel_job(self, job_id):
        return self.jobs.get(job_id)


class FakeSession:
    def __init__(self, key: str, df: pd.DataFrame):
        self.key, self.df, self.calls = key, df, []

    def run(self, inputs: Optional[Dict[str, Any]] = None, parameters=None):
        self.calls.append({"inputs": inputs, "parameters": parameters})
        return {self.key: self.df}


TAXONOMY = pd.DataFrame(
    {
        "code": ["5", "51", "512", "5120"],
        "label": ["Service", "Personal Service", "Cooks", "Cooks"],
        "level": [1, 2, 3, 4],
        "parentCode": [None, "5", "51", "512"],
    }
)


def _service(monkeypatch, store, **sessions):
    monkeypatch.setattr(inference_service, "get_job_store", lambda: store, raising=False)
    import taxomind.services.api.base_service as base

    monkeypatch.setattr(base, "get_job_store", lambda: store)
    svc = inference_service.InferencePipelineService(
        session=sessions.get("engine") or FakeSession("inference_predictions_df", pd.DataFrame()),
        path_session=sessions.get("path"),
        cascade_session=sessions.get("cascade"),
    )
    monkeypatch.setattr(svc, "_load_taxonomy_df", lambda key: TAXONOMY)
    return svc


def _data(method: str, **extra):
    return {
        "taxonomyKey": "ISCO",
        "method": method,
        "sentences": [
            {"sentence_id": "a", "fields": {"Job": "cook in a restaurant"}},
            {"sentence_id": "b", "fields": {"Job": "kitchen work"}},
        ],
        **extra,
    }


def test_llm_path_choice_injects_chooser_with_key(monkeypatch):
    store = FakeStore()
    store.create_job("j1", status="pending")
    df = pd.DataFrame(
        {"query_id": [0, 1], "predicted_code": ["5120", "51"], "score": [0.9, 0.4], "error": [None, None]}
    )
    path = FakeSession("path_predictions_df", df)
    svc = _service(monkeypatch, store, path=path)
    built = {}
    monkeypatch.setattr(methods, "build_llm_chooser", lambda b, k: built.update(backend=b, key=k) or "CHOOSER")

    svc.run_pipeline("j1", "ISCO", _data("llm_path_choice", llmBackend="haiku"), llm_api_key=KEY)

    job = store.jobs["j1"]
    assert job["status"] == "completed", job
    assert built == {"backend": "haiku", "key": KEY}
    assert path.calls[0]["inputs"] == {"path_chooser": "CHOOSER"}
    assert KEY not in str(path.calls[0]["parameters"])
    res = job["result"]
    assert res["method"] == "llm_path_choice"
    first, second = res["results"]
    assert first["code"] == "5120" and first["confidence"] == 0.9
    assert first["predictions"] == {1: "Service", 2: "Personal Service", 3: "Cooks", 4: "Cooks"}
    assert second["predictions"] == {1: "Service", 2: "Personal Service"}
    assert KEY not in str(store.jobs)


def test_all_failed_llm_calls_fail_the_job(monkeypatch):
    store = FakeStore()
    store.create_job("j2", status="pending")
    df = pd.DataFrame(
        {"query_id": [0, 1], "predicted_code": [None, None], "score": [None, None],
         "error": ["authentication_error", "authentication_error"]}
    )
    svc = _service(monkeypatch, store, path=FakeSession("path_predictions_df", df))
    monkeypatch.setattr(methods, "build_llm_chooser", lambda b, k: "CHOOSER")
    svc.run_pipeline("j2", "ISCO", _data("llm_path_choice"), llm_api_key=KEY)
    assert store.jobs["j2"]["status"] == "failed"
    assert "authentication_error" in store.jobs["j2"]["error"]


def test_laya_methods_use_their_pipelines(monkeypatch):
    store = FakeStore()
    df = pd.DataFrame({"query_id": [0, 1], "predicted_code": ["512", "5120"], "score": [0.5, 0.6], "error": [None, None]})
    path = FakeSession("path_predictions_df", df)
    cascade = FakeSession("cascade_predictions_df", df)
    svc = _service(monkeypatch, store, path=path, cascade=cascade)
    monkeypatch.setattr(methods, "laya_chooser", lambda: "LAYA")

    store.create_job("j3", status="pending")
    svc.run_pipeline("j3", "ISCO", _data("laya_path_choice"))
    assert path.calls[0]["inputs"] == {"path_chooser": "LAYA"}
    assert store.jobs["j3"]["result"]["results"][0]["code"] == "512"

    store.create_job("j4", status="pending")
    svc.run_pipeline("j4", "ISCO", _data("laya_cascade"))
    assert cascade.calls and cascade.calls[0]["inputs"] is None
    assert store.jobs["j4"]["result"]["method"] == "laya_cascade"


def test_engine_unchanged(monkeypatch):
    store = FakeStore()
    store.create_job("j5", status="pending")
    df = pd.DataFrame({"query_id": [0, 1], "predicted_code": ["5120", "512"], "path": [["5", "51", "512", "5120"], ["5", "51", "512"]]})
    engine = FakeSession("inference_predictions_df", df)
    svc = _service(monkeypatch, store, engine=engine)
    data = _data("engine")
    del data["method"]  # old payloads have no method
    svc.run_pipeline("j5", "ISCO", data)
    res = store.jobs["j5"]["result"]
    # Same stored shape as on main: no method/code/confidence/error keys.
    assert set(res) == {"taxonomyKey", "results"}
    assert set(res["results"][0]) == {"sentence_id", "text", "predictions"}
    assert res["results"][0]["predictions"] == {1: "Service", 2: "Personal Service", 3: "Cooks", 4: "Cooks"}


# -- router --------------------------------------------------------------------


class RecordingService:
    def __init__(self):
        self.kwargs = None

    def submit(self, background_tasks: BackgroundTasks, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(inference_router.router)
    svc, store = RecordingService(), FakeStore()
    app.dependency_overrides[verify_token] = lambda: "ok"
    app.dependency_overrides[inference_router.get_inference_service] = lambda: svc
    app.dependency_overrides[get_job_store] = lambda: store
    return TestClient(app), svc, store


BODY = {"taxonomyKey": "ISCO", "sourceSlug": "test", "sentences": [{"sentence_id": "a", "fields": {"Job": "cook"}}]}


def test_router_old_payload_still_works(client):
    c, svc, _ = client
    r = c.post("/classify", json=BODY)
    assert r.status_code == 202
    assert svc.kwargs["inference_data"]["method"] == "engine"
    assert svc.kwargs["llm_api_key"] is None


def test_router_llm_needs_key(client):
    c, svc, store = client
    r = c.post("/classify", json={**BODY, "method": "llm_path_choice"})
    assert r.status_code == 400 and "X-LLM-API-Key" in r.json()["detail"]
    assert svc.kwargs is None and not store.jobs


def test_router_llm_passes_key_outside_job_data(client):
    c, svc, store = client
    r = c.post("/classify", json={**BODY, "method": "llm_path_choice"}, headers={"X-LLM-API-Key": KEY})
    assert r.status_code == 202
    assert svc.kwargs["llm_api_key"] == KEY
    assert svc.kwargs["inference_data"]["llmBackend"] == "haiku"
    assert KEY not in str(svc.kwargs["inference_data"]) and KEY not in str(store.jobs)


def test_router_rejects_unknown_method(client):
    c, _, _ = client
    assert c.post("/classify", json={**BODY, "method": "magic"}).status_code == 422


def test_choosers_survive_kedro_boot_deepcopy(monkeypatch):
    """kedro-boot wraps injected inputs in a deep-copying MemoryDataset."""
    import copy

    import anthropic

    from taxomind.utils.llm_chooser import LLMChooser

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: object())
    chooser = LLMChooser(provider="anthropic", model="m", api_key=KEY)
    assert copy.deepcopy(chooser) is chooser


def test_engine_status_response_has_mains_fields(client):
    c, _, store = client
    store.create_job(
        "s1", status="completed", taxonomy_key="ISCO", message="done", created_at="2026-12-07T10:00:00Z",
        result={"taxonomyKey": "ISCO", "results": [{"sentence_id": "a", "text": "t", "predictions": {1: "X"}}]},
    )
    body = c.get("/classify/s1/status").json()
    assert set(body) == {"jobId", "status", "taxonomyKey", "message", "createdAt", "progress",
                         "startedAt", "completedAt", "failedAt", "error", "result"}
    assert body["result"] == {"taxonomyKey": "ISCO", "results": [{"sentence_id": "a", "text": "t", "predictions": {"1": "X"}}]}


def test_new_method_status_response_has_new_fields(client):
    c, _, store = client
    store.create_job(
        "s2", status="completed", taxonomy_key="ISCO", message="done", created_at="2026-12-07T10:00:00Z",
        result={"taxonomyKey": "ISCO", "method": "llm_path_choice", "results": [
            {"sentence_id": "a", "text": "t", "predictions": {1: "X"}, "code": "1", "confidence": 0.8, "error": None}]},
    )
    body = c.get("/classify/s2/status").json()
    assert body["result"]["method"] == "llm_path_choice"
    assert body["result"]["results"][0]["code"] == "1"


def test_env_or_dotenv_does_not_touch_environ(tmp_path, monkeypatch):
    import os

    from taxomind.utils.llm_chooser import _env_or_dotenv

    (tmp_path / ".env").write_text("SOME_KEY=from-dotenv\nAPI_AUTH_ENABLED=false\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOME_KEY", raising=False)
    monkeypatch.delenv("API_AUTH_ENABLED", raising=False)
    assert _env_or_dotenv("SOME_KEY") == "from-dotenv"
    assert "SOME_KEY" not in os.environ and "API_AUTH_ENABLED" not in os.environ
