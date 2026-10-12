# Hybrid Cascade Classification (Laya) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a taxonomy-agnostic `cascade_inference` Kedro pipeline and a `cascade_evaluation` pipeline. The cascade runs a Laya top-down path (A) and an embedding-retrieval-plus-Laya path (B), with a Laya arbiter between them. The evaluation scores the cascade against the current `inference_batch` engine on labelled data.

**Architecture:**
- **One import point for Laya.** All Laya calls go through `LayaChooser` in `taxomind.utils.laya_utils`, the only module that imports `laya`. The wrapper takes the agent as a constructor argument, so tests can inject a fake.
- **Shared setup, no copies.** The cascade reuses the setup nodes of `inference_batch` (embedding model, taxonomy df, graph, retrieval index, query embedding) under the same dataset names, rather than copying them.
- **Single setup run during evaluation.** Because the dataset names are shared, the evaluation pipeline can compose both engines and the setup runs once.
- **Taxonomy-agnostic.** All taxonomy logic is driven by `parentCode`, `isLeaf`, `label` and `definition`. There is no fixed depth and no ISCO-specific code.

**Tech Stack:** Python 3.13, Kedro 1.x, pandas, numpy, sentence-transformers (already used), `laya` 0.4.x (new), pytest.

**Spec:** `docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md`

## Global Constraints

- **Default checkpoint:** `convaiinnovations/laya-multilingual`, with `max_len: 1024`.
- **Parameter defaults:**
  - `top_k: 20`
  - `max_options: 25`
  - `max_depth: 10`
  - `option_text: "label_definition"`
  - `definition_max_chars: 200`
- **Evaluation defaults:** `cascade_eval.sample_size: 500`, `cascade_eval.seed: 42`.
- **The only module that may `import laya` is `src/taxomind/utils/laya_utils.py`.**
- **No ISCO/ISIC-specific logic and no fixed depth** anywhere in `cascade_inference` or `cascade_evaluation`.
- **No changes** to the API, routers, `sessions.py` or `requirements-prod.txt`. Add `laya` only to `requirements.txt`.
- **Intermediate datasets are MemoryDatasets.** `cascade_laya_chooser` must use `copy_mode: assign`.
- **`cascade_predictions_df` core columns** must match `inference_predictions_df`: `query_id, query, predicted_code, predicted_label, predicted_level, score, path, stopping_reason`.
- **Test command (no pixi on this branch):** `/Users/gabriele/anaconda3/envs/taxomind-env/bin/python -m pytest <path> -q --no-cov -p no:cacheprovider`. Below this is abbreviated as `PYTEST <path>`.
- **Commit message attribution:** end every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

These are the five input classes most likely to break in real use that the spec does not cover directly. Each one is pinned by a test in the task listed.

1. **Empty or NaN query text** (blank job descriptions are common in exports). It must produce a null prediction with `error="empty_query"`, not a model call and not a crash. *Pinned in Task 1 (wrapper) and Task 2 (Path A row).*
2. **Laya returns a choice key that is not among the options**, or returns probabilities without the chosen key. It must be treated as a per-call error (`invalid_choice`), not passed on as a bogus code. *Pinned in Task 1.*
3. **Taxonomy rows with an empty or NaN `definition`** (definitions are partial in some taxonomies). The option text must fall back to `label` and never contain `"nan"`. *Pinned in Task 2.*
4. **A taxonomy index without an `isLeaf` column** (it is not in `load_taxonomy_index`'s required columns, so custom taxonomies may omit it). Leaves must be inferred as nodes with no children. *Pinned in Task 2.*
5. **A gold code missing from the taxonomy** (stale labels, or a different taxonomy version). It must be excluded from accuracy denominators and counted in `gold_unknown`, not scored as wrong and not crash the ancestor lookup. *Pinned in Task 6.*

---

## File Structure

| File | Responsibility |
|---|---|
| `src/taxomind/utils/laya_utils.py` (create) | `ChoiceResult`, `LayaChooser`: the single Laya boundary |
| `src/taxomind/pipelines/cascade_inference/__init__.py` (create) | package marker |
| `src/taxomind/pipelines/cascade_inference/nodes.py` (create) | option text, leaf detection, similarity helper, Path A, Path B, arbitration, formatting, `load_laya_model` |
| `src/taxomind/pipelines/cascade_inference/pipeline.py` (create) | `create_core_pipeline()`, `create_pipeline()`, shared node-name constants |
| `src/taxomind/pipelines/cascade_evaluation/__init__.py` (create) | package marker |
| `src/taxomind/pipelines/cascade_evaluation/nodes.py` (create) | `build_eval_queries`, `compute_cascade_metrics` |
| `src/taxomind/pipelines/cascade_evaluation/pipeline.py` (create) | composed evaluation pipeline |
| `src/taxomind/pipeline_registry.py` (modify) | register `cascade_inference`, `cascade_evaluation` |
| `conf/base/parameters_cascade.yml` (create) | `cascade`, `cascade_eval` params |
| `conf/base/catalog.yml` (modify, append) | cascade datasets |
| `requirements.txt` (modify) | add `laya` |
| `pyproject.toml` (modify) | register the `slow` pytest marker |
| `docs/CASCADE_INFERENCE_README.md` (create) | how to run and read the results |
| `tests/conftest.py` (create) | `FakeAgent` and the `fake_agent` fixture |
| `tests/utils/__init__.py`, `tests/utils/test_laya_utils.py` (create) | wrapper tests and the slow integration test |
| `tests/pipelines/cascade_inference/__init__.py`, `conftest.py`, `test_nodes.py`, `test_pipeline.py` (create) | cascade node and pipeline tests |
| `tests/pipelines/cascade_evaluation/__init__.py`, `test_nodes.py`, `test_pipeline.py` (create) | evaluation tests |

---

### Task 1: Laya wrapper (`LayaChooser`)

**Files:**
- Create: `src/taxomind/utils/laya_utils.py`
- Create: `tests/conftest.py`, `tests/utils/__init__.py` (empty), `tests/utils/test_laya_utils.py`
- Modify: `requirements.txt` (append `laya>=0.4.4`), `pyproject.toml` (`[tool.pytest.ini_options]`)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `ChoiceResult(code: str | None, probs: dict[str, float] = {}, latency_ms: float = 0.0, error: str | None = None, model_called: bool = False)`
  - `LayaChooser(agent, max_len: int = 1024, chars_per_token: float = 4.0)`
    - attributes `.calls: int`, `.over_length: int`, `.max_len: int`
    - `.choose(text: str, options: dict[str, str], instructions: str) -> ChoiceResult`
    - `LayaChooser.from_checkpoint(checkpoint: str, max_len: int = 1024, device: str | None = None) -> LayaChooser`
  - Test helper `FakeAgent(fail_if=None)` in `tests/conftest.py`, with `.predict(state, questions, max_len=None)` and `.calls: list[dict]`. `fail_if(text, criteria) -> bool` makes `predict` raise `RuntimeError("boom")`.
  - Fixture `fake_agent`, which returns a `FakeAgent()`.

- [ ] **Step 0: Install `laya` and confirm the SDK surface**

Run:
```bash
/Users/gabriele/anaconda3/envs/taxomind-env/bin/pip install "laya>=0.4.4"
/Users/gabriele/anaconda3/envs/taxomind-env/bin/python -c "import inspect, laya; print(laya.__version__); print(inspect.signature(laya.load)); a = laya.load; print(a.__doc__[:1500] if a.__doc__ else '')"
```

The code below assumes three things:
- `laya.load(checkpoint, device=...)` returns an agent.
- `agent.predict(state, questions, max_len=...)` returns `{"answers": {qname: {"choice": key, "probabilities": {key: p}}}}`.
- The PyPI README documents this shape: `result["answers"]["department"]["choice"]`, `answer["probabilities"]`, `Router.predict(..., max_len=8192)`.

If the installed signature differs (for example `load` wants a short name such as `"multilingual"`, or the agent's `predict` doesn't accept `max_len`), adapt **only** `from_checkpoint` and the single `self._agent.predict(...)` line in `choose`. Write down what you found in the commit message. Don't change the public interface.

- [ ] **Step 1: Write the shared fake and the failing wrapper tests**

`tests/conftest.py`:
```python
"""Shared pytest fixtures."""

import pytest


class FakeAgent:
    """Stand-in for a Laya agent: picks the option key that appears as a token in the text."""

    def __init__(self, fail_if=None):
        self.calls = []
        self.fail_if = fail_if or (lambda text, criteria: False)

    def predict(self, state, questions, max_len=None):
        ((qname, question),) = questions.items()
        criteria = question["criteria"]
        self.calls.append(
            {
                "text": state,
                "options": list(criteria),
                "instructions": question["instructions"],
                "max_len": max_len,
            }
        )
        if self.fail_if(state, criteria):
            raise RuntimeError("boom")
        tokens = set(str(state).split())
        hits = [key for key in criteria if key in tokens]
        pick = hits[0] if hits else next(iter(criteria))
        rest = (1.0 - 0.9) / max(len(criteria) - 1, 1)
        probs = {key: (0.9 if key == pick else rest) for key in criteria}
        return {"answers": {qname: {"choice": pick, "probabilities": probs}}}


@pytest.fixture
def fake_agent():
    return FakeAgent()
```

`tests/utils/test_laya_utils.py`:
```python
import importlib.util

import pytest

from taxomind.utils.laya_utils import ChoiceResult, LayaChooser
from tests.conftest import FakeAgent


def test_choose_returns_selected_key_and_probs(fake_agent):
    chooser = LayaChooser(fake_agent, max_len=512)
    result = chooser.choose("I fix B cars", {"A": "teaching", "B": "repair"}, "pick")
    assert result.code == "B"
    assert result.error is None
    assert result.model_called is True
    assert pytest.approx(sum(result.probs.values())) == 1.0
    assert fake_agent.calls[0]["max_len"] == 512
    assert chooser.calls == 1


def test_single_option_is_auto_selected_without_model_call(fake_agent):
    chooser = LayaChooser(fake_agent)
    result = chooser.choose("anything", {"X": "only"}, "pick")
    assert result == ChoiceResult(code="X", probs={"X": 1.0})
    assert fake_agent.calls == []


def test_no_options_is_an_error(fake_agent):
    result = LayaChooser(fake_agent).choose("text", {}, "pick")
    assert result.code is None and result.error == "no_options"


@pytest.mark.parametrize("text", ["", "   ", None, float("nan")])
def test_empty_query_is_an_error_without_model_call(fake_agent, text):
    result = LayaChooser(fake_agent).choose(text, {"A": "a", "B": "b"}, "pick")
    assert result.code is None and result.error == "empty_query"
    assert fake_agent.calls == []


def test_model_exception_is_captured():
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    result = LayaChooser(agent).choose("text", {"A": "a", "B": "b"}, "pick")
    assert result.code is None
    assert result.error.startswith("RuntimeError: boom")
    assert result.model_called is True


def test_choice_outside_options_is_invalid():
    class RogueAgent:
        def predict(self, state, questions, max_len=None):
            ((qname, _),) = questions.items()
            return {"answers": {qname: {"choice": "Z", "probabilities": {"Z": 1.0}}}}

    result = LayaChooser(RogueAgent()).choose("text", {"A": "a", "B": "b"}, "pick")
    assert result.code is None
    assert result.error == "invalid_choice: 'Z'"


def test_over_length_inputs_are_counted(fake_agent):
    chooser = LayaChooser(fake_agent, max_len=10, chars_per_token=1.0)
    chooser.choose("a long query text", {"A": "a", "B": "b"}, "pick")
    assert chooser.over_length == 1


def test_from_checkpoint_without_laya_raises_install_hint(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "laya":
            raise ImportError("no laya")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="pip install laya"):
        LayaChooser.from_checkpoint("convaiinnovations/laya-multilingual")


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("laya") is None, reason="laya not installed")
def test_real_checkpoint_returns_valid_distribution():
    chooser = LayaChooser.from_checkpoint("convaiinnovations/laya-multilingual", max_len=1024)
    options = {"T": "teacher in a primary school", "D": "software developer", "N": "nurse in a hospital"}
    for text in ["Insegno ai bambini delle elementari", "I write Python backend services", "Cuido pacientes en el hospital"]:
        result = chooser.choose(text, options, "Which occupation does the text describe?")
        assert result.error is None, result.error
        assert result.code in options
        assert pytest.approx(sum(result.probs.values()), abs=1e-3) == 1.0
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/utils/test_laya_utils.py -m "not slow"`
Expected: collection error `ModuleNotFoundError: No module named 'taxomind.utils.laya_utils'`.

- [ ] **Step 3: Implement the wrapper**

`src/taxomind/utils/laya_utils.py`:
```python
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


def _is_blank(text: Any) -> bool:
    if text is None:
        return True
    if isinstance(text, float) and math.isnan(text):
        return True
    return not str(text).strip()


class LayaChooser:
    """Ask a Laya agent to pick exactly one option key for a text."""

    def __init__(self, agent: Any, max_len: int = 1024, chars_per_token: float = 4.0):
        self._agent = agent
        self.max_len = int(max_len)
        self._chars_per_token = chars_per_token
        self.calls = 0
        self.over_length = 0

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str,
        max_len: int = 1024,
        device: Optional[str] = None,
    ) -> "LayaChooser":
        try:
            import laya
        except ImportError as exc:
            raise ImportError(
                "The 'laya' package is required for cascade inference. "
                "Install it with: pip install laya"
            ) from exc

        kwargs = {"device": device} if device else {}
        agent = laya.load(checkpoint, **kwargs)
        logger.info(f"Loaded Laya checkpoint {checkpoint} (max_len={max_len})")
        return cls(agent, max_len=max_len)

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
        approx_tokens = (
            len(text)
            + len(instructions)
            + sum(len(k) + len(v) for k, v in options.items())
        ) / self._chars_per_token
        if approx_tokens > self.max_len:
            self.over_length += 1

        question = {
            "type": "choice",
            "instructions": instructions,
            "criteria": dict(options),
        }
        self.calls += 1
        start = time.perf_counter()
        try:
            result = self._agent.predict(
                text, {_QUESTION_KEY: question}, max_len=self.max_len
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

        if code not in options:
            return ChoiceResult(
                code=None,
                probs=probs,
                latency_ms=latency,
                error=f"invalid_choice: {code!r}",
                model_called=True,
            )
        return ChoiceResult(
            code=code, probs=probs, latency_ms=latency, model_called=True
        )
```

- [ ] **Step 4: Register the marker and the dependency**

In `pyproject.toml`, under `[tool.pytest.ini_options]` (after `addopts`), add:
```toml
markers = [
    "slow: loads real model checkpoints (deselect with -m 'not slow')",
]
```

Append to `requirements.txt`:
```
laya>=0.4.4
```

- [ ] **Step 5: Run the tests to confirm they pass**

Run: `PYTEST tests/utils/test_laya_utils.py -m "not slow"`
Expected: all pass, 1 deselected.

Optional, as a real-model smoke test that downloads the checkpoint: `PYTEST tests/utils/test_laya_utils.py -m slow`. Expected: PASS. If it fails on the API shape, return to Step 0.

- [ ] **Step 6: Commit**

```bash
git add src/taxomind/utils/laya_utils.py tests/conftest.py tests/utils requirements.txt pyproject.toml
git commit -m "feat(cascade): add LayaChooser wrapper around the Laya choice API

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Cascade helpers and Path A (Laya top-down)

**Files:**
- Create: `src/taxomind/pipelines/cascade_inference/__init__.py` (empty), `src/taxomind/pipelines/cascade_inference/nodes.py`
- Create: `tests/pipelines/cascade_inference/__init__.py` (empty), `tests/pipelines/cascade_inference/conftest.py`, `tests/pipelines/cascade_inference/test_nodes.py`

**Interfaces:**
- Consumes:
  - `LayaChooser`, `ChoiceResult` (Task 1)
  - `FakeAgent` (`tests/conftest.py`)
  - `taxomind.pipelines.inference.nodes.load_taxonomy_graph(df) -> dict[str, list[str]]`, which uses `"__root__"` for roots
  - `build_retrieval_index(df) -> {"embeddings": np.ndarray, "codes": list, "code_to_pos": dict, ...}`
- Produces, in `cascade_inference/nodes.py`:
  - `ROOT = "__root__"`
  - `build_option_texts(taxonomy_df, option_text="label_definition", definition_max_chars=200) -> dict[str, str]`
  - `leaf_codes(taxonomy_df, taxonomy_graph) -> set[str]`
  - `top_by_similarity(query_vec, codes, retrieval_index, k) -> list[tuple[str, float]]`
  - `route_topdown_laya(queries_embedded_df, taxonomy_df, taxonomy_graph, retrieval_index, chooser, cascade_params) -> pd.DataFrame` with columns `query_id, code_a, conf_a, path_a, laya_calls_a, latency_ms_a, path_a_error`. `path_a` is a list of `{"level": int, "code": str, "prob": float, "narrowed": bool}`.
- Fixtures in `tests/pipelines/cascade_inference/conftest.py`: `taxonomy_df`, `taxonomy_graph`, `retrieval_index`, `cascade_params`, `make_queries(texts, vector_codes=None)`.

- [ ] **Step 1: Write the synthetic taxonomy fixtures**

`tests/pipelines/cascade_inference/conftest.py`:
```python
"""Synthetic, deliberately non-ISCO taxonomy with uneven depth and a wide node."""

import numpy as np
import pandas as pd
import pytest

from taxomind.pipelines.inference.nodes import build_retrieval_index, load_taxonomy_graph

DIM = 16


def _rows():
    rows = [
        ("A", 1, "", "Alpha", "Alpha things", False),
        ("A1", 2, "A", "Alpha one", "First alpha", True),
        ("A2", 2, "A", "Alpha two", float("nan"), True),
        ("B", 1, "", "Beta", "", False),
        ("B1", 2, "B", "Beta one", "Wide beta group", False),
        ("B2", 2, "B", "Beta two", "Narrow beta group", False),
        ("B2_0", 3, "B2", "Beta two only", "Single child", True),
    ]
    for i in range(30):
        rows.append((f"B1_{i:02d}", 3, "B1", f"Beta one item {i}", f"Item {i}", True))
    return rows


@pytest.fixture
def taxonomy_df():
    rng = np.random.default_rng(0)
    records = []
    for code, level, parent, label, definition, is_leaf in _rows():
        vec = rng.normal(size=DIM)
        records.append(
            {
                "code": code,
                "level": level,
                "parentCode": parent,
                "label": label,
                "definition": definition,
                "isLeaf": is_leaf,
                "embedding_label": vec / np.linalg.norm(vec),
            }
        )
    return pd.DataFrame(records)


@pytest.fixture
def taxonomy_graph(taxonomy_df):
    return load_taxonomy_graph(taxonomy_df)


@pytest.fixture
def retrieval_index(taxonomy_df):
    return build_retrieval_index(taxonomy_df)


@pytest.fixture
def cascade_params():
    return {
        "top_k": 5,
        "max_options": 25,
        "max_depth": 10,
        "option_text": "label_definition",
        "definition_max_chars": 200,
        "instructions": {
            "topdown": "TD",
            "bottomup": "BU",
            "arbiter": "ARB",
        },
    }


@pytest.fixture
def make_queries(taxonomy_df):
    """Build an embedded queries frame; each query's vector copies a taxonomy code's embedding."""
    vectors = dict(zip(taxonomy_df["code"], taxonomy_df["embedding_label"]))

    def _make(texts, vector_codes=None):
        vector_codes = vector_codes or ["A1"] * len(texts)
        return pd.DataFrame(
            {
                "query_id": list(range(len(texts))),
                "text": texts,
                "embedding": [vectors[c] for c in vector_codes],
            }
        )

    return _make
```

- [ ] **Step 2: Write the failing tests for the helpers and Path A**

`tests/pipelines/cascade_inference/test_nodes.py`:
```python
import pandas as pd

from taxomind.pipelines.cascade_inference import nodes
from taxomind.utils.laya_utils import LayaChooser
from tests.conftest import FakeAgent


# ---------------------------------------------------------------- helpers


def test_option_texts_label_definition_with_fallback(taxonomy_df):
    texts = nodes.build_option_texts(taxonomy_df, "label_definition", 200)
    assert texts["A1"] == "Alpha one: First alpha"
    assert texts["A2"] == "Alpha two"          # NaN definition -> label only
    assert texts["B"] == "Beta"                # empty definition -> label only
    assert all("nan" not in t for t in texts.values())


def test_option_texts_label_only_and_truncation(taxonomy_df):
    assert nodes.build_option_texts(taxonomy_df, "label", 200)["A1"] == "Alpha one"
    truncated = nodes.build_option_texts(taxonomy_df, "label_definition", 3)
    assert truncated["A1"] == "Alpha one: Fir"


def test_leaf_codes_uses_isleaf_column(taxonomy_df, taxonomy_graph):
    leaves = nodes.leaf_codes(taxonomy_df, taxonomy_graph)
    assert {"A1", "A2", "B2_0", "B1_00"} <= leaves
    assert not {"A", "B", "B1", "B2"} & leaves


def test_leaf_codes_without_isleaf_column_falls_back_to_graph(taxonomy_df, taxonomy_graph):
    leaves = nodes.leaf_codes(taxonomy_df.drop(columns=["isLeaf"]), taxonomy_graph)
    assert leaves == nodes.leaf_codes(taxonomy_df, taxonomy_graph)


def test_top_by_similarity_ranks_identical_vector_first(taxonomy_df, retrieval_index):
    vec = taxonomy_df.set_index("code").loc["B1_07", "embedding_label"]
    codes = [f"B1_{i:02d}" for i in range(30)]
    top = nodes.top_by_similarity(vec, codes, retrieval_index, 3)
    assert len(top) == 3
    assert top[0][0] == "B1_07"
    assert top[0][1] > top[1][1]


# ---------------------------------------------------------------- Path A


def _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, params, agent=None):
    agent = agent or FakeAgent()
    chooser = LayaChooser(agent)
    out = nodes.route_topdown_laya(
        queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, params
    )
    return out, agent


def test_path_a_reaches_leaf_at_depth_two(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries(["works on A A1"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] == "A1"
    assert [s["code"] for s in row["path_a"]] == ["A", "A1"]
    assert [s["level"] for s in row["path_a"]] == [1, 2]
    assert row["conf_a"] == 0.9
    assert row["laya_calls_a"] == 2
    assert row["path_a_error"] is None
    assert agent.calls[0]["instructions"] == "TD"


def test_path_a_reaches_leaf_at_depth_three(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["B B1 B1_07"], vector_codes=["B1_07"])
    out, _ = _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    assert out.iloc[0]["code_a"] == "B1_07"
    assert [s["code"] for s in out.iloc[0]["path_a"]] == ["B", "B1", "B1_07"]


def test_path_a_wide_node_is_narrowed(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    params = {**cascade_params, "max_options": 5}
    queries = make_queries(["B B1 B1_07"], vector_codes=["B1_07"])
    out, agent = _run_a(queries, taxonomy_df, taxonomy_graph, retrieval_index, params)
    wide_call = agent.calls[2]
    assert len(wide_call["options"]) == 5
    assert "B1_07" in wide_call["options"]
    assert [s["narrowed"] for s in out.iloc[0]["path_a"]] == [False, False, True]
    assert out.iloc[0]["code_a"] == "B1_07"


def test_path_a_single_child_skips_model(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries(["B B2"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] == "B2_0"
    assert row["laya_calls_a"] == 2            # root + B's children; B2 -> B2_0 auto
    assert len(agent.calls) == 2
    assert row["path_a"][-1] == {"level": 3, "code": "B2_0", "prob": 1.0, "narrowed": False}


def test_path_a_error_keeps_deepest_code(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: "A1" in criteria)
    out, _ = _run_a(make_queries(["A A1"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params, agent)
    row = out.iloc[0]
    assert row["code_a"] == "A"
    assert row["path_a_error"].startswith("RuntimeError")


def test_path_a_empty_query_yields_null(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    out, agent = _run_a(make_queries([""]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    assert row["code_a"] is None
    assert row["conf_a"] is None
    assert row["path_a_error"] == "empty_query"
    assert agent.calls == []


def test_path_a_respects_max_depth(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    params = {**cascade_params, "max_depth": 1}
    out, _ = _run_a(make_queries(["B"]), taxonomy_df, taxonomy_graph, retrieval_index, params)
    assert out.iloc[0]["code_a"] == "B"
```

- [ ] **Step 3: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py`
Expected: `ModuleNotFoundError: No module named 'taxomind.pipelines.cascade_inference'`.

- [ ] **Step 4: Implement the helpers and Path A**

Create `src/taxomind/pipelines/cascade_inference/__init__.py` as an empty file.

`src/taxomind/pipelines/cascade_inference/nodes.py`:
```python
"""
Hybrid cascade inference nodes (Laya).

Path A walks the taxonomy top-down with one Laya choice per level.
Path B retrieves top-K leaves by embedding similarity and lets Laya pick one.
A Laya arbiter resolves disagreements. All logic is taxonomy-agnostic:
structure comes from ``parentCode`` / ``isLeaf``, never from code formats.

Spec: docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import logging

import numpy as np
import pandas as pd

from taxomind.utils.laya_utils import LayaChooser

logger = logging.getLogger(__name__)

ROOT = "__root__"


# ============================================================================
# Helpers
# ============================================================================


def _clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def build_option_texts(
    taxonomy_df: pd.DataFrame,
    option_text: str = "label_definition",
    definition_max_chars: int = 200,
) -> Dict[str, str]:
    """Map each code to the description shown to Laya as a choice option."""
    has_definition = "definition" in taxonomy_df.columns
    texts: Dict[str, str] = {}
    for _, row in taxonomy_df.iterrows():
        label = _clean_text(row["label"]) or str(row["code"])
        text = label
        if option_text == "label_definition" and has_definition:
            definition = _clean_text(row["definition"])[: int(definition_max_chars)]
            if definition:
                text = f"{label}: {definition}"
        texts[row["code"]] = text
    return texts


def leaf_codes(
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
) -> Set[str]:
    """Leaves come from ``isLeaf`` when present, otherwise from the graph."""
    if "isLeaf" in taxonomy_df.columns:
        mask = taxonomy_df["isLeaf"].fillna(False).astype(bool)
        return set(taxonomy_df.loc[mask, "code"])
    return {code for code in taxonomy_df["code"] if not taxonomy_graph.get(code)}


def _normalize(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return arr / norm if norm > 0 else arr


def top_by_similarity(
    query_vec: Any,
    codes: List[str],
    retrieval_index: Dict[str, Any],
    k: int,
) -> List[Tuple[str, float]]:
    """Return the ``k`` codes most similar to the query (cosine on label embeddings)."""
    if not codes:
        return []
    positions = [retrieval_index["code_to_pos"][code] for code in codes]
    sims = retrieval_index["embeddings"][positions] @ _normalize(query_vec)
    order = np.argsort(-sims, kind="stable")[: int(k)]
    return [(codes[i], float(sims[i])) for i in order]


def _log_over_length(chooser: LayaChooser, before: int, step: str) -> None:
    added = chooser.over_length - before
    if added > 0:
        logger.warning(
            f"{step}: {added} Laya inputs likely exceed max_len={chooser.max_len} "
            "and were truncated"
        )


# ============================================================================
# Path A: Laya top-down
# ============================================================================


def route_topdown_laya(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: LayaChooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Descend from the root with one Laya choice per level until a leaf."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    leaves = leaf_codes(taxonomy_df, taxonomy_graph)
    level_of = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    max_options = int(cascade_params["max_options"])
    max_depth = int(cascade_params["max_depth"])
    instructions = cascade_params["instructions"]["topdown"]
    over_before = chooser.over_length

    rows = []
    for _, query in queries_embedded_df.iterrows():
        current = ROOT
        path: List[Dict[str, Any]] = []
        calls = 0
        latency = 0.0
        error: Optional[str] = None

        for _ in range(max_depth):
            children = taxonomy_graph.get(current, [])
            if not children:
                break
            narrowed = len(children) > max_options
            if narrowed:
                children = [
                    code
                    for code, _ in top_by_similarity(
                        query["embedding"], children, retrieval_index, max_options
                    )
                ]
            result = chooser.choose(
                query["text"],
                {code: option_texts[code] for code in children},
                instructions,
            )
            calls += int(result.model_called)
            latency += result.latency_ms
            if result.error:
                error = result.error
                break
            path.append(
                {
                    "level": int(level_of[result.code]),
                    "code": result.code,
                    "prob": float(result.probs.get(result.code, 1.0)),
                    "narrowed": narrowed,
                }
            )
            current = result.code
            if current in leaves:
                break

        rows.append(
            {
                "query_id": query["query_id"],
                "code_a": None if current == ROOT else current,
                "conf_a": path[-1]["prob"] if path else None,
                "path_a": path,
                "laya_calls_a": calls,
                "latency_ms_a": latency,
                "path_a_error": error,
            }
        )

    _log_over_length(chooser, over_before, "Path A")
    logger.info(f"Path A routed {len(rows)} queries")
    return pd.DataFrame(rows)
```

- [ ] **Step 5: Run the tests to confirm they pass**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/taxomind/pipelines/cascade_inference tests/pipelines/cascade_inference
git commit -m "feat(cascade): add taxonomy-agnostic Laya top-down routing (Path A)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Path B (retrieval, then Laya)

**Files:**
- Modify: `src/taxomind/pipelines/cascade_inference/nodes.py` (append after Path A)
- Test: `tests/pipelines/cascade_inference/test_nodes.py` (append)

**Interfaces:**
- Consumes: `build_option_texts`, `leaf_codes`, `top_by_similarity`, `_log_over_length` (Task 2); `LayaChooser` (Task 1).
- Produces: `retrieve_and_choose_laya(queries_embedded_df, taxonomy_df, taxonomy_graph, retrieval_index, chooser, cascade_params) -> pd.DataFrame`, with columns `query_id, code_b, conf_b, candidates_b, laya_calls_b, latency_ms_b, path_b_error`. `candidates_b` is a list of `{"code": str, "sim": float}`, sorted by descending similarity.

- [ ] **Step 1: Write the failing tests**

Append to `tests/pipelines/cascade_inference/test_nodes.py`:
```python
# ---------------------------------------------------------------- Path B


def _run_b(queries, taxonomy_df, taxonomy_graph, retrieval_index, params, agent=None):
    agent = agent or FakeAgent()
    chooser = LayaChooser(agent)
    out = nodes.retrieve_and_choose_laya(
        queries, taxonomy_df, taxonomy_graph, retrieval_index, chooser, params
    )
    return out, agent


def test_path_b_candidates_are_top_k_leaves(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    queries = make_queries(["something B1_07"], vector_codes=["B1_07"])
    out, agent = _run_b(queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params)
    row = out.iloc[0]
    leaves = nodes.leaf_codes(taxonomy_df, taxonomy_graph)
    codes = [c["code"] for c in row["candidates_b"]]
    assert len(codes) == cascade_params["top_k"]
    assert set(codes) <= leaves
    assert codes[0] == "B1_07"
    sims = [c["sim"] for c in row["candidates_b"]]
    assert sims == sorted(sims, reverse=True)
    assert row["code_b"] == "B1_07"
    assert row["conf_b"] == 0.9
    assert row["laya_calls_b"] == 1
    assert agent.calls[0]["instructions"] == "BU"


def test_path_b_error_is_recorded(make_queries, taxonomy_df, taxonomy_graph, retrieval_index, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    out, _ = _run_b(make_queries(["x"]), taxonomy_df, taxonomy_graph, retrieval_index, cascade_params, agent)
    row = out.iloc[0]
    assert row["code_b"] is None
    assert row["conf_b"] is None
    assert row["path_b_error"].startswith("RuntimeError")
    assert len(row["candidates_b"]) == cascade_params["top_k"]
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py -k path_b`
Expected: FAIL with `AttributeError: module ... has no attribute 'retrieve_and_choose_laya'`.

- [ ] **Step 3: Implement Path B**

Append to `nodes.py`:
```python
# ============================================================================
# Path B: retrieval -> Laya
# ============================================================================


def retrieve_and_choose_laya(
    queries_embedded_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    taxonomy_graph: Dict[str, List[str]],
    retrieval_index: Dict[str, Any],
    chooser: LayaChooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Retrieve top-K leaves by label similarity, then one flat Laya choice."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    leaves = sorted(
        leaf_codes(taxonomy_df, taxonomy_graph),
        key=lambda code: retrieval_index["code_to_pos"][code],
    )
    top_k = int(cascade_params["top_k"])
    instructions = cascade_params["instructions"]["bottomup"]
    over_before = chooser.over_length

    rows = []
    for _, query in queries_embedded_df.iterrows():
        candidates = top_by_similarity(query["embedding"], leaves, retrieval_index, top_k)
        result = chooser.choose(
            query["text"],
            {code: option_texts[code] for code, _ in candidates},
            instructions,
        )
        rows.append(
            {
                "query_id": query["query_id"],
                "code_b": result.code,
                "conf_b": (
                    float(result.probs.get(result.code, 1.0)) if result.code else None
                ),
                "candidates_b": [{"code": c, "sim": s} for c, s in candidates],
                "laya_calls_b": int(result.model_called),
                "latency_ms_b": result.latency_ms,
                "path_b_error": result.error,
            }
        )

    _log_over_length(chooser, over_before, "Path B")
    logger.info(f"Path B classified {len(rows)} queries (top_k={top_k})")
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run the tests to confirm they pass**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/taxomind/pipelines/cascade_inference/nodes.py tests/pipelines/cascade_inference/test_nodes.py
git commit -m "feat(cascade): add retrieval + Laya flat choice (Path B)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Arbitration and prediction formatting

**Files:**
- Modify: `src/taxomind/pipelines/cascade_inference/nodes.py` (append)
- Test: `tests/pipelines/cascade_inference/test_nodes.py` (append)

**Interfaces:**
- Consumes: the Path A and Path B frames (Tasks 2–3), `build_option_texts`, `LayaChooser`.
- Produces:
  - `arbitrate(path_a_df, path_b_df, queries_df, taxonomy_df, chooser, cascade_params) -> pd.DataFrame`
    - Columns: `query_id, text, final_code, final_conf, winner, arbiter_used, arbiter_probs, stopping_reason, error`, plus every Path A and Path B column, plus `laya_calls, latency_ms`.
    - `winner` is one of `agree | A | B | A_only | B_only | fallback_conf | none`.
    - `stopping_reason` is one of `agree | arbiter | single_path | fallback_conf | laya_error`.
  - `format_cascade_predictions(arbitrated_df, taxonomy_df) -> pd.DataFrame` with columns, in order: `CORE_COLUMNS + CASCADE_COLUMNS`.
  - `CORE_COLUMNS = ["query_id", "query", "predicted_code", "predicted_label", "predicted_level", "score", "path", "stopping_reason"]`
  - `CASCADE_COLUMNS = ["code_a", "conf_a", "code_b", "conf_b", "agreed", "arbiter_used", "winner", "arbiter_probs", "candidates_b", "laya_calls", "latency_ms", "error"]`

- [ ] **Step 1: Write the failing tests**

Append to `tests/pipelines/cascade_inference/test_nodes.py`:
```python
# ---------------------------------------------------------------- arbitration


def _frames(code_a, code_b, conf_a=0.6, conf_b=0.7, text="pick A2 please"):
    a = pd.DataFrame([{
        "query_id": 0, "code_a": code_a, "conf_a": conf_a if code_a else None,
        "path_a": [{"level": 1, "code": "A", "prob": 0.9, "narrowed": False}] if code_a else [],
        "laya_calls_a": 2, "latency_ms_a": 2.0,
        "path_a_error": None if code_a else "RuntimeError: boom",
    }])
    b = pd.DataFrame([{
        "query_id": 0, "code_b": code_b, "conf_b": conf_b if code_b else None,
        "candidates_b": [{"code": "A1", "sim": 0.9}], "laya_calls_b": 1, "latency_ms_b": 1.0,
        "path_b_error": None if code_b else "RuntimeError: boom",
    }])
    q = pd.DataFrame([{"query_id": 0, "text": text}])
    return a, b, q


def _arb(a, b, q, taxonomy_df, cascade_params, agent=None):
    agent = agent or FakeAgent()
    out = nodes.arbitrate(a, b, q, taxonomy_df, LayaChooser(agent), cascade_params)
    return out.iloc[0], agent


def test_arbitrate_agree_skips_model(taxonomy_df, cascade_params):
    row, agent = _arb(*_frames("A1", "A1"), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"], row["arbiter_used"]) == ("A1", "agree", False)
    assert row["final_conf"] == 0.7
    assert row["stopping_reason"] == "agree"
    assert row["laya_calls"] == 3
    assert agent.calls == []


def test_arbitrate_disagree_calls_binary_arbiter(taxonomy_df, cascade_params):
    row, agent = _arb(*_frames("A1", "A2"), taxonomy_df, cascade_params)
    assert agent.calls[0]["options"] == ["A1", "A2"]
    assert agent.calls[0]["instructions"] == "ARB"
    assert (row["final_code"], row["winner"], row["arbiter_used"]) == ("A2", "B", True)
    assert row["final_conf"] == 0.9
    assert set(row["arbiter_probs"]) == {"A1", "A2"}
    assert row["stopping_reason"] == "arbiter"
    assert row["laya_calls"] == 4


def test_arbitrate_only_one_path(taxonomy_df, cascade_params):
    row, _ = _arb(*_frames(None, "A2"), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"], row["stopping_reason"]) == ("A2", "B_only", "single_path")
    row, _ = _arb(*_frames("A1", None), taxonomy_df, cascade_params)
    assert (row["final_code"], row["winner"]) == ("A1", "A_only")


def test_arbitrate_arbiter_failure_falls_back_to_confidence(taxonomy_df, cascade_params):
    agent = FakeAgent(fail_if=lambda text, criteria: True)
    row, _ = _arb(*_frames("A1", "A2", conf_a=0.8, conf_b=0.3), taxonomy_df, cascade_params, agent)
    assert (row["final_code"], row["winner"], row["stopping_reason"]) == ("A1", "fallback_conf", "fallback_conf")
    assert row["error"].startswith("arbiter: RuntimeError")


def test_arbitrate_both_null(taxonomy_df, cascade_params):
    row, _ = _arb(*_frames(None, None), taxonomy_df, cascade_params)
    assert row["final_code"] is None
    assert (row["winner"], row["stopping_reason"]) == ("none", "laya_error")
    assert "A: RuntimeError" in row["error"] and "B: RuntimeError" in row["error"]


def test_format_has_inference_core_columns(taxonomy_df, cascade_params):
    arbitrated = nodes.arbitrate(*_frames("A1", "A1"), taxonomy_df, LayaChooser(FakeAgent()), cascade_params)
    out = nodes.format_cascade_predictions(arbitrated, taxonomy_df)
    assert list(out.columns) == nodes.CORE_COLUMNS + nodes.CASCADE_COLUMNS
    row = out.iloc[0]
    assert (row["predicted_code"], row["predicted_label"], row["predicted_level"]) == ("A1", "Alpha one", 2)
    assert row["query"] == "pick A2 please"
    assert row["score"] == 0.7
    assert bool(row["agreed"]) is True


def test_format_null_prediction(taxonomy_df, cascade_params):
    arbitrated = nodes.arbitrate(*_frames(None, None), taxonomy_df, LayaChooser(FakeAgent()), cascade_params)
    row = nodes.format_cascade_predictions(arbitrated, taxonomy_df).iloc[0]
    assert row["predicted_code"] is None
    assert row["predicted_label"] is None
    assert row["predicted_level"] is None
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py -k "arbitrate or format"`
Expected: FAIL with `AttributeError: ... has no attribute 'arbitrate'`.

- [ ] **Step 3: Implement arbitration and formatting**

Append to `nodes.py`:
```python
# ============================================================================
# Arbitration
# ============================================================================


def _decide(row: pd.Series, chooser: LayaChooser, option_texts: Dict[str, str], instructions: str) -> Dict[str, Any]:
    code_a, code_b = row["code_a"], row["code_b"]
    conf_a = row["conf_a"] if code_a else None
    conf_b = row["conf_b"] if code_b else None

    if code_a and code_b and code_a == code_b:
        return {"final_code": code_a, "final_conf": max(conf_a, conf_b), "winner": "agree",
                "stopping_reason": "agree", "arbiter_used": False}
    if code_a and code_b:
        result = chooser.choose(
            row["text"],
            {code_a: option_texts[code_a], code_b: option_texts[code_b]},
            instructions,
        )
        if result.error:
            pick_a = (conf_a or 0.0) >= (conf_b or 0.0)
            return {"final_code": code_a if pick_a else code_b,
                    "final_conf": conf_a if pick_a else conf_b,
                    "winner": "fallback_conf", "stopping_reason": "fallback_conf",
                    "arbiter_used": True, "arbiter_error": result.error,
                    "arbiter_calls": int(result.model_called), "arbiter_latency": result.latency_ms}
        return {"final_code": result.code,
                "final_conf": float(result.probs.get(result.code, 1.0)),
                "winner": "A" if result.code == code_a else "B",
                "stopping_reason": "arbiter", "arbiter_used": True,
                "arbiter_probs": result.probs,
                "arbiter_calls": int(result.model_called), "arbiter_latency": result.latency_ms}
    if code_a:
        return {"final_code": code_a, "final_conf": conf_a, "winner": "A_only",
                "stopping_reason": "single_path", "arbiter_used": False}
    if code_b:
        return {"final_code": code_b, "final_conf": conf_b, "winner": "B_only",
                "stopping_reason": "single_path", "arbiter_used": False}
    return {"final_code": None, "final_conf": None, "winner": "none",
            "stopping_reason": "laya_error", "arbiter_used": False}


def arbitrate(
    path_a_df: pd.DataFrame,
    path_b_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    chooser: LayaChooser,
    cascade_params: Dict[str, Any],
) -> pd.DataFrame:
    """Accept agreeing paths; otherwise a binary Laya choice between A and B."""
    option_texts = build_option_texts(
        taxonomy_df,
        cascade_params["option_text"],
        cascade_params["definition_max_chars"],
    )
    instructions = cascade_params["instructions"]["arbiter"]
    merged = (
        queries_df[["query_id", "text"]]
        .merge(path_a_df, on="query_id", how="left")
        .merge(path_b_df, on="query_id", how="left")
    )
    merged = merged.astype(object).where(merged.notna(), None)

    rows = []
    for _, row in merged.iterrows():
        decision = _decide(row, chooser, option_texts, instructions)
        errors = []
        if row["path_a_error"]:
            errors.append(f"A: {row['path_a_error']}")
        if row["path_b_error"]:
            errors.append(f"B: {row['path_b_error']}")
        if decision.get("arbiter_error"):
            errors.append(f"arbiter: {decision['arbiter_error']}")
        out = row.to_dict()
        out.update(
            {
                "final_code": decision["final_code"],
                "final_conf": decision["final_conf"],
                "winner": decision["winner"],
                "stopping_reason": decision["stopping_reason"],
                "arbiter_used": decision["arbiter_used"],
                "arbiter_probs": decision.get("arbiter_probs"),
                "laya_calls": int(row["laya_calls_a"] or 0)
                + int(row["laya_calls_b"] or 0)
                + decision.get("arbiter_calls", 0),
                "latency_ms": float(row["latency_ms_a"] or 0.0)
                + float(row["latency_ms_b"] or 0.0)
                + decision.get("arbiter_latency", 0.0),
                "error": "; ".join(errors) if errors else None,
            }
        )
        rows.append(out)

    result = pd.DataFrame(rows)
    logger.info(
        f"Arbitration: {result['winner'].value_counts().to_dict()}"
    )
    return result


# ============================================================================
# Output formatting
# ============================================================================

CORE_COLUMNS = [
    "query_id", "query", "predicted_code", "predicted_label",
    "predicted_level", "score", "path", "stopping_reason",
]
CASCADE_COLUMNS = [
    "code_a", "conf_a", "code_b", "conf_b", "agreed", "arbiter_used",
    "winner", "arbiter_probs", "candidates_b", "laya_calls", "latency_ms", "error",
]


def format_cascade_predictions(
    arbitrated_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Shape the cascade output like ``inference_predictions_df`` plus cascade columns."""
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    levels = dict(zip(taxonomy_df["code"], taxonomy_df["level"]))
    df = arbitrated_df.copy()
    df["query"] = df["text"]
    df["predicted_code"] = df["final_code"]
    df["predicted_label"] = df["final_code"].map(lambda c: labels.get(c) if c else None)
    df["predicted_level"] = df["final_code"].map(
        lambda c: int(levels[c]) if c in levels else None
    )
    df["score"] = df["final_conf"]
    df["path"] = df["path_a"]
    df["agreed"] = df["winner"] == "agree"
    out = df[CORE_COLUMNS + CASCADE_COLUMNS]
    return out.astype(object).where(out.notna(), None)
```

- [ ] **Step 4: Run the tests to confirm they pass**

Run: `PYTEST tests/pipelines/cascade_inference/test_nodes.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/taxomind/pipelines/cascade_inference/nodes.py tests/pipelines/cascade_inference/test_nodes.py
git commit -m "feat(cascade): add Laya arbiter and cascade prediction formatting

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: `cascade_inference` pipeline wiring, parameters, catalog and registry

**Files:**
- Modify: `src/taxomind/pipelines/cascade_inference/nodes.py` (append `load_laya_model`)
- Create: `src/taxomind/pipelines/cascade_inference/pipeline.py`, `conf/base/parameters_cascade.yml`
- Modify: `conf/base/catalog.yml` (append), `src/taxomind/pipeline_registry.py`
- Test: `tests/pipelines/cascade_inference/test_pipeline.py`

**Interfaces:**
- Consumes:
  - all the nodes from Tasks 2–4;
  - `taxomind.pipelines.inference.pipeline.create_batch_pipeline()`. Its node names are `load_inference_embedding_model_batch`, `load_taxonomy_index_batch`, `load_taxonomy_graph_batch`, `build_retrieval_index_batch`, `load_queries_batch` and `embed_queries_batch`, and they output `inference_embedding_model`, `inference_taxonomy_df`, `inference_taxonomy_graph`, `inference_retrieval_index`, `inference_queries_df` and `inference_queries_embedded_df`.
- Produces:
  - `load_laya_model(checkpoint: str, max_len: int, device: str | None) -> LayaChooser`
  - In `pipeline.py`: `SHARED_SETUP_NODE_NAMES: list[str]`, `QUERY_LOADER_NODE_NAME = "load_queries_batch"`, `create_core_pipeline() -> Pipeline`, `create_pipeline() -> Pipeline`
  - Dataset `cascade_predictions_df`.
  - Registry keys `"cascade_inference"`.

- [ ] **Step 1: Write the failing pipeline tests**

`tests/pipelines/cascade_inference/test_pipeline.py`:
```python
from taxomind.pipelines.cascade_inference import pipeline as cascade_pipeline


def _free_data_inputs(pipe):
    return {i for i in pipe.inputs() if not i.startswith("params:")}


def test_core_pipeline_nodes_and_outputs():
    core = cascade_pipeline.create_core_pipeline()
    assert {n.name for n in core.nodes} == {
        "load_laya_model",
        "route_topdown_laya",
        "retrieve_and_choose_laya",
        "arbitrate",
        "format_cascade_predictions",
    }
    assert "cascade_predictions_df" in core.outputs()


def test_full_pipeline_reuses_inference_setup_and_needs_only_taxonomy_index():
    pipe = cascade_pipeline.create_pipeline()
    names = {n.name for n in pipe.nodes}
    assert set(cascade_pipeline.SHARED_SETUP_NODE_NAMES) <= names
    assert cascade_pipeline.QUERY_LOADER_NODE_NAME in names
    assert _free_data_inputs(pipe) == {"taxonomy_index"}
    assert "params:inference_query_input" in pipe.inputs()
    assert "params:cascade" in pipe.inputs()


def test_registry_exposes_cascade_inference():
    from taxomind.pipeline_registry import register_pipelines

    assert "cascade_inference" in register_pipelines()
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_inference/test_pipeline.py`
Expected: `ImportError: cannot import name 'pipeline'` (or `ModuleNotFoundError`).

- [ ] **Step 3: Add the `load_laya_model` node**

Append to `nodes.py`:
```python
# ============================================================================
# Model loading
# ============================================================================


def load_laya_model(
    checkpoint: str,
    max_len: int,
    device: Optional[str] = None,
) -> LayaChooser:
    """Load the Laya checkpoint once per run."""
    return LayaChooser.from_checkpoint(checkpoint, max_len=max_len, device=device)
```

- [ ] **Step 4: Write the pipeline module**

`src/taxomind/pipelines/cascade_inference/pipeline.py`:
```python
"""
Hybrid cascade inference pipeline (Laya).

Reuses the setup nodes of ``inference_batch`` under the same dataset names,
so composing both engines (see ``cascade_evaluation``) runs setup once.

Usage:
    kedro run --pipeline=cascade_inference \
        --params="inference_query_input='I repair cars'"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.inference import pipeline as inference_pipeline

from .nodes import (
    arbitrate,
    format_cascade_predictions,
    load_laya_model,
    retrieve_and_choose_laya,
    route_topdown_laya,
)

SHARED_SETUP_NODE_NAMES = [
    "load_inference_embedding_model_batch",
    "load_taxonomy_index_batch",
    "load_taxonomy_graph_batch",
    "build_retrieval_index_batch",
    "embed_queries_batch",
]
QUERY_LOADER_NODE_NAME = "load_queries_batch"

_PATH_INPUTS = [
    "inference_queries_embedded_df",
    "inference_taxonomy_df",
    "inference_taxonomy_graph",
    "inference_retrieval_index",
    "cascade_laya_chooser",
    "params:cascade",
]


def create_core_pipeline(**kwargs) -> Pipeline:
    """Cascade-only nodes; expects the shared inference setup datasets."""
    return pipeline(
        [
            node(
                func=load_laya_model,
                inputs=[
                    "params:cascade.checkpoint",
                    "params:cascade.max_len",
                    "params:cascade.device",
                ],
                outputs="cascade_laya_chooser",
                name="load_laya_model",
            ),
            node(
                func=route_topdown_laya,
                inputs=_PATH_INPUTS,
                outputs="cascade_path_a_df",
                name="route_topdown_laya",
            ),
            node(
                func=retrieve_and_choose_laya,
                inputs=_PATH_INPUTS,
                outputs="cascade_path_b_df",
                name="retrieve_and_choose_laya",
            ),
            node(
                func=arbitrate,
                inputs=[
                    "cascade_path_a_df",
                    "cascade_path_b_df",
                    "inference_queries_df",
                    "inference_taxonomy_df",
                    "cascade_laya_chooser",
                    "params:cascade",
                ],
                outputs="cascade_arbitrated_df",
                name="arbitrate",
            ),
            node(
                func=format_cascade_predictions,
                inputs=["cascade_arbitrated_df", "inference_taxonomy_df"],
                outputs="cascade_predictions_df",
                name="format_cascade_predictions",
            ),
        ]
    )


def create_pipeline(**kwargs) -> Pipeline:
    """Standalone cascade: shared inference setup + query loading + cascade."""
    batch = inference_pipeline.create_batch_pipeline()
    setup = batch.only_nodes(*SHARED_SETUP_NODE_NAMES, QUERY_LOADER_NODE_NAME)
    return setup + create_core_pipeline()
```

- [ ] **Step 5: Add the parameters**

`conf/base/parameters_cascade.yml`:
```yaml
# Hybrid cascade inference (Laya) — see docs/CASCADE_INFERENCE_README.md
cascade:
  checkpoint: "convaiinnovations/laya-multilingual"
  max_len: 1024
  device: null            # auto
  top_k: 20               # Path B candidate count
  max_options: 25         # wide-node guard for Path A
  max_depth: 10           # safety cap
  option_text: "label_definition"   # label | label_definition
  definition_max_chars: 200
  instructions:
    topdown: "Select the category that best describes the activity or occupation in the text."
    bottomup: "Select the category that best describes the activity or occupation in the text."
    arbiter: "Which of these two categories best describes the activity or occupation in the text?"

cascade_eval:
  sample_size: 500        # null = all
  seed: 42
```

- [ ] **Step 6: Add the catalog entries**

Append to `conf/base/catalog.yml`:
```yaml

# ============================================================================
# Hybrid cascade inference (Laya)
# ============================================================================

cascade_laya_chooser:
  type: MemoryDataset
  copy_mode: assign

cascade_path_a_df:
  type: MemoryDataset

cascade_path_b_df:
  type: MemoryDataset

cascade_arbitrated_df:
  type: MemoryDataset

cascade_predictions_df:
  type: MemoryDataset
```

- [ ] **Step 7: Register the pipeline**

In `src/taxomind/pipeline_registry.py`, add this import after the `enrich_taxonomy` import:
```python
from taxomind.pipelines.cascade_inference import (
    pipeline as cascade_inference_pipeline,
)
```
Add `cascade_inference_pipe = cascade_inference_pipeline.create_pipeline()` after `enrich_taxonomy_pipe = ...`, and add `"cascade_inference": cascade_inference_pipe,` to the `pipelines` dict.

- [ ] **Step 8: Run the tests to confirm they pass**

Run: `PYTEST tests/pipelines/cascade_inference`
Expected: all pass.

Also confirm that Kedro parses the config:
```bash
/Users/gabriele/anaconda3/envs/taxomind-env/bin/kedro registry list
```
Expected: the list includes `cascade_inference`. If Kedro fails because of the known kedro-datasets incompatibility in the conda env, record that in the commit message and rely on the tests.

- [ ] **Step 9: Commit**

```bash
git add src/taxomind/pipelines/cascade_inference conf/base/parameters_cascade.yml conf/base/catalog.yml src/taxomind/pipeline_registry.py tests/pipelines/cascade_inference/test_pipeline.py
git commit -m "feat(cascade): wire and register cascade_inference pipeline

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Evaluation nodes (`build_eval_queries`, `compute_cascade_metrics`)

**Files:**
- Create: `src/taxomind/pipelines/cascade_evaluation/__init__.py` (empty), `src/taxomind/pipelines/cascade_evaluation/nodes.py`
- Create: `tests/pipelines/cascade_evaluation/__init__.py` (empty), `tests/pipelines/cascade_evaluation/test_nodes.py`

**Interfaces:**
- Consumes:
  - **Gold frame:** any frame with `taxonomy_key, query_text, target_code` and an optional `target_level`. This matches `error_analysis_classifai_targets`.
  - `inference_predictions_df`, which has `query_id, predicted_code`.
  - `cascade_predictions_df` (Task 4 columns).
  - The taxonomy df: `code, parentCode, level, label`.
- Produces:
  - `build_eval_queries(gold_targets, taxonomy_key, eval_params) -> tuple[pd.DataFrame, pd.DataFrame]`, returning the queries frame `(query_id, text)` and the gold frame `(query_id, target_code, target_level)`.
  - `compute_cascade_metrics(gold_df, inference_predictions_df, cascade_predictions_df, taxonomy_df) -> tuple[dict, pd.DataFrame]`, returning the metrics dict and the comparison frame.
  - **Metrics dict keys:**
    - `n_queries`, `gold_unknown`
    - `systems.{current,path_a,path_b,cascade}.{accuracy_at_gold_level, accuracy_by_level, null_rate}`
    - `cascade.{agreement_rate, accuracy_when_agree, accuracy_when_disagree, arbiter_accuracy, oracle_accuracy_on_disagreement, winner_share, path_b_recall_at_k, path_a_first_error_level, laya_calls_per_query_mean, latency_ms_per_call_mean, latency_ms_per_query_p50, latency_ms_per_query_p95}`
    - Undefined ratios are `None`, never NaN, so the dict stays valid JSON.
    - Note: per-call latency is reported as a mean, computed as total latency / total calls. Per-query latency gets p50/p95. Per-call percentiles would need per-call records, which is out of scope.

- [ ] **Step 1: Write the failing tests**

`tests/pipelines/cascade_evaluation/test_nodes.py`:
```python
import json

import pandas as pd
import pytest

from taxomind.pipelines.cascade_evaluation import nodes

# Tiny tree: X -> X1 -> {X11, X12};  Y -> Y1 -> Y11
TAXONOMY = pd.DataFrame(
    [
        ("X", "", 1, "Ex"), ("X1", "X", 2, "Ex one"),
        ("X11", "X1", 3, "Ex one one"), ("X12", "X1", 3, "Ex one two"),
        ("Y", "", 1, "Why"), ("Y1", "Y", 2, "Why one"), ("Y11", "Y1", 3, "Why one one"),
    ],
    columns=["code", "parentCode", "level", "label"],
)


def test_build_eval_queries_filters_and_renumbers():
    gold = pd.DataFrame(
        {
            "taxonomy_key": ["T", "T", "T", "OTHER", "T"],
            "query_text": ["a", "", "c", "d", None],
            "target_code": ["X11", "X12", "", "Y11", "Y1"],
            "target_level": [3, 3, None, 3, 2],
        }
    )
    queries, gold_df = nodes.build_eval_queries(gold, "T", {"sample_size": None, "seed": 1})
    assert list(queries.columns) == ["query_id", "text"]
    assert queries["text"].tolist() == ["a"]
    assert gold_df.to_dict("records") == [{"query_id": 0, "target_code": "X11", "target_level": 3.0}]


def test_build_eval_queries_sampling_is_deterministic():
    gold = pd.DataFrame(
        {"taxonomy_key": ["T"] * 50, "query_text": [f"q{i}" for i in range(50)], "target_code": ["X11"] * 50}
    )
    q1, _ = nodes.build_eval_queries(gold, "T", {"sample_size": 10, "seed": 7})
    q2, _ = nodes.build_eval_queries(gold, "T", {"sample_size": 10, "seed": 7})
    assert len(q1) == 10
    assert q1["text"].tolist() == q2["text"].tolist()
    assert q1["query_id"].tolist() == list(range(10))


def _fixture_frames():
    gold = pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3],
            "target_code": ["X11", "X1", "Y11", "ZZZ"],     # q1 gold is non-leaf; q3 unknown
            "target_level": [3, 2, 3, None],
        }
    )
    current = pd.DataFrame({"query_id": [0, 1, 2, 3], "predicted_code": ["X12", "X12", None, "X11"]})
    cascade = pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3],
            "query": ["q0", "q1", "q2", "q3"],
            "predicted_code": ["X11", "X12", "Y1", "X11"],
            "code_a": ["X11", "X12", "Y1", "X11"],
            "code_b": ["X12", "X12", "Y11", "X11"],
            "conf_a": [0.5, 0.6, 0.7, 0.8],
            "conf_b": [0.4, 0.6, 0.5, 0.8],
            "score": [0.9, 0.6, 0.7, 0.8],
            "winner": ["A", "agree", "A", "agree"],
            "arbiter_used": [True, False, True, False],
            "path": [
                [{"level": 1, "code": "X"}, {"level": 2, "code": "X1"}, {"level": 3, "code": "X11"}],
                [{"level": 1, "code": "X"}, {"level": 2, "code": "X1"}, {"level": 3, "code": "X12"}],
                [{"level": 1, "code": "Y"}, {"level": 2, "code": "Y1"}],
                [{"level": 1, "code": "X"}],
            ],
            "candidates_b": [
                [{"code": "X12", "sim": 0.9}, {"code": "X11", "sim": 0.8}],
                [{"code": "X12", "sim": 0.9}],
                [{"code": "Y11", "sim": 0.9}],
                [{"code": "X11", "sim": 0.9}],
            ],
            "laya_calls": [4, 4, 3, 4],
            "latency_ms": [40.0, 40.0, 30.0, 40.0],
        }
    )
    return gold, current, cascade


def test_metrics_correctness_at_gold_level_and_unknown_gold():
    metrics, comparison = nodes.compute_cascade_metrics(*_fixture_frames(), TAXONOMY)
    assert metrics["n_queries"] == 3
    assert metrics["gold_unknown"] == 1
    sys = metrics["systems"]
    # cascade: q0 X11 ok, q1 X12 under gold X1 ok, q2 Y1 too shallow for Y11 -> wrong
    assert sys["cascade"]["accuracy_at_gold_level"] == pytest.approx(2 / 3)
    assert sys["cascade"]["accuracy_by_level"] == {"1": 1.0, "2": 1.0, "3": 0.5}
    # current: q0 wrong, q1 ok, q2 null
    assert sys["current"]["accuracy_at_gold_level"] == pytest.approx(1 / 3)
    assert sys["current"]["null_rate"] == pytest.approx(1 / 3)
    assert sys["path_b"]["accuracy_at_gold_level"] == pytest.approx(2 / 3)
    assert set(comparison.columns) >= {
        "query_id", "query", "target_code", "target_label",
        "current_code", "current_correct", "path_a_code", "path_a_correct",
        "path_b_code", "path_b_correct", "cascade_code", "cascade_correct", "winner",
    }
    assert len(comparison) == 4


def test_metrics_cascade_diagnostics():
    metrics, _ = nodes.compute_cascade_metrics(*_fixture_frames(), TAXONOMY)
    c = metrics["cascade"]
    assert c["agreement_rate"] == pytest.approx(1 / 3)
    assert c["accuracy_when_agree"] == 1.0
    assert c["accuracy_when_disagree"] == 0.5
    assert c["arbiter_accuracy"] == 0.5
    assert c["oracle_accuracy_on_disagreement"] == 1.0
    assert c["path_b_recall_at_k"] == 1.0
    assert c["path_a_first_error_level"] == {"none": 2, "3": 1}
    assert c["winner_share"] == {"A": pytest.approx(2 / 3), "agree": pytest.approx(1 / 3)}
    assert c["laya_calls_per_query_mean"] == pytest.approx(11 / 3)
    assert c["latency_ms_per_call_mean"] == pytest.approx(110 / 11)
    json.dumps(metrics)  # must be JSON-serialisable


def test_metrics_empty_denominators_are_none():
    gold = pd.DataFrame({"query_id": [0], "target_code": ["ZZZ"], "target_level": [None]})
    current = pd.DataFrame({"query_id": [0], "predicted_code": [None]})
    _, _, cascade = _fixture_frames()
    metrics, _ = nodes.compute_cascade_metrics(gold, current, cascade.iloc[[0]], TAXONOMY)
    assert metrics["systems"]["cascade"]["accuracy_at_gold_level"] is None
    assert metrics["cascade"]["agreement_rate"] is None
    json.dumps(metrics)
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_evaluation/test_nodes.py`
Expected: `ModuleNotFoundError: No module named 'taxomind.pipelines.cascade_evaluation'`.

- [ ] **Step 3: Implement the evaluation nodes**

Create `src/taxomind/pipelines/cascade_evaluation/__init__.py` as an empty file.

`src/taxomind/pipelines/cascade_evaluation/nodes.py`:
```python
"""
Cascade evaluation nodes.

Scores the current ``inference_batch`` engine and the Laya cascade (Path A,
Path B, final) against gold codes. Correctness is judged at the gold code's
own level via ancestors, so it works for any taxonomy depth and for gold
codes that are not leaves.
"""

from typing import Any, Dict, List, Optional, Tuple
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SYSTEM_COLUMNS = {
    "current": "current_code",
    "path_a": "code_a",
    "path_b": "code_b",
    "cascade": "predicted_code",
}


# ============================================================================
# Eval set
# ============================================================================


def build_eval_queries(
    gold_targets: pd.DataFrame,
    taxonomy_key: str,
    eval_params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter gold rows to one taxonomy and emit aligned queries + gold frames."""
    df = gold_targets[gold_targets["taxonomy_key"] == taxonomy_key].copy()
    df["query_text"] = df["query_text"].fillna("").astype(str).str.strip()
    df["target_code"] = df["target_code"].fillna("").astype(str).str.strip()
    df = df[(df["query_text"] != "") & (df["target_code"] != "")]

    sample_size = eval_params.get("sample_size")
    if sample_size is not None and int(sample_size) < len(df):
        df = df.sample(n=int(sample_size), random_state=int(eval_params.get("seed", 42)))
    df = df.reset_index(drop=True)

    queries = pd.DataFrame({"query_id": range(len(df)), "text": df["query_text"]})
    target_level = (
        pd.to_numeric(df["target_level"], errors="coerce")
        if "target_level" in df.columns
        else pd.Series([np.nan] * len(df))
    )
    gold = pd.DataFrame(
        {
            "query_id": range(len(df)),
            "target_code": df["target_code"],
            "target_level": target_level.astype(float).values,
        }
    )
    logger.info(f"Eval set for {taxonomy_key}: {len(queries)} queries")
    return queries, gold


# ============================================================================
# Metrics helpers
# ============================================================================


def _ancestors(taxonomy_df: pd.DataFrame) -> Dict[str, Dict[int, str]]:
    """code -> {level: ancestor-or-self code}."""
    parent = {}
    for code, p in zip(taxonomy_df["code"], taxonomy_df["parentCode"]):
        parent[code] = None if (p is None or pd.isna(p) or p == "") else p
    level = {c: int(l) for c, l in zip(taxonomy_df["code"], taxonomy_df["level"])}
    result: Dict[str, Dict[int, str]] = {}
    for code in level:
        chain: Dict[int, str] = {}
        current = code
        while current is not None and current in level:
            chain[level[current]] = current
            current = parent.get(current)
        result[code] = chain
    return result


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


def _correct_at(pred: Any, gold: str, level: int, anc: Dict[str, Dict[int, str]]) -> bool:
    if not pred or pred not in anc:
        return False
    return anc[pred].get(level) is not None and anc[pred].get(level) == anc[gold].get(level)


def _first_error_level(path: Any, gold: str, gold_level: int, anc: Dict[str, Dict[int, str]]) -> str:
    steps = path if isinstance(path, list) else []
    for level in range(1, gold_level + 1):
        step = next((s for s in steps if s.get("level") == level), None)
        if step is None or step.get("code") != anc[gold].get(level):
            return str(level)
    return "none"


# ============================================================================
# Metrics
# ============================================================================


def compute_cascade_metrics(
    gold_df: pd.DataFrame,
    inference_predictions_df: pd.DataFrame,
    cascade_predictions_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Accuracy per system and level, plus cascade agreement/arbiter diagnostics."""
    anc = _ancestors(taxonomy_df)
    labels = dict(zip(taxonomy_df["code"], taxonomy_df["label"]))
    max_depth = int(taxonomy_df["level"].max())

    current = inference_predictions_df[["query_id", "predicted_code"]].rename(
        columns={"predicted_code": "current_code"}
    )
    df = gold_df.merge(current, on="query_id", how="left").merge(
        cascade_predictions_df, on="query_id", how="left"
    )
    df = df.astype(object).where(df.notna(), None)
    df["gold_known"] = df["target_code"].map(lambda c: c in anc)
    df["gold_level"] = df.apply(
        lambda r: max(anc[r["target_code"]]) if r["gold_known"] else None, axis=1
    )

    for system, col in SYSTEM_COLUMNS.items():
        df[f"{system}_correct"] = df.apply(
            lambda r: _correct_at(r[col], r["target_code"], r["gold_level"], anc)
            if r["gold_known"] else None,
            axis=1,
        )

    known = df[df["gold_known"]]
    n = len(known)

    systems: Dict[str, Any] = {}
    for system, col in SYSTEM_COLUMNS.items():
        by_level = {}
        for level in range(1, max_depth + 1):
            eligible = known[known["gold_level"] >= level]
            hits = sum(
                _correct_at(r[col], r["target_code"], level, anc)
                for _, r in eligible.iterrows()
            )
            by_level[str(level)] = _ratio(hits, len(eligible))
        systems[system] = {
            "accuracy_at_gold_level": _ratio(known[f"{system}_correct"].sum(), n),
            "accuracy_by_level": by_level,
            "null_rate": _ratio(known[col].isna().sum(), n),
        }

    both = known[known["code_a"].notna() & known["code_b"].notna()]
    agree = both[both["code_a"] == both["code_b"]]
    disagree = both[both["code_a"] != both["code_b"]]
    arbitrated = known[known["arbiter_used"] == True]  # noqa: E712 - object dtype

    def _recall(row: pd.Series) -> bool:
        cands = row["candidates_b"] if isinstance(row["candidates_b"], list) else []
        return any(
            anc.get(c["code"], {}).get(row["gold_level"]) == row["target_code"]
            for c in cands
        )

    first_errors = (
        known.apply(
            lambda r: _first_error_level(r["path"], r["target_code"], r["gold_level"], anc),
            axis=1,
        ).value_counts().to_dict()
        if n else {}
    )
    total_calls = float(known["laya_calls"].fillna(0).sum()) if n else 0.0
    total_latency = float(known["latency_ms"].fillna(0).sum()) if n else 0.0
    latencies = known["latency_ms"].dropna().astype(float)

    cascade = {
        "agreement_rate": _ratio(len(agree), n),
        "accuracy_when_agree": _ratio(agree["cascade_correct"].sum(), len(agree)),
        "accuracy_when_disagree": _ratio(disagree["cascade_correct"].sum(), len(disagree)),
        "arbiter_accuracy": _ratio(arbitrated["cascade_correct"].sum(), len(arbitrated)),
        "oracle_accuracy_on_disagreement": _ratio(
            (disagree["path_a_correct"] | disagree["path_b_correct"]).sum(), len(disagree)
        ),
        "winner_share": {
            str(k): float(v) for k, v in known["winner"].value_counts(normalize=True).items()
        },
        "path_b_recall_at_k": _ratio(known.apply(_recall, axis=1).sum() if n else 0, n),
        "path_a_first_error_level": {str(k): int(v) for k, v in first_errors.items()},
        "laya_calls_per_query_mean": _ratio(total_calls, n),
        "latency_ms_per_call_mean": _ratio(total_latency, total_calls),
        "latency_ms_per_query_p50": float(np.percentile(latencies, 50)) if len(latencies) else None,
        "latency_ms_per_query_p95": float(np.percentile(latencies, 95)) if len(latencies) else None,
    }

    metrics = {
        "n_queries": n,
        "gold_unknown": int((~df["gold_known"].astype(bool)).sum()),
        "systems": systems,
        "cascade": cascade,
    }

    comparison = pd.DataFrame(
        {
            "query_id": df["query_id"],
            "query": df["query"],
            "target_code": df["target_code"],
            "target_label": df["target_code"].map(labels.get),
            **{
                f"{system}_code": df[col] for system, col in SYSTEM_COLUMNS.items()
            },
            **{
                f"{system}_correct": df[f"{system}_correct"] for system in SYSTEM_COLUMNS
            },
            "conf_a": df["conf_a"],
            "conf_b": df["conf_b"],
            "score": df["score"],
            "winner": df["winner"],
        }
    )
    logger.info(
        "Cascade eval: "
        + ", ".join(
            f"{s}={v['accuracy_at_gold_level']}" for s, v in systems.items()
        )
    )
    return metrics, comparison
```

Note for the implementer: `SYSTEM_COLUMNS["current"]` is `"current_code"`, the renamed column, so the comparison frame gets `current_code` straight from `df`. If a boolean column such as `disagree["path_a_correct"]` contains `None` (it can't for known gold, by construction), `|` would fail. Known-gold rows always hold `True` or `False`.

- [ ] **Step 4: Run the tests to confirm they pass**

Run: `PYTEST tests/pipelines/cascade_evaluation/test_nodes.py`
Expected: all pass. If a fixture expectation is off by your own reasoning, recheck it by hand against the tiny tree in the test. Don't edit the expected values to match the output without understanding the cause.

- [ ] **Step 5: Commit**

```bash
git add src/taxomind/pipelines/cascade_evaluation tests/pipelines/cascade_evaluation
git commit -m "feat(cascade): add eval-set builder and cascade metrics

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: `cascade_evaluation` pipeline composition and docs

**Files:**
- Create: `src/taxomind/pipelines/cascade_evaluation/pipeline.py`, `docs/CASCADE_INFERENCE_README.md`
- Modify: `conf/base/catalog.yml` (append), `src/taxomind/pipeline_registry.py`
- Test: `tests/pipelines/cascade_evaluation/test_pipeline.py`

**Interfaces:**
- Consumes:
  - `cascade_pipeline.create_core_pipeline()`, `QUERY_LOADER_NODE_NAME` (Task 5);
  - `inference_pipeline.create_batch_pipeline()`;
  - `error_analysis_pipeline.create_pipeline()`, whose node `load_classifai_validation_targets` outputs `error_analysis_classifai_targets`;
  - `build_eval_queries`, `compute_cascade_metrics` (Task 6).
- Produces: registry key `"cascade_evaluation"`, and datasets `cascade_eval_gold`, `cascade_eval_metrics` and `cascade_eval_comparison`.

- [ ] **Step 1: Write the failing pipeline tests**

`tests/pipelines/cascade_evaluation/test_pipeline.py`:
```python
from taxomind.pipelines.cascade_evaluation import pipeline as eval_pipeline
from taxomind.pipelines.cascade_inference import pipeline as cascade_pipeline


def test_eval_pipeline_composes_both_engines_with_shared_queries():
    pipe = eval_pipeline.create_pipeline()
    names = {n.name for n in pipe.nodes}
    assert cascade_pipeline.QUERY_LOADER_NODE_NAME not in names
    assert {"load_classifai_validation_targets", "build_eval_queries",
            "format_predictions_batch_node", "format_cascade_predictions",
            "compute_cascade_metrics"} <= names
    producers = [n for n in pipe.nodes if "inference_queries_df" in n.outputs]
    assert [n.name for n in producers] == ["build_eval_queries"]


def test_eval_pipeline_free_inputs_and_outputs():
    pipe = eval_pipeline.create_pipeline()
    free = {i for i in pipe.inputs() if not i.startswith("params:")}
    assert free == {"classifai_validation_data", "taxonomy_index"}
    assert "params:inference_query_input" not in pipe.inputs()
    assert {"cascade_eval_metrics", "cascade_eval_comparison"} <= pipe.outputs()


def test_registry_exposes_cascade_evaluation():
    from taxomind.pipeline_registry import register_pipelines

    assert "cascade_evaluation" in register_pipelines()
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run: `PYTEST tests/pipelines/cascade_evaluation/test_pipeline.py`
Expected: `ImportError` (no `pipeline` module yet).

- [ ] **Step 3: Write the composed pipeline**

`src/taxomind/pipelines/cascade_evaluation/pipeline.py`:
```python
"""
Cascade evaluation pipeline.

Composes: gold targets (error_analysis) -> eval queries -> current
inference_batch engine + Laya cascade (shared setup, same queries) -> metrics.

Usage:
    kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.cascade_inference import pipeline as cascade_pipeline
from taxomind.pipelines.error_analysis import pipeline as error_analysis_pipeline
from taxomind.pipelines.inference import pipeline as inference_pipeline

from .nodes import build_eval_queries, compute_cascade_metrics


def create_pipeline(**kwargs) -> Pipeline:
    gold = error_analysis_pipeline.create_pipeline().only_nodes(
        "load_classifai_validation_targets"
    )
    prep = pipeline(
        [
            node(
                func=build_eval_queries,
                inputs=[
                    "error_analysis_classifai_targets",
                    "params:taxonomy_key",
                    "params:cascade_eval",
                ],
                outputs=["inference_queries_df", "cascade_eval_gold"],
                name="build_eval_queries",
            )
        ]
    )
    batch = inference_pipeline.create_batch_pipeline()
    current_engine = Pipeline(
        [n for n in batch.nodes if n.name != cascade_pipeline.QUERY_LOADER_NODE_NAME]
    )
    metrics = pipeline(
        [
            node(
                func=compute_cascade_metrics,
                inputs=[
                    "cascade_eval_gold",
                    "inference_predictions_df",
                    "cascade_predictions_df",
                    "inference_taxonomy_df",
                ],
                outputs=["cascade_eval_metrics", "cascade_eval_comparison"],
                name="compute_cascade_metrics",
            )
        ]
    )
    return gold + prep + current_engine + cascade_pipeline.create_core_pipeline() + metrics
```

- [ ] **Step 4: Add the catalog entries**

Append to `conf/base/catalog.yml`, under the cascade section from Task 5:
```yaml

cascade_eval_gold:
  type: MemoryDataset

cascade_eval_metrics:
  type: json.JSONDataset
  filepath: data/08_reporting/cascade_eval_metrics.json

cascade_eval_comparison:
  type: pandas.CSVDataset
  filepath: data/08_reporting/cascade_eval_comparison.csv
  save_args:
    index: false
```

- [ ] **Step 5: Register the pipeline**

In `src/taxomind/pipeline_registry.py`, add this import:
```python
from taxomind.pipelines.cascade_evaluation import (
    pipeline as cascade_evaluation_pipeline,
)
```
Then add `cascade_evaluation_pipe = cascade_evaluation_pipeline.create_pipeline()` and the dict entry `"cascade_evaluation": cascade_evaluation_pipe,`.

- [ ] **Step 6: Write the README**

`docs/CASCADE_INFERENCE_README.md`:
````markdown
# Hybrid Cascade Inference (Laya)

Experimental engine. It runs next to `inference_batch` and does not replace it. Design:
`docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md`.

## How it classifies

1. **Path A, top-down:** starting at the taxonomy root, Laya picks one child per level until it reaches a leaf. If a node has more than `cascade.max_options` children, they are first cut down to the most similar ones by embedding similarity.
2. **Path B, bottom-up:** the `cascade.top_k` leaves most similar to the query, by label embedding, are offered to Laya as one flat choice.
3. **Arbiter:** if A and B agree, the code is accepted. Otherwise Laya makes a binary choice between the two codes.

This works for any taxonomy in `taxonomy_index` (set `taxonomy_key`). Depth comes from `parentCode` and leaves from `isLeaf`.

## Setup

```bash
pip install "laya>=0.4.4"
```

The first run downloads `convaiinnovations/laya-multilingual`, which is set by `cascade.checkpoint`.

## Run

```bash
kedro run --pipeline=cascade_inference --params="taxonomy_key=ISCO,inference_query_input=I repair car engines"
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO"
```

Evaluation reads `classifai_validation_data`. It samples `cascade_eval.sample_size` rows using `cascade_eval.seed`; set the size to `null` to use all rows. It writes:

- `data/08_reporting/cascade_eval_metrics.json`, which holds:
  - accuracy at the gold code's level and accuracy at each level, for `current`, `path_a`, `path_b` and `cascade`;
  - agreement and arbiter statistics, including the oracle (whether A or B was right when they disagreed);
  - Path B recall@K;
  - the level where Path A first went wrong;
  - Laya calls and latency.
- `data/08_reporting/cascade_eval_comparison.csv`, with one row per query, for error review.

## Reading the numbers

- `path_b_recall_at_k` is low: retrieval is the bottleneck, not Laya. Raise `top_k` or improve the embeddings.
- `oracle_accuracy_on_disagreement` is much higher than `arbiter_accuracy`: the arbiter is the weak link.
- Low accuracy everywhere with `laya_calls` > 0: you're seeing the zero-shot limit. Fine-tuning is the next project.

## Tests

```bash
pytest tests/utils/test_laya_utils.py tests/pipelines/cascade_inference tests/pipelines/cascade_evaluation -m "not slow"
pytest tests/utils/test_laya_utils.py -m slow   # real checkpoint
```
````

- [ ] **Step 7: Run all the cascade tests to confirm they pass**

Run: `PYTEST tests/utils tests/pipelines/cascade_inference tests/pipelines/cascade_evaluation -m "not slow"`
Expected: all pass.

Then run the full suite to confirm nothing else broke: `PYTEST tests -m "not slow"`. Expected: all pass. If an unrelated test fails, check whether it fails the same way without this branch's changes, for example by running it on `main` in a separate checkout. Report any pre-existing failures by name; don't fix them here.

- [ ] **Step 8: Commit**

```bash
git add src/taxomind/pipelines/cascade_evaluation/pipeline.py conf/base/catalog.yml src/taxomind/pipeline_registry.py tests/pipelines/cascade_evaluation/test_pipeline.py docs/CASCADE_INFERENCE_README.md
git commit -m "feat(cascade): add cascade_evaluation pipeline and README

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Manual end-to-end check (after Task 7; needs data)

The worktree's `data/` is empty. To run on real data, copy or symlink the taxonomy index parquet and the validation CSV from the main checkout, at the paths in `conf/base/catalog.yml`:
- `data/03_primary/taxonomies/index/ISCO.parquet`
- `data/01_raw/taxonomies/validation_data/export-2026-01-19T14_43_24.581Z.csv`

Then run:
```bash
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,cascade_eval.sample_size=50"
```
Inspect `data/08_reporting/cascade_eval_metrics.json`. This step is a sanity check, not a gate. Report the numbers to the user.
