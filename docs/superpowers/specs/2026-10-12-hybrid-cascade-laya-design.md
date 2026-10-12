# Hybrid Cascade Classification with Laya — Design

- **Date:** 2026-10-12
- **Branch:** `claude/hybrid-cascade-classification-laya-c38f8c`
- **Status:** Draft, awaiting review
- **Scope:** Experiment. A new Kedro inference pipeline plus an evaluation pipeline. No API changes.

## 1. Goal

Find out whether a hybrid cascade built on the **Laya** decision model (a choice classifier with no text generation) can beat the current embedding-only `inference_batch` pipeline at mapping free text to taxonomy leaf codes. The cascade runs two classification paths and arbitrates between them:

- **Path A, top-down:** Laya picks one child at each level until it reaches a leaf.
- **Path B, bottom-up:** embedding retrieval returns the top-K leaves, then Laya picks one of them.
- **Arbitration:** if A and B agree, accept the code. If they disagree, Laya makes a binary choice between them.

**Success criterion.** We get a reproducible run (`kedro run --pipeline cascade_evaluation`) that reports:

- accuracy at each level, for the current engine and for the cascade (both paths and the final result);
- agreement and arbitration statistics;
- latency.

All of it is computed on the same labelled queries for both engines. Those numbers decide whether we invest in fine-tuning and wire the cascade into the API.

## 2. Context and constraints

- **The current inference pipeline has no LLM.** It does nomic-embed retrieval over a numpy cosine index, then embedding-based top-down routing with sibling-gap stopping, then validation (`src/taxomind/pipelines/inference/`).
- **The pipeline must be taxonomy-agnostic, like the current one.** Everything is driven by `params:taxonomy_key` and the `taxonomy_index` partition (columns include `code`, `parentCode`, `level`, `label`, `definition`, `isLeaf` and `embedding_*`). The code contains no ISCO-specific logic and no fixed depth.
- **Queries are multilingual.** The default checkpoint is therefore `convaiinnovations/laya-multilingual`:
  - mmBERT-base, 322M parameters;
  - 1024-token default context, which `max_len` can raise to 8192 (with possible accuracy loss).
- **Laya `choice` API.** The call is `agent.predict(fields, questions)`. A question has `type: "choice"`, an `instructions` string, and `criteria: {option_key: description}`. Every option's description uses up context, so the binding limit is **tokens, not option count**.
- **Zero-shot only for now.** The model card reports weak zero-shot accuracy (~0.35 on its typed-decision benchmark), so this experiment establishes the zero-shot baseline. Fine-tuning is a later, separate project.

## 3. Out of scope

- API, router and kedro-boot session wiring
- asyncio concurrency (in batch Kedro, A and B are independent nodes)
- fine-tuning, and exporting the training set
- adding `laya` to `requirements-prod.txt`

## 4. Architecture

```
inference setup (reused nodes)            load_laya_model
 ├─ load_embedding_model                        │
 ├─ load_taxonomy_index ─┬─ load_taxonomy_graph │
 │                       └─ build_retrieval_index
 ├─ load_queries ─ embed_queries                │
 │                                              │
 ├──────────────► route_topdown_laya (Path A) ◄─┤
 ├──────────────► retrieve_and_choose_laya (B) ◄┤
 │                                              │
 └──────► arbitrate (A, B) ◄────────────────────┘
                 │
          format_cascade_predictions → cascade_predictions_df
```

### 4.1 New package: `src/taxomind/pipelines/cascade_inference/`

**Reused nodes.** These are imported from `taxomind.pipelines.inference.nodes`, not copied:

- `load_embedding_model` (from `taxomind.utils.embedding_utils`)
- `load_taxonomy_index`
- `load_taxonomy_graph`
- `build_retrieval_index`
- `load_queries`
- `embed_queries`

**New nodes, in `nodes.py`:**

| Node | Inputs | Output | Behaviour |
|---|---|---|---|
| `load_laya_model` | `params:cascade.checkpoint`, `params:cascade.max_len`, `params:cascade.device` | `cascade_laya_chooser` | Builds a `LayaChooser`. If `laya` isn't importable, raises `ImportError` with an install hint. |
| `route_topdown_laya` | queries embedded df, taxonomy df, taxonomy graph, retrieval index, chooser, `params:cascade` | `cascade_path_a_df` | Path A (see 4.3). |
| `retrieve_and_choose_laya` | queries embedded df, taxonomy df, retrieval index, chooser, `params:cascade` | `cascade_path_b_df` | Path B (see 4.4). |
| `arbitrate` | `cascade_path_a_df`, `cascade_path_b_df`, queries df, taxonomy df, chooser, `params:cascade` | `cascade_arbitrated_df` | Arbitration (see 4.5). |
| `format_cascade_predictions` | `cascade_arbitrated_df`, taxonomy df | `cascade_predictions_df` | Output schema (see 4.6). |

The wiring lives in `pipeline.py` and exposes `create_pipeline()`. It is registered as `"cascade_inference"` in `src/taxomind/pipeline_registry.py`.

### 4.2 Laya wrapper: `src/taxomind/utils/laya_utils.py`

This is the only module that imports `laya`.

```python
@dataclass
class ChoiceResult:
    code: str | None            # selected option key
    probs: dict[str, float]     # full distribution over options
    latency_ms: float
    error: str | None = None

class LayaChooser:
    def __init__(self, checkpoint: str, max_len: int, device: str | None = None): ...
    def choose(self, text: str, options: dict[str, str], instructions: str) -> ChoiceResult: ...
```

- If `options` has exactly one key, `choose` returns it with `probs={key: 1.0}` and makes no model call.
- It catches exceptions from the model and returns them as `ChoiceResult(code=None, error=...)`, so a single query never aborts the batch.
- It counts inputs whose estimated token length is over `max_len`. Node callers log the total once.
- Tests replace it with `FakeChooser`, which implements the same interface.

### 4.3 Path A: Laya top-down

For each query:

1. `current = "__root__"` (the graph's synthetic root, so root nodes are the first options).
2. Loop:
   - `children = graph[current]`
   - If there are no children, stop at `current`.
   - If `len(children) > max_options`, keep the top `max_options` children by cosine similarity between the query embedding and each child's `embedding_label`. This is the wide-node guard; it records `narrowed=True` for that step.
   - Build the options as `{code: option_text(code)}` and call `chooser.choose(query, options, instructions_topdown)`.
   - Append `(level, code, prob)` to the path and set `current = chosen`.
   - Stop when `current` is a leaf (`isLeaf=True`, or it has no children in the graph), or when `max_depth` is reached as a safety cap.
3. If any step returns `error`, stop. Return the deepest code reached, with `path_a_error` set.

Output columns:

- `query_id`
- `code_a`, `conf_a` (the probability of the final step)
- `path_a` (a list of `{level, code, prob, narrowed}`)
- `laya_calls_a`, `latency_ms_a`
- `path_a_error`

Depth is never assumed, so ISCO (4 levels), ISIC (4 levels with letter sections) and uneven custom trees all work.

### 4.4 Path B: retrieval, then Laya

For each query:

1. Run cosine search between the query embedding and the `embedding_label` of every **leaf** in the retrieval index. Take the top `top_k` (default 20).
2. Call `chooser.choose(query, {code: option_text(code)}, instructions_bottomup)`.

Output columns:

- `query_id`
- `code_b`, `conf_b`
- `candidates_b` (a list of `{code, sim}`)
- `laya_calls_b`, `latency_ms_b`
- `path_b_error`

### 4.5 Arbitration

| Case | Result | `winner` |
|---|---|---|
| `code_a == code_b` (neither null) | that code; confidence = `max(conf_a, conf_b)` | `agree` |
| Both non-null and different | `chooser.choose(query, {code_a: text, code_b: text}, instructions_arbiter)` | `A` or `B` |
| Only A is non-null | `code_a` | `A_only` |
| Only B is non-null | `code_b` | `B_only` |
| Arbiter call errors | the code with the higher of `conf_a` / `conf_b` | `fallback_conf` |
| Both are null | `None`; `stopping_reason="laya_error"` | `none` |

Codes from different levels can disagree, for example when Path A stopped early because of an error. They are still arbitrated as two options.

### 4.6 Output schema: `cascade_predictions_df`

The **core columns** match `inference_predictions_df`, so evaluation can treat both engines the same way:

- `query_id`, `query`
- `predicted_code`, `predicted_label`, `predicted_level`
- `score` (the final confidence)
- `path` (the Path A path)
- `stopping_reason`

**Cascade-specific columns:**

- `code_a`, `conf_a`, `code_b`, `conf_b`
- `agreed`, `arbiter_used`, `winner`, `arbiter_probs`
- `candidates_b`
- `laya_calls` (total), `latency_ms` (total Laya time)
- `error`

### 4.7 Option text

`option_text(code)` depends on `params:cascade.option_text`:

- `label`: the `label` column.
- `label_definition` (default): `label` + `": "` + `definition`, with the definition truncated to `definition_max_chars` (default 200). If the definition is empty, it falls back to `label`.

Instruction templates are parameters, with neutral and taxonomy-agnostic defaults. For example:

> "Select the category that best describes the activity or occupation in the text."

## 5. Evaluation pipeline: `src/taxomind/pipelines/cascade_evaluation/`

### 5.1 Composition

It is registered as `"cascade_evaluation"` and composed in `pipeline_registry.py` from these parts:

- the `error_analysis` node `load_classifai_validation_targets` (gold targets);
- `build_eval_queries`;
- `inference_batch` without its `load_queries` node;
- `cascade_inference` without its `load_queries` node;
- `compute_cascade_metrics`.

`build_eval_queries` outputs both `inference_queries_df` and `cascade_queries_df`. Both engines therefore see exactly the same queries, and nothing needs remapping at the parameter level.

### 5.2 Nodes

**`build_eval_queries(gold_targets, params:taxonomy_key, params:cascade_eval)`**

- **Input:** any frame with `taxonomy_key`, `query_text` and `target_code` (`target_level` is optional). The default wiring uses `error_analysis_classifai_targets`, and any other gold source with the same columns can be swapped in through the catalog.
- **Filtering:**
  - keep only rows for the taxonomy key;
  - drop empty `query_text` and empty `target_code`;
  - sample `sample_size` rows with `seed` (`null` means all rows).
- **Outputs:** the queries frame `(query_id, text)` twice, as the two dataset names above, plus `cascade_eval_gold` `(query_id, target_code, target_level)`.

**`compute_cascade_metrics(cascade_eval_gold, inference_predictions_df, cascade_predictions_df, taxonomy df)`**

- **Correctness is checked at the gold's own level.** A prediction counts as correct at level *L* if its ancestor at *L* equals the gold's ancestor at *L*. Ancestors come from walking `parentCode` in the taxonomy, so the check works at any depth and handles gold codes that aren't leaves.
- **Systems scored:** `current` (inference_batch), `path_a`, `path_b` and `cascade`.
- **Metrics per system:**
  - accuracy at the gold level;
  - accuracy at each level from 1 up to the taxonomy's maximum depth;
  - the share of predictions that are null.
- **Cascade diagnostics:**
  - agreement rate;
  - accuracy when A and B agree versus when they disagree;
  - arbiter accuracy among disagreements;
  - oracle accuracy, i.e. the share of disagreements where A or B is correct;
  - share of each `winner` value;
  - Path B recall@K (the gold leaf, or its descendant at gold level, is among the candidates);
  - the distribution of the Path A level where it first went wrong;
  - Laya calls per query (mean);
  - latency p50 and p95, per call and per query.
- **Outputs:**
  - `cascade_eval_metrics`: a JSON dict.
  - `cascade_eval_comparison`: one row per query with gold, current, A, B and final codes and labels, confidences, `winner`, and correctness flags.

### 5.3 Catalog (`conf/base/catalog.yml`)

| Dataset | Type | Path |
|---|---|---|
| `cascade_laya_chooser`, `cascade_path_a_df`, `cascade_path_b_df`, `cascade_arbitrated_df`, `cascade_predictions_df`, `cascade_queries_df`, `cascade_queries_embedded_df`, `cascade_eval_gold` | MemoryDataset (`copy_mode: assign` for the chooser) | n/a |
| `cascade_eval_metrics` | `json.JSONDataset` | `data/08_reporting/cascade_eval_metrics_${taxonomy_key}.json` (or a fixed name if the catalog can't interpolate params) |
| `cascade_eval_comparison` | `pandas.CSVDataset` | `data/08_reporting/cascade_eval_comparison.csv` |

Whether `cascade_inference` shares the reused setup nodes' dataset names (`inference_embedding_model`, `inference_taxonomy_df` and so on) or has its own namespaced copies is decided in the plan. The requirement is that when `cascade_evaluation` composes both engines, the shared setup runs only once.

### 5.4 Parameters (`conf/base/parameters_cascade.yml`)

```yaml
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

## 6. Error handling

- `laya` is missing: `load_laya_model` fails fast with the message ``pip install laya``.
- A single Laya call fails: it is captured in `ChoiceResult.error`; the path stops and records the error; arbitration falls back (see 4.5).
- A node has one child: it is auto-selected, with no model call.
- A node has no children, or isn't in the graph: Path A stops there.
- An input is over `max_len`: the SDK truncates it, and one warning per node reports the count.
- The taxonomy key isn't in `taxonomy_index`: the error comes from the existing `load_taxonomy_index`, unchanged.

## 7. Testing

The tests live in `tests/pipelines/cascade_inference/` and `tests/pipelines/cascade_evaluation/`.

**Fixtures:**

- A **synthetic non-ISCO taxonomy** with letter codes and uneven depth. Branch `A` is 2 levels deep, branch `B` is 3 levels deep, and node `B1` has 30 children to exercise the wide-node guard. It has small random but deterministic `embedding_label` vectors.
- `FakeChooser`, scripted per (query, option set). By default it picks the option whose key is mentioned in the query, otherwise the first option, and it can be configured to raise errors.

**Unit tests:**

- Path A reaches a leaf at depth 2 and at depth 3.
- The wide-node guard narrows to `max_options` and sets `narrowed`.
- Path A auto-selects single children without calling the chooser (the call count is checked).
- Path A stops at the deepest code on error.
- Path B only returns leaves, with `len(candidates) == top_k`.
- Arbitration covers every row in the table in 4.5.
- `format_cascade_predictions` contains the core columns of `inference_predictions_df`.
- Metrics:
  - correctness at gold level when gold is a non-leaf;
  - accuracy at each level;
  - agreement and oracle stats on hand-built frames.
- `build_eval_queries` filtering and deterministic sampling.

**Integration test** (`@pytest.mark.slow`, skipped if `laya` isn't importable): it loads the real checkpoint and runs `LayaChooser.choose` on 3 queries, checking that each returns a valid key and that its probabilities sum to ~1.

## 8. Dependencies

`laya` is added to `requirements.txt`, and to the pixi environment if one is present on this branch. It is not added to `requirements-prod.txt` for now.

## 9. Open risks

- **Zero-shot quality** may be close to random for fine-grained leaves. Evaluation reports Path B recall@K separately, so retrieval failures can be told apart from Laya failures.
- **Throughput:** Path A makes about 4 calls per query, Path B 1, and the arbiter up to 1. On CPU, a 500-query eval could take minutes. The `sample_size` parameter bounds this.
- **The exact SDK surface** (batch API, how probabilities are returned) must be confirmed when implementing. `LayaChooser` isolates any differences from the rest of the code.
