# Hybrid Cascade Inference (Laya / LLM)

Experimental engine. It runs next to `inference_batch` and does not replace it. Design:
`docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md`.

## How it classifies

1. **Path A, top-down:** starting at the taxonomy root, the model picks one child per level until it reaches a leaf. If a node has more than `cascade.max_options` children, they are first cut down to the most similar ones by embedding similarity.
2. **Path B, bottom-up:** the `cascade.top_k` leaves most similar to the query, by label embedding, are offered to the model as one flat choice.
3. **Arbiter:** if A and B agree, the code is accepted. Otherwise the model makes a binary choice between the two codes.

This works for any taxonomy in `taxonomy_index` (set `taxonomy_key`). Depth comes from `parentCode` and leaves from `isLeaf`.

## Backends: local Laya or a prompted LLM

Each of the three steps can use a different backend. `conf/base/parameters_cascade.yml` defines named backends under `cascade.backends` and assigns them under `cascade.steps`:

| Backend | `type` | Runs | Confidence |
|---|---|---|---|
| `laya` | `laya` | in-process Laya checkpoint | Laya option probabilities |
| `llm` | `llm`, `provider: openai` | any OpenAI-compatible `/chat/completions` API (OpenAI, OpenRouter, vLLM, LM Studio, gateways) | from answer-token log-probs when the server returns them, else empty (`null` score) |
| `ollama` | `llm`, `provider: ollama` | local Ollama native `/api/chat` | log-probs on Ollama ≥ 0.12, else empty |

Only the backends named in `steps` are loaded, and steps that name the same backend share one instance. Add more named backends (for example a second model) by copying a block under `backends`.

The LLM sees the options as a numbered list and must answer with a number. An answer outside the list is recorded as an `invalid_choice` error, never guessed. Transient HTTP errors (429, 5xx, timeouts) are retried with exponential backoff; `concurrency` sets how many queries are sent in parallel. The API key is read from the environment variable named in `api_key_env` (default `OPENAI_API_KEY`; `null` for servers without auth) and is never written to outputs.

Switch backends per run without editing files:

```bash
# LLM arbiter only
kedro run --pipeline=cascade_inference --params="taxonomy_key=ISCO,inference_query_input=I repair car engines,cascade.steps.arbiter=llm"
# everything on a local Ollama model
kedro run --pipeline=cascade_inference --params="taxonomy_key=ISCO,inference_query_input=I repair car engines,cascade.steps.topdown=ollama,cascade.steps.bottomup=ollama,cascade.steps.arbiter=ollama"
# a different remote model
kedro run --pipeline=cascade_inference --params="...,cascade.steps.bottomup=llm,cascade.backends.llm.model=gpt-4.1"
```

## Setup

```bash
pip install "laya>=0.4.4"          # only for the laya backend
export OPENAI_API_KEY=...          # only for the llm backend
ollama pull qwen2.5:7b-instruct    # only for the ollama backend
```

The first Laya run downloads the multilingual checkpoint (`checkpoint: multilingual`, which Laya resolves to `convaiinnovations/laya`, subfolder `multilingual`).

## Benchmark

```bash
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,cascade_run=laya_all"
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,cascade_run=llm_arbiter,cascade.steps.arbiter=llm"
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,cascade_run=llm_all,cascade.steps.topdown=llm,cascade.steps.bottomup=llm,cascade.steps.arbiter=llm"
python scripts/compare_cascade_runs.py      # one column per run
```

Evaluation reads `classifai_validation_data`. It samples `cascade_eval.sample_size` rows using `cascade_eval.seed` (the same seed gives the same queries in every run); set the size to `null` to use all rows. Each run writes to `data/08_reporting/cascade_eval/<cascade_run>/`:

- `metrics.json`, which holds:
  - the run name and the backend config used for each step;
  - accuracy at the gold code's level and accuracy at each level, for `current`, `path_a`, `path_b` and `cascade`;
  - agreement and arbiter statistics, including the oracle (whether A or B was right when they disagreed);
  - Path B recall@K;
  - the level where Path A first went wrong;
  - model calls, tokens (LLM backends), latency and error rate.
- `comparison.csv`, with one row per query, for error review.

## Reading the numbers

- `path_b_recall_at_k` is low: retrieval is the bottleneck, not the chooser. Raise `top_k` or improve the embeddings.
- `oracle_accuracy_on_disagreement` is much higher than `arbiter_accuracy`: the arbiter is the weak link. Try an LLM arbiter only (cheap: it runs only on disagreements).
- `error_rate` is high on an LLM run: check `comparison.csv` / logs for `invalid_choice` or HTTP errors (rate limits: lower `concurrency`).
- Low accuracy everywhere with `model_calls` > 0: you're seeing the zero-shot limit. Fine-tuning is the next project.

## Tests

```bash
pytest tests/utils tests/pipelines/cascade_inference tests/pipelines/cascade_evaluation -m "not slow"
pytest tests/utils/test_laya_utils.py -m slow   # real checkpoint
```
