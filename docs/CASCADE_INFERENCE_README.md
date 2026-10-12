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

The first run downloads the multilingual Laya checkpoint (`cascade.checkpoint: multilingual`, which Laya resolves to `convaiinnovations/laya`, subfolder `multilingual`).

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
