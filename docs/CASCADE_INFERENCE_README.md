# Hybrid Cascade and LLM Path Choice (Laya / LLM)

Experimental engines. They run next to `inference_batch` and do not replace it. Design:
`docs/superpowers/specs/2026-10-12-hybrid-cascade-laya-design.md`.

There are two strategies. Both work for any hierarchical taxonomy in `taxonomy_index` (set `taxonomy_key`): structure comes from `parentCode` / `isLeaf`, and levels are positions in the tree. Nothing is specific to ISCO or ISIC.

| Pipeline | Strategy | Best with |
|---|---|---|
| `cascade_inference` / `cascade_evaluation` | top-down + bottom-up + arbiter | Laya (many small choices) |
| `path_inference` / `path_evaluation` | retrieve top-K full paths, one LLM call picks a path and a depth | prompted LLMs |

## Strategy 1: cascade

1. **Path A, top-down:** starting at the taxonomy root, the model picks one child per level until it reaches a leaf. If a node has more than `cascade.max_options` children, they are first cut down to the most similar ones by embedding similarity.
2. **Path B, bottom-up:** the `cascade.top_k` leaves most similar to the query, by label embedding, are offered to the model as one flat choice.
3. **Arbiter:** if A and B agree, the code is accepted. Otherwise the model makes a binary choice between the two codes.

## Strategy 2: LLM path choice

1. Every leaf defines one path: its chain of ancestors from level 1 down to the leaf.
2. Each node's similarity to the query is the mean cosine over its embedding views (`path_choice.node_views`, default label + definition + examples; a view a node lacks is skipped). A path combines its nodes' similarities (`path_choice.path_scoring`: `mean`, `max`, or `leaf` only, the default). The `path_choice.top_k` best paths (default 30) become candidates.

   Recall@30 on the 500-query eval sets: ISCO 0.918 with label-only scoring vs 0.960 with label + definition + examples and leaf scoring; ISIC 0.900 vs 0.918. Subtracting similarity to the negative examples helped ISIC but hurt ISCO, so it is not used.
3. One LLM call gets the labeled record and the numbered candidate paths, for example `3. [1] Professionals > [2] Teaching Professionals > [3] … > [4] …`, with only the category labels by default (`path_choice.option_text: label`; `label_definition` and `contrastive` add notes per category). It returns `{path, level, confidence}`: the path that fits, and **the deepest level the record actually supports**. The prediction is that path's node at that level.

For example, "Job description: Teaching / Industry / workplace: Education" can stop at level 2 (Teaching Professionals) instead of guessing a level-4 leaf. Evaluation counts this as correct when the gold code is at that level, and reports how often predictions are too shallow or too deep.

## The prompt

**Labeled record fields.** The model sees each input field with its label, not one concatenated string:

```
Job description: cleaning hotel
Industry / workplace: cleaning hotel
```

`llm_eval.query_fields` maps source columns to labels, in order. Without that mapping, all `field_*` columns are used with labels made from the column names. Embedding retrieval still uses the plain `text`.

**Per-taxonomy wording.** The instructions contain `{taxonomy}` and `{subject}`, which are filled from `taxonomy_profiles.<taxonomy_key>`:

```yaml
taxonomy_profiles:
  ISCO:
    name: ISCO-08 (International Standard Classification of Occupations)
    subject: the occupation of the person described, i.e. the job they do
  MY_TAXONOMY:            # add one block per new taxonomy
    name: ...
    subject: ...
```

A taxonomy without a profile still works: its key is used as the name and "the record" as the subject.

**Validated output.** Answers are Pydantic models (`ChoiceAnswer{choice, confidence}`, `PathAnswer{path, level, confidence}`), and providers are asked for structured output where they support it:

| Provider | Mechanism |
|---|---|
| `anthropic` | official SDK, `messages.parse(output_format=Model)` |
| `openai` | `response_format` JSON schema (strict) |
| `ollama` | `format` JSON schema |

An answer that fails validation, a path or level that is out of range, a refusal or a truncated answer is recorded as an error. It is never guessed.

## Taxonomy reference text (Sonnet)

`enrich_taxonomy_contrastive` writes `data/03_primary/taxonomies/contrastive/<taxonomy_key>.parquet`. For every node it contains a short definition, positive examples written like real records (for non-leaf nodes, some too vague for a single subcategory) and hard negative examples. Each negative belongs to a named neighbouring node (`negative_example_codes`).

Neighbours are the nodes at the same level most similar by embedding (label + definition + examples). At most `max_siblings` of them share the node's parent, and at least `min_other_branch` come from another top-level branch, so far-apart confusions such as Cooks / Chefs / Fast Food Preparers are covered. Settings are in `conf/base/parameters_enrich_taxonomy.yml` under `taxonomy_contrastive`.

```bash
kedro run --pipeline=enrich_taxonomy_contrastive --params="taxonomy_key=ISCO"
kedro run --pipeline=enrich_taxonomy_contrastive --params="taxonomy_key=ISCO,taxonomy_contrastive.codes=5120 3434"   # a sample
```

Rows without an error are reused on the next run (`resume_from`), so rerunning only redoes failed nodes. The older `enrich_taxonomy` pipeline (gpt-4.1-mini, two label-similar neighbours) is unchanged.

**Does the reference text help the path choice?** Not measurably. Haiku runs on the 500-query eval sets, scored against the reviewed gold (correct at the gold level):

| Category notes (`option_text`) | ISCO | ISIC | Tokens per query (ISCO) |
|---|---|---|---|
| official definition, 150 characters (`label_definition`) | 80.6% | 74.2% | 6.8k |
| Sonnet short definition (`contrastive`, 0 examples) | 81.2% | 73.6% | 8.3k |
| short definition + 2 "not:" records (`contrastive`, `n_negative_shown: 2`) | 76.4% | 71.0% | 13.2k |

Definitions make no significant difference (paired sign test p≈0.85); the negatives are worse (ISCO p≈0.04). So the default shows labels only. The reference text is still used by the gold audit and the adjudicator.

## Taxonomy-specific text in prompts

The only taxonomy-specific text in any prompt is `taxonomy_profiles.<key>.name` and `subject`. Every taxonomy gets the same instructions, so adding a taxonomy means adding a profile and nothing else.

Per-taxonomy coding rules were tried in December 2026 and removed to keep prompts uniform:
- ISCO group-6 farming rule: accuracy unchanged (82.2% vs 82.6%) and exact match up from 60.4% to 64.2%.
- Generic depth line: lowered ISIC accuracy by about 4 points.

Two identical ISIC Haiku runs gave the same prediction on only 76% of queries, and their accuracy differed by about 3 points. Treat differences of that size as noise.

## Laya path choice

With `path_choice.backend=laya`, Laya makes one choice over the candidate paths. Each node gets the summed probability of the candidate paths that pass through it. The prediction is the deepest node on the most probable chain whose mass is at least `stop_threshold`. `metrics.json` includes `stop_threshold_sweep` (accuracy and mean depth for τ from 0.1 to 0.9), computed from the stored masses, so one run is enough to tune τ.

Measured on ISCO, 500 queries:
- Best τ (0.1) gave 12.4% accuracy, against 46.2% for simply taking the top retrieved path with no model.
- Laya picks a path containing the gold code in only 13% of queries, although retrieval puts it among the candidates 96% of the time.
- Appending the leaf definitions to the options changed nothing; Laya most likely truncates the options.

## Gold audit (Sonnet)

`gold_audit` is a blind review of the evaluation set's gold labels. For each query the reviewer sees the record and the distinct codes from three sources, shuffled and unlabelled: the gold code, a `path_eval` run's prediction and the current engine's prediction.

It returns, for each candidate:
- a verdict: `correct`, `too_specific`, `too_broad` or `wrong`;
- plus, per query, the code it would assign itself and a rating of how informative the record is.

```bash
kedro run --pipeline=gold_audit --params="taxonomy_key=ISCO,eval_run=audit_haiku_paths,gold_audit.predictions_run=haiku_paths"
```

Output goes to `data/08_reporting/gold_audit/<eval_run>/audit.csv` and `summary.json`. Because the reviewer is also a Claude model, it may share the predicting model's biases. Spot-check a sample by hand before relabelling.

### Reviewed gold set

`scripts/reviewed_gold.py` turns one or more audit runs, plus an optional hand-review CSV, into `data/08_reporting/gold_audit/reviewed/<taxonomy>_gold_reviewed.csv`. For each query it takes the first of these that applies:
1. the hand-reviewed code;
2. the code all audit runs agree on;
3. if the runs give different codes on the same branch, their deepest shared code;
4. otherwise the query is marked unresolved.

With `--adjudicator opus`, every query where the audit runs disagree (or one failed) goes to Claude Opus instead of steps 3–4. Opus sees both reviewers' codes and reasons, the original label and the predictions, and may choose any code of the taxonomy. Its decisions are cached in `<taxonomy>_adjudication.csv`, so re-runs only send new disagreements.

The reviewed gold sets in `data/08_reporting/gold_audit/reviewed/` were built when the audits and Opus still received coding rules (including the ISCO group-6 rule). The hand-reviewed ISCO codes follow that rule too. Future audits run without rules.

It also reports drift between the audit runs and re-scores every run in `cascade_eval` / `path_eval` against both the original and the reviewed gold (`rescored_runs.csv`). The audit shows the reviewer the audited run's predictions, so the reviewed gold favours that run somewhat.

```bash
python scripts/reviewed_gold.py --taxonomy ISCO --audits isco_audit_rules_s7 isco_audit_rules_s8 \
    --review data/08_reporting/gold_audit/audit_haiku_paths/review_results.csv --adjudicator opus
python scripts/reviewed_gold.py --taxonomy ISIC --audits isic_audit_rules_s7 isic_audit_rules_s8 --adjudicator opus
```

## Confidence

| `conf_source` | Where it comes from | Calibrated? |
|---|---|---|
| `laya` | Laya option probabilities | yes (model probabilities) |
| `logprobs` | probability of the answer token (OpenAI-compatible, Ollama ≥ 0.12) | roughly |
| `self_reported` | the `confidence` field the model writes | no: treat it as a ranking signal |
| `single_option` | only one option was available | n/a |

The Anthropic API returns no token log-probabilities, so Claude's confidence is always `self_reported`. `path_eval` reports `confidence_mean_when_correct` and `confidence_mean_when_wrong` so you can see how informative it is.

## Backends

`conf/base/parameters_cascade.yml` defines named backends under `choice_backends`. `cascade.steps` assigns them to the cascade steps, and `path_choice.backend` names one for the path strategy (it must be `type: llm`).

| Backend | `type` / `provider` | Runs |
|---|---|---|
| `laya` | `laya` | in-process Laya checkpoint |
| `llm` | `llm` / `openai` | any OpenAI-compatible `/chat/completions` API (OpenAI, OpenRouter, vLLM, LM Studio, gateways) |
| `haiku` | `llm` / `anthropic` | Claude via the official `anthropic` SDK (`claude-haiku-5-5`) |
| `ollama` | `llm` / `ollama` | local Ollama native `/api/chat` |

Only backends that are actually named get loaded, and steps that name the same backend share one instance. To add a model, copy a block under `choice_backends`. Transient errors (429, 5xx, timeouts) are retried with backoff, and `concurrency` sets how many queries are sent in parallel. API keys are read from the environment variable named in `api_key_env` and are never written to outputs.

Anthropic specifics: don't set `temperature` (current models reject non-default values); `thinking: adaptive` with `effort: low` keeps latency and cost down. If the API key is not scoped to a workspace, set `ANTHROPIC_WORKSPACE_ID` (the name is configurable with `workspace_id_env`).

Override per run without editing files:

```bash
kedro run --pipeline=cascade_inference --params="taxonomy_key=ISCO,inference_query_input=I repair car engines,cascade.steps.arbiter=haiku"
kedro run --pipeline=path_inference --params="taxonomy_key=ISIC,inference_query_input=I repair car engines,path_choice.backend=llm"
kedro run --pipeline=path_evaluation --params="taxonomy_key=ISCO,eval_run=haiku_k50,path_choice.top_k=50"
```

## Setup

```bash
pip install "laya>=0.4.4" anthropic   # laya backend / anthropic provider
ollama pull qwen2.5:7b-instruct       # only for the ollama backend
```

Keys go in `.env` at the project root (loaded automatically, and real environment variables take precedence): `ANTHROPIC_API_KEY`, optionally `ANTHROPIC_WORKSPACE_ID`, and `OPENAI_API_KEY`.

On the first Laya run, the multilingual checkpoint is downloaded (`checkpoint: multilingual`, which resolves to `convaiinnovations/laya`, subfolder `multilingual`).

## Benchmark

```bash
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,eval_run=laya_all"
kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO,eval_run=haiku_arbiter,cascade.steps.arbiter=haiku"
kedro run --pipeline=path_evaluation --params="taxonomy_key=ISCO,eval_run=haiku_paths"
python scripts/compare_cascade_runs.py      # one column per run, both strategies
```

Evaluation reads `classifai_validation_data` and samples `llm_eval.sample_size` rows using `llm_eval.seed`. The same seed gives the same queries in every run; set the size to `null` to use all rows. Results are written to `data/08_reporting/{cascade_eval|path_eval}/<eval_run>/`:

- `metrics.json`
  - Per system:
    - `accuracy_at_gold_level`: the prediction's ancestor at the gold level is the gold code;
    - `accuracy_by_level`;
    - `exact_match_rate`;
    - `too_shallow_rate` and `too_deep_rate`;
    - `null_rate`.
  - Cascade runs: agreement and arbiter statistics, the oracle on disagreements, Path B recall@K, and Path A's first error level.
  - Path runs:
    - `recall_at_k`: whether a candidate path passes through the gold code;
    - `chosen_path_contains_gold`;
    - predicted and gold level shares;
    - confidence when correct and when wrong.
  - Both: backends, model calls, tokens, latency and error rate.
- `comparison.csv`: one row per query, for error review.

## Reading the numbers

- **Low `recall_at_k` / `path_b_recall_at_k`:** retrieval is the bottleneck, not the model. Raise `top_k`, try another `path_scoring`, or improve the embeddings.
- **`chosen_path_contains_gold` much higher than accuracy:** the model picks the right path but the wrong depth. Look at `too_shallow_rate` and `too_deep_rate`, then adjust the instructions.
- **`oracle_accuracy_on_disagreement` well above `arbiter_accuracy` (cascade):** the arbiter is the weak link.
- **High `error_rate`:** check `comparison.csv` and the logs for `invalid_*` or HTTP errors. For rate limits, lower `concurrency`.

## Tests

```bash
pytest tests/utils tests/pipelines/cascade_inference tests/pipelines/cascade_evaluation tests/pipelines/path_inference tests/pipelines/path_evaluation -m "not slow"
pytest tests/utils/test_laya_utils.py -m slow   # real checkpoint
```
