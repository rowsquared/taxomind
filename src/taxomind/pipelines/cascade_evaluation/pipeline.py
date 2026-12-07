"""
Cascade evaluation pipeline.

Composes: gold targets (error_analysis) -> eval queries -> current
inference_batch engine + Laya cascade (shared setup, same queries) -> metrics.

Usage:
    kedro run --pipeline=cascade_evaluation --params="taxonomy_key=ISCO"
    kedro run --pipeline=cascade_evaluation \
        --params="taxonomy_key=ISCO,eval_run=haiku_cascade,cascade.steps.topdown=haiku,cascade.steps.bottomup=haiku,cascade.steps.arbiter=haiku"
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
                    "params:llm_eval",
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
                    "params:cascade",
                    "params:choice_backends",
                    "params:eval_run",
                ],
                outputs=["cascade_eval_metrics", "cascade_eval_comparison"],
                name="compute_cascade_metrics",
            )
        ]
    )
    return gold + prep + current_engine + cascade_pipeline.create_core_pipeline() + metrics
