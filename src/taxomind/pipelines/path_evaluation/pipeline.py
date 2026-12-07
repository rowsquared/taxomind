"""
Path-choice evaluation pipeline.

Composes: gold targets (error_analysis) -> eval queries (labeled fields) ->
current inference_batch engine + LLM path choice (shared setup, same queries)
-> metrics.

Usage:
    kedro run --pipeline=path_evaluation --params="taxonomy_key=ISCO,eval_run=haiku_paths"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.cascade_evaluation.nodes import build_eval_queries
from taxomind.pipelines.cascade_inference.pipeline import QUERY_LOADER_NODE_NAME
from taxomind.pipelines.error_analysis import pipeline as error_analysis_pipeline
from taxomind.pipelines.inference import pipeline as inference_pipeline
from taxomind.pipelines.path_inference import pipeline as path_pipeline

from .nodes import compute_path_metrics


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
                outputs=["inference_queries_df", "path_eval_gold"],
                name="build_path_eval_queries",
            )
        ]
    )
    batch = inference_pipeline.create_batch_pipeline()
    current_engine = Pipeline([n for n in batch.nodes if n.name != QUERY_LOADER_NODE_NAME])
    metrics = pipeline(
        [
            node(
                func=compute_path_metrics,
                inputs=[
                    "path_eval_gold",
                    "inference_predictions_df",
                    "path_predictions_df",
                    "inference_taxonomy_df",
                    "params:path_choice",
                    "params:choice_backends",
                    "params:eval_run",
                ],
                outputs=["path_eval_metrics", "path_eval_comparison"],
                name="compute_path_metrics",
            )
        ]
    )
    return gold + prep + current_engine + path_pipeline.create_core_pipeline() + metrics
