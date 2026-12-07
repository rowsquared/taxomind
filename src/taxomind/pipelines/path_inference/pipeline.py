"""
LLM path-choice inference pipeline.

Reuses the setup nodes of ``inference_batch`` under the same dataset names, so
it composes with the current engine in ``path_evaluation``.

Usage:
    kedro run --pipeline=path_inference \
        --params="taxonomy_key=ISCO,inference_query_input='I repair cars'"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.cascade_inference.pipeline import (
    QUERY_LOADER_NODE_NAME,
    SHARED_SETUP_NODE_NAMES,
)
from taxomind.pipelines.inference import pipeline as inference_pipeline

from .nodes import build_path_settings, choose_paths, format_path_predictions, load_path_chooser


def create_core_pipeline(**kwargs) -> Pipeline:
    """Path-choice nodes; expects the shared inference setup datasets."""
    return pipeline(
        [
            node(
                func=build_path_settings,
                inputs=["params:path_choice", "params:taxonomy_key", "params:taxonomy_profiles"],
                outputs="path_settings",
                name="build_path_settings",
            ),
            node(
                func=load_path_chooser,
                inputs=["params:path_choice", "params:choice_backends"],
                outputs="path_chooser",
                name="load_path_chooser",
            ),
            node(
                func=choose_paths,
                inputs=[
                    "inference_queries_embedded_df",
                    "inference_taxonomy_df",
                    "inference_taxonomy_graph",
                    "inference_retrieval_index",
                    "path_chooser",
                    "path_settings",
                ],
                outputs="path_choice_df",
                name="choose_paths",
            ),
            node(
                func=format_path_predictions,
                inputs=["path_choice_df", "inference_queries_df", "inference_taxonomy_df"],
                outputs="path_predictions_df",
                name="format_path_predictions",
            ),
        ]
    )


def create_pipeline(**kwargs) -> Pipeline:
    """Standalone: shared inference setup + query loading + path choice."""
    batch = inference_pipeline.create_batch_pipeline()
    setup = batch.only_nodes(*SHARED_SETUP_NODE_NAMES, QUERY_LOADER_NODE_NAME)
    return setup + create_core_pipeline()
