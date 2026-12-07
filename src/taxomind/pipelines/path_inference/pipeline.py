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


def _chooser_node() -> Pipeline:
    return pipeline(
        [
            node(
                func=load_path_chooser,
                inputs=["params:path_choice", "params:choice_backends"],
                outputs="path_chooser",
                name="load_path_chooser",
            ),
        ]
    )


def _choice_nodes() -> Pipeline:
    """Path choice with ``path_chooser`` as an input dataset."""
    return pipeline(
        [
            node(
                func=build_path_settings,
                inputs=["params:path_choice", "params:taxonomy_key", "params:taxonomy_profiles"],
                outputs="path_settings",
                name="build_path_settings",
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


def create_core_pipeline(**kwargs) -> Pipeline:
    """Path-choice nodes; expects the shared inference setup datasets."""
    return _chooser_node() + _choice_nodes()


def _setup() -> Pipeline:
    batch = inference_pipeline.create_batch_pipeline()
    return batch.only_nodes(*SHARED_SETUP_NODE_NAMES, QUERY_LOADER_NODE_NAME)


def create_pipeline(**kwargs) -> Pipeline:
    """Standalone: shared inference setup + query loading + path choice."""
    return _setup() + create_core_pipeline()


def create_api_pipeline(**kwargs) -> Pipeline:
    """For the API: like ``create_pipeline``, but the caller injects ``path_chooser``.

    The API builds the chooser itself (e.g. with the caller's own LLM key), so the
    key never goes through Kedro parameters.
    """
    return _setup() + _choice_nodes()
