"""
Hybrid cascade inference pipeline (local Laya and/or prompted LLM backends).

Reuses the setup nodes of ``inference_batch`` under the same dataset names,
so composing both engines (see ``cascade_evaluation``) runs setup once.

Usage:
    kedro run --pipeline=cascade_inference \
        --params="inference_query_input='I repair cars'"

    # use the LLM backend for the arbiter only
    kedro run --pipeline=cascade_inference \
        --params="inference_query_input='I repair cars',cascade.steps.arbiter=haiku"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.inference import pipeline as inference_pipeline

from .nodes import (
    arbitrate,
    format_cascade_predictions,
    build_cascade_settings,
    load_choosers,
    retrieve_and_choose,
    route_topdown,
)

SHARED_SETUP_NODE_NAMES = [
    "load_inference_embedding_model_batch",
    "load_taxonomy_index_batch",
    "load_taxonomy_graph_batch",
    "build_retrieval_index_batch",
    "embed_queries_batch",
]
QUERY_LOADER_NODE_NAME = "load_queries_batch"

CHOOSER_DATASETS = [
    "cascade_chooser_topdown",
    "cascade_chooser_bottomup",
    "cascade_chooser_arbiter",
]


def _path_inputs(chooser: str) -> list:
    return [
        "inference_queries_embedded_df",
        "inference_taxonomy_df",
        "inference_taxonomy_graph",
        "inference_retrieval_index",
        chooser,
        "cascade_settings",
    ]


def create_core_pipeline(**kwargs) -> Pipeline:
    """Cascade-only nodes; expects the shared inference setup datasets."""
    return pipeline(
        [
            node(
                func=build_cascade_settings,
                inputs=["params:cascade", "params:taxonomy_key", "params:taxonomy_profiles"],
                outputs="cascade_settings",
                name="build_cascade_settings",
            ),
            node(
                func=load_choosers,
                inputs=["params:cascade", "params:choice_backends"],
                outputs=CHOOSER_DATASETS,
                name="load_choosers",
            ),
            node(
                func=route_topdown,
                inputs=_path_inputs("cascade_chooser_topdown"),
                outputs="cascade_path_a_df",
                name="route_topdown",
            ),
            node(
                func=retrieve_and_choose,
                inputs=_path_inputs("cascade_chooser_bottomup"),
                outputs="cascade_path_b_df",
                name="retrieve_and_choose",
            ),
            node(
                func=arbitrate,
                inputs=[
                    "cascade_path_a_df",
                    "cascade_path_b_df",
                    "inference_queries_df",
                    "inference_taxonomy_df",
                    "cascade_chooser_arbiter",
                    "cascade_settings",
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
