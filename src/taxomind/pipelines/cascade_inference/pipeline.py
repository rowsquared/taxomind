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
                    "params:cascade.head_max_len",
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
