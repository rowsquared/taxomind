from taxomind.pipelines.cascade_evaluation import pipeline as eval_pipeline
from taxomind.pipelines.cascade_inference import pipeline as cascade_pipeline


def test_eval_pipeline_composes_both_engines_with_shared_queries():
    pipe = eval_pipeline.create_pipeline()
    names = {n.name for n in pipe.nodes}
    assert cascade_pipeline.QUERY_LOADER_NODE_NAME not in names
    assert {"load_classifai_validation_targets", "build_eval_queries",
            "format_predictions_batch_node", "format_cascade_predictions",
            "compute_cascade_metrics"} <= names
    producers = [n for n in pipe.nodes if "inference_queries_df" in n.outputs]
    assert [n.name for n in producers] == ["build_eval_queries"]


def test_eval_pipeline_free_inputs_and_outputs():
    pipe = eval_pipeline.create_pipeline()
    free = {i for i in pipe.inputs() if not i.startswith("params:")}
    assert free == {"classifai_validation_data", "taxonomy_index"}
    assert "params:inference_query_input" not in pipe.inputs()
    assert {"cascade_eval_metrics", "cascade_eval_comparison"} <= pipe.outputs()


def test_registry_exposes_cascade_evaluation():
    from taxomind.pipeline_registry import register_pipelines

    assert "cascade_evaluation" in register_pipelines()
