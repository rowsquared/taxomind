from taxomind.pipelines.path_evaluation import pipeline as path_eval_pipeline
from taxomind.pipelines.path_inference import pipeline as path_pipeline


def test_path_inference_pipeline_shape():
    pipe = path_pipeline.create_pipeline()
    free = {i for i in pipe.inputs() if not i.startswith("params:")}
    assert free == {"taxonomy_index"}
    assert "path_predictions_df" in pipe.outputs()
    assert {"params:path_choice", "params:choice_backends", "params:taxonomy_profiles"} <= pipe.inputs()


def test_path_evaluation_pipeline_shape():
    pipe = path_eval_pipeline.create_pipeline()
    free = {i for i in pipe.inputs() if not i.startswith("params:")}
    assert free == {"classifai_validation_data", "taxonomy_index"}
    assert {"path_eval_metrics", "path_eval_comparison"} <= pipe.outputs()
    producers = [n.name for n in pipe.nodes if "inference_queries_df" in n.outputs]
    assert producers == ["build_path_eval_queries"]


def test_registry_exposes_path_pipelines():
    from taxomind.pipeline_registry import register_pipelines

    assert {"path_inference", "path_evaluation"} <= set(register_pipelines())
