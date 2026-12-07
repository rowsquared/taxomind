from taxomind.pipelines.cascade_inference import pipeline as cascade_pipeline


def _free_data_inputs(pipe):
    return {i for i in pipe.inputs() if not i.startswith("params:")}


def test_core_pipeline_nodes_and_outputs():
    core = cascade_pipeline.create_core_pipeline()
    assert {n.name for n in core.nodes} == {
        "build_cascade_settings",
        "load_choosers",
        "route_topdown",
        "retrieve_and_choose",
        "arbitrate",
        "format_cascade_predictions",
    }
    assert "cascade_predictions_df" in core.outputs()


def test_full_pipeline_reuses_inference_setup_and_needs_only_taxonomy_index():
    pipe = cascade_pipeline.create_pipeline()
    names = {n.name for n in pipe.nodes}
    assert set(cascade_pipeline.SHARED_SETUP_NODE_NAMES) <= names
    assert cascade_pipeline.QUERY_LOADER_NODE_NAME in names
    assert _free_data_inputs(pipe) == {"taxonomy_index"}
    assert "params:inference_query_input" in pipe.inputs()
    assert "params:cascade" in pipe.inputs()


def test_each_step_gets_its_own_chooser_dataset():
    core = cascade_pipeline.create_core_pipeline()
    by_name = {n.name: n for n in core.nodes}
    assert by_name["load_choosers"].outputs == cascade_pipeline.CHOOSER_DATASETS
    assert "cascade_chooser_topdown" in by_name["route_topdown"].inputs
    assert "cascade_chooser_bottomup" in by_name["retrieve_and_choose"].inputs
    assert "cascade_chooser_arbiter" in by_name["arbitrate"].inputs


def test_registry_exposes_cascade_inference():
    from taxomind.pipeline_registry import register_pipelines

    assert "cascade_inference" in register_pipelines()
