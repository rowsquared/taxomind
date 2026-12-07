"""Project pipelines."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from taxomind.pipelines.build_taxonomy import (
    pipeline as build_taxonomy_pipeline,
)
from taxomind.pipelines.inference import pipeline as inference_pipeline
from taxomind.pipelines.learning_pipes import pipeline as learning_pipeline
from taxomind.pipelines.error_analysis import (
    pipeline as error_analysis_pipeline,
)
from taxomind.pipelines.enrich_taxonomy import (
    pipeline as enrich_taxonomy_pipeline,
)
from taxomind.pipelines.cascade_inference import (
    pipeline as cascade_inference_pipeline,
)
from taxomind.pipelines.cascade_evaluation import (
    pipeline as cascade_evaluation_pipeline,
)
from taxomind.pipelines.gold_audit import pipeline as gold_audit_pipeline
from taxomind.pipelines.path_inference import (
    pipeline as path_inference_pipeline,
)
from taxomind.pipelines.path_evaluation import (
    pipeline as path_evaluation_pipeline,
)


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """

    build_taxonomy_pipe = build_taxonomy_pipeline.create_pipeline()
    inference_pipe = inference_pipeline.create_pipeline()
    inference_batch_pipe = inference_pipeline.create_batch_pipeline()
    error_analysis_pipe = error_analysis_pipeline.create_pipeline()
    learning_pipe = learning_pipeline.create_pipeline()
    enrich_taxonomy_pipe = enrich_taxonomy_pipeline.create_pipeline()
    enrich_contrastive_pipe = enrich_taxonomy_pipeline.create_contrastive_pipeline()
    cascade_inference_pipe = cascade_inference_pipeline.create_pipeline()
    cascade_evaluation_pipe = cascade_evaluation_pipeline.create_pipeline()
    path_inference_pipe = path_inference_pipeline.create_pipeline()
    path_evaluation_pipe = path_evaluation_pipeline.create_pipeline()

    pipelines = {
        "build_taxonomy": build_taxonomy_pipe,
        "inference": inference_pipe,
        "inference_batch": inference_batch_pipe,
        "error_analysis": error_analysis_pipe,
        "learning_pipe": learning_pipe,
        "enrich_taxonomy": enrich_taxonomy_pipe,
        "enrich_taxonomy_contrastive": enrich_contrastive_pipe,
        "gold_audit": gold_audit_pipeline.create_pipeline(),
        "cascade_inference": cascade_inference_pipe,
        "cascade_evaluation": cascade_evaluation_pipe,
        "path_inference": path_inference_pipe,
        "path_inference_api": path_inference_pipeline.create_api_pipeline(),
        "path_evaluation": path_evaluation_pipe,
    }

    return pipelines
