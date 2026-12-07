"""
Gold audit pipeline: blind LLM review of the evaluation set's gold labels.

Rebuilds the same eval queries as ``path_evaluation`` (``llm_eval`` sample/seed),
reads a path_eval run's comparison.csv for the predictions, and writes
data/08_reporting/gold_audit/<eval_run>/{audit.csv,summary.json}.

Usage:
    kedro run --pipeline=gold_audit --params="taxonomy_key=ISCO,eval_run=audit_haiku_rich,gold_audit.predictions_run=haiku_rich"
"""

from kedro.pipeline import Pipeline, node, pipeline

from taxomind.pipelines.cascade_evaluation.nodes import build_eval_queries
from taxomind.pipelines.error_analysis import pipeline as error_analysis_pipeline

from .nodes import audit_gold_labels


def create_pipeline(**kwargs) -> Pipeline:
    gold = error_analysis_pipeline.create_pipeline().only_nodes("load_classifai_validation_targets")
    audit = pipeline(
        [
            node(
                func=build_eval_queries,
                inputs=["error_analysis_classifai_targets", "params:taxonomy_key", "params:llm_eval"],
                outputs=["gold_audit_queries", "gold_audit_gold"],
                name="build_gold_audit_queries",
            ),
            node(
                func=audit_gold_labels,
                inputs=[
                    "gold_audit_queries",
                    "gold_audit_gold",
                    "taxonomy_index",
                    "params:taxonomy_key",
                    "params:gold_audit",
                    "params:choice_backends",
                    "params:taxonomy_profiles",
                ],
                outputs=["gold_audit_rows", "gold_audit_summary"],
                name="audit_gold_labels",
            ),
        ]
    )
    return gold + audit
