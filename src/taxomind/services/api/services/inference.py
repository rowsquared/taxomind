"""Service layer for running inference pipeline asynchronously."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, Dict

import pandas as pd

from taxomind.services.api import methods
from taxomind.services.api.base_service import BasePipelineService
from taxomind.services.api.models.inference import (
    InferenceMethod,
    InferenceResult,
    PredictionResult,
)
from taxomind.services.api.sessions import (
    ManagedSession,
    get_cascade_session,
    get_inference_session,
    get_path_choice_session,
)
from taxomind.utils.text_utils import build_text_variable

logger = logging.getLogger(__name__)


class InferencePipelineService(BasePipelineService):
    """Service for executing inference pipeline with job tracking."""

    def __init__(
        self,
        session: ManagedSession | None = None,
        path_session: ManagedSession | None = None,
        cascade_session: ManagedSession | None = None,
    ) -> None:
        super().__init__()
        self._session = session or get_inference_session()
        self._path_session = path_session
        self._cascade_session = cascade_session

    def _send_dramatiq(self, **kwargs) -> None:
        from taxomind.workers.tasks import run_inference

        run_inference.send(
            job_id=kwargs["job_id"],
            taxonomy_key=kwargs["taxonomy_key"],
            inference_data=kwargs["inference_data"],
            llm_api_key=kwargs.get("llm_api_key"),
        )

    def _run_method(
        self,
        method: InferenceMethod,
        taxonomy_key: str,
        query_texts: list[str],
        inference_data: Dict[str, Any],
        llm_api_key: str | None,
    ) -> Any:
        """Run the pipeline for ``method``; return its predictions DataFrame."""
        parameters = {"taxonomy_key": taxonomy_key, "inference_query_input": query_texts}
        if method == InferenceMethod.engine:
            result = self._session.run(parameters=parameters)
            key = "inference_predictions_df"
        elif method == InferenceMethod.laya_cascade:
            session = self._cascade_session or get_cascade_session()
            result = session.run(parameters=parameters)
            key = "cascade_predictions_df"
        else:
            if method == InferenceMethod.llm_path_choice:
                backend = methods.resolve_llm_backend(inference_data.get("llmBackend"))
                chooser = methods.build_llm_chooser(backend, llm_api_key)
            else:
                chooser = methods.laya_chooser()
            session = self._path_session or get_path_choice_session()
            result = session.run(inputs={"path_chooser": chooser}, parameters=parameters)
            key = "path_predictions_df"
        return result.get(key) if isinstance(result, dict) else result

    def run_pipeline(
        self,
        job_id: str,
        taxonomy_key: str,
        inference_data: Dict[str, Any],
        llm_api_key: str | None = None,
    ) -> None:
        """Execute the inference pipeline (called from BackgroundTasks).

        ``llm_api_key`` is the caller's LLM provider key (llm_path_choice only).
        It is passed to the LLM client and not stored.
        """
        try:
            method = InferenceMethod(inference_data.get("method") or InferenceMethod.engine)
            if self.is_job_canceled(job_id):
                logger.info("Job %s: skipping inference run (already canceled)", job_id)
                return

            self.job_store.update_job(
                job_id,
                status="running",
                progress=0.1,
                message="Starting inference pipeline",
                started_at=datetime.now(UTC),
            )

            sentences = inference_data.get("sentences") or []
            query_texts: list[str] = []
            query_id_to_sentence_id: dict[int, str] = {}
            sentence_texts: dict[str, str] = {}
            ordered_sentence_ids: list[str] = []

            for sentence in sentences:
                sentence_id = str(sentence.get("sentence_id") or "").strip()
                if not sentence_id:
                    continue
                ordered_sentence_ids.append(sentence_id)
                fields = sentence.get("fields") or {}
                if not isinstance(fields, dict):
                    fields = {}
                text = build_text_variable(fields)
                sentence_texts[sentence_id] = text
                if not text:
                    continue
                query_id = len(query_texts)
                query_texts.append(text)
                query_id_to_sentence_id[query_id] = sentence_id

            if not ordered_sentence_ids:
                raise ValueError("Inference payload missing sentences")

            if not query_texts:
                empty_result = InferenceResult(
                    taxonomyKey=taxonomy_key,
                    **_method_field(method),
                    results=[
                        PredictionResult(
                            sentence_id=sentence_id,
                            text=sentence_texts.get(sentence_id, ""),
                            predictions={},
                        )
                        for sentence_id in ordered_sentence_ids
                    ],
                )
                self.job_store.update_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message="Inference completed (no valid text to classify)",
                    completed_at=datetime.now(UTC),
                    result=empty_result.model_dump(exclude_unset=True),
                )
                return

            logger.info(
                "Job %s: Running %s inference for taxonomy '%s' (%d queries)",
                job_id,
                method.value,
                taxonomy_key,
                len(query_texts),
            )

            if self.is_job_canceled(job_id):
                logger.info("Job %s: cancellation received before classification run", job_id)
                return

            self.job_store.update_job(
                job_id,
                progress=0.3,
                message="Performing classification",
            )

            predictions_df = self._run_method(
                method, taxonomy_key, query_texts, inference_data, llm_api_key
            )

            self.job_store.update_job(
                job_id,
                progress=0.9,
                message="Finalizing inference results",
            )

            taxonomy_df = self._load_taxonomy_df(taxonomy_key)
            if method != InferenceMethod.engine:
                _raise_if_all_failed(predictions_df)

            inference_result = self._format_results(
                taxonomy_key=taxonomy_key,
                predictions_df=predictions_df,
                taxonomy_df=taxonomy_df,
                query_id_to_sentence_id=query_id_to_sentence_id,
                sentence_texts=sentence_texts,
                ordered_sentence_ids=ordered_sentence_ids,
                method=method,
            )

            if self.is_job_canceled(job_id):
                logger.info("Job %s: cancellation received after classification run", job_id)
                return

            logger.info(
                "Job %s: Inference completed for %d sentences",
                job_id,
                len(ordered_sentence_ids),
            )
            self.job_store.update_job(
                job_id,
                status="completed",
                progress=1.0,
                message="Inference completed successfully",
                completed_at=datetime.now(UTC),
                result=inference_result.model_dump(exclude_unset=True),
            )

        except Exception as e:
            if self.is_job_canceled(job_id):
                logger.info("Job %s: inference canceled during execution", job_id)
                return
            error_msg = str(e)
            logger.error(
                "Job %s: Inference pipeline failed with error: %s",
                job_id,
                error_msg,
            )
            self.job_store.update_job(
                job_id,
                status="failed",
                error=error_msg,
                message="Inference pipeline execution failed",
                failed_at=datetime.now(UTC),
            )

    def _load_taxonomy_df(self, taxonomy_key: str) -> pd.DataFrame:
        """Load the taxonomy index directly from disk.

        ``inference_taxonomy_df`` is an intermediate pipeline dataset (not a
        terminal output), so kedro-boot does not return it.  We read the
        Parquet file that the taxonomy build pipeline writes to instead.
        """
        path = (
            self.project_path
            / "data"
            / "03_primary"
            / "taxonomies"
            / "index"
            / f"{taxonomy_key}.parquet"
        )
        return pd.read_parquet(path)

    def _format_results(
        self,
        *,
        taxonomy_key: str,
        predictions_df: Any,
        taxonomy_df: Any,
        query_id_to_sentence_id: dict[int, str],
        sentence_texts: dict[str, str],
        ordered_sentence_ids: list[str],
        method: InferenceMethod = InferenceMethod.engine,
    ) -> InferenceResult:
        if predictions_df is None:
            raise ValueError("Missing inference_predictions_df from pipeline")
        if taxonomy_df is None:
            raise ValueError("Missing inference_taxonomy_df from pipeline")

        code_to_label = {
            row["code"]: row["label"] for _, row in taxonomy_df.iterrows()
        }
        code_to_level = {
            row["code"]: int(row["level"]) for _, row in taxonomy_df.iterrows()
        }
        ancestors = None
        if method != InferenceMethod.engine:
            from taxomind.pipelines.cascade_evaluation.nodes import _ancestors

            ancestors = _ancestors(taxonomy_df)

        def _coerce_json(value: Any) -> Any:
            if isinstance(value, str):
                value_str = value.strip()
                if value_str.startswith("[") or value_str.startswith("{"):
                    try:
                        return json.loads(value_str)
                    except Exception:
                        return value
            return value

        results_by_sentence: dict[str, PredictionResult] = {}

        for _, row in predictions_df.iterrows():
            query_id = row.get("query_id")
            try:
                query_id_int = int(query_id)
            except (TypeError, ValueError):
                continue
            sentence_id = query_id_to_sentence_id.get(query_id_int)
            if not sentence_id:
                continue

            text = sentence_texts.get(sentence_id, row.get("query") or "")
            path = _coerce_json(row.get("path")) or []
            if isinstance(path, list) and path and path[0] == "__root__":
                path = path[1:]

            predictions: dict[int, str] = {}
            predicted_code = _clean_code(row.get("predicted_code"))
            if ancestors is not None:
                # Path choice and cascade: the predicted code and all its ancestors.
                for level, code in sorted((ancestors.get(predicted_code) or {}).items()):
                    predictions[int(level)] = code_to_label.get(code, str(code))
            elif isinstance(path, list) and path:
                for idx, code in enumerate(path, start=1):
                    level = code_to_level.get(code, idx)
                    label = code_to_label.get(code, str(code))
                    predictions[int(level)] = label
            else:
                predicted_code = str(row.get("predicted_code") or "").strip()
                if predicted_code and predicted_code != "__root__":
                    level = (
                        row.get("predicted_level")
                        or code_to_level.get(predicted_code)
                        or 1
                    )
                    label = code_to_label.get(
                        predicted_code,
                        row.get("predicted_label") or predicted_code,
                    )
                    predictions[int(level)] = label

            results_by_sentence[sentence_id] = PredictionResult(
                sentence_id=sentence_id,
                text=text,
                predictions=predictions,
                # The engine's results keep exactly the fields they had before.
                **({} if ancestors is None else {
                    "code": predicted_code,
                    "confidence": _float_or_none(row.get("score")),
                    "error": _clean_code(row.get("error")),
                }),
            )

        results: list[PredictionResult] = []
        for sentence_id in ordered_sentence_ids:
            result = results_by_sentence.get(sentence_id)
            if result is None:
                result = PredictionResult(
                    sentence_id=sentence_id,
                    text=sentence_texts.get(sentence_id, ""),
                    predictions={},
                )
            results.append(result)

        return InferenceResult(taxonomyKey=taxonomy_key, results=results, **_method_field(method))


def _method_field(method: InferenceMethod) -> Dict[str, Any]:
    """``method`` is reported for the new methods only; engine results are unchanged."""
    return {} if method == InferenceMethod.engine else {"method": method.value}


def _clean_code(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text if text and text != "__root__" else None


def _float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(out) else out


def _raise_if_all_failed(predictions_df: Any) -> None:
    """Fail the job when no sentence got a prediction because every model call failed
    (e.g. a rejected LLM key), instead of returning a result full of errors."""
    if predictions_df is None or len(predictions_df) == 0 or "error" not in predictions_df.columns:
        return
    errors = predictions_df["error"].dropna()
    if len(errors) == len(predictions_df):
        raise RuntimeError(f"All model calls failed: {str(errors.iloc[0])[:300]}")


_service_instance: InferencePipelineService | None = None


def get_inference_service() -> InferencePipelineService:
    """Get or create singleton InferencePipelineService instance."""
    global _service_instance
    if _service_instance is None:
        _service_instance = InferencePipelineService()
    return _service_instance
