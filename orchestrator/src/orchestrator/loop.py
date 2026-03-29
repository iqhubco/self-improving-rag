"""Orchestrator loop for self-improving RAG experiments.

Coordinates the full improvement cycle: parse corpus -> index -> evaluate ->
diagnose -> prescribe -> apply improvements, repeating until convergence
or max iterations reached.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orchestrator.database import SessionLocal
from orchestrator.evaluation.metrics import Metrics
from orchestrator.evaluation.runner import run_evaluation
from orchestrator.improvement.diagnoser import diagnose
from orchestrator.improvement.prescriber import apply_improvements, prescribe
from orchestrator.models import Experiment, Iteration, Metric

logger = logging.getLogger(__name__)

# Ensure index pipeline and agent packages are importable.
_REPO_ROOT = Path(__file__).resolve().parents[4]
for _sub in ("index/src", "agent/src"):
    _path = str(_REPO_ROOT / _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Convergence threshold: less than 2% improvement across all metrics.
_CONVERGENCE_THRESHOLD = 0.02
# Number of consecutive stale iterations required to declare convergence.
_CONVERGENCE_WINDOW = 2


def _is_converged(
    metrics_history: list[Metrics],
) -> bool:
    """Check if the last N iterations showed negligible improvement.

    Convergence is declared when the last ``_CONVERGENCE_WINDOW`` iterations
    each showed less than ``_CONVERGENCE_THRESHOLD`` absolute improvement
    across *all* metrics compared to their predecessor.

    Args:
        metrics_history: Ordered list of Metrics from each iteration.

    Returns:
        True if converged, False otherwise.
    """
    if len(metrics_history) < _CONVERGENCE_WINDOW + 1:
        return False

    # Check the last CONVERGENCE_WINDOW consecutive pairs.
    for i in range(len(metrics_history) - _CONVERGENCE_WINDOW, len(metrics_history)):
        prev = metrics_history[i - 1]
        curr = metrics_history[i]

        # For "higher is better" metrics, check if improvement < threshold.
        for field in (
            "recall_at_1",
            "recall_at_5",
            "faithfulness",
            "answer_relevance",
            "context_relevance",
        ):
            delta = getattr(curr, field) - getattr(prev, field)
            if delta >= _CONVERGENCE_THRESHOLD:
                return False

        # Hallucination: lower is better, so check if decrease > threshold.
        hall_delta = getattr(prev, "hallucination_rate") - getattr(
            curr, "hallucination_rate"
        )
        if hall_delta >= _CONVERGENCE_THRESHOLD:
            return False

    return True


def _build_history(
    iterations: list[Iteration],
) -> list[dict[str, Any]]:
    """Build iteration history dicts for the diagnoser/prescriber.

    Args:
        iterations: List of completed Iteration ORM objects.

    Returns:
        List of history entry dicts.
    """
    history: list[dict[str, Any]] = []
    for it in iterations:
        metric = it.metrics[0] if it.metrics else None
        metrics_dict: dict[str, float] = {}
        if metric:
            metrics_dict = {
                "hallucination_rate": metric.hallucination_rate or 0.0,
                "faithfulness": metric.faithfulness or 0.0,
                "recall_at_1": metric.recall_at_1 or 0.0,
                "recall_at_5": metric.recall_at_5 or 0.0,
                "answer_relevance": metric.answer_relevance or 0.0,
                "context_relevance": metric.context_relevance or 0.0,
            }
        plan_dict: dict[str, Any] = {}
        if it.improvement_plan:
            plan_dict = json.loads(it.improvement_plan)

        history.append(
            {
                "iteration_number": it.iteration_number,
                "metrics": metrics_dict,
                "improvement_plan": plan_dict,
            }
        )
    return history


def _update_status(experiment_id: str, status: str) -> None:
    """Update experiment status in the database.

    Args:
        experiment_id: Experiment UUID.
        status: New status string.
    """
    db = SessionLocal()
    try:
        exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if exp:
            exp.status = status
            db.commit()
    finally:
        db.close()


def _should_stop(stop_event: asyncio.Event | None) -> bool:
    """Check whether the stop signal has been set.

    Args:
        stop_event: The asyncio.Event for this experiment, or None.

    Returns:
        True if the experiment should stop.
    """
    if stop_event is not None and stop_event.is_set():
        return True
    return False


async def run_experiment(
    experiment_id: str,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run the full self-improving RAG experiment loop.

    Parses the corpus once, then iterates: index -> evaluate -> diagnose ->
    prescribe -> apply improvements.  Stops on convergence, max iterations,
    stop signal, or error.

    Args:
        experiment_id: UUID of the experiment to run.
        stop_event: Optional asyncio.Event checked each iteration for
            external cancellation.
    """
    from agent.config import AgentConfig  # type: ignore[import-not-found]
    from index_pipeline.config import (  # type: ignore[import-not-found]
        IndexPipelineConfig,
    )
    from index_pipeline.loader import (  # type: ignore[import-not-found]
        cleanup_old_indexes,
    )
    from index_pipeline.parser import (  # type: ignore[import-not-found]
        load_parsed,
        parse_corpus,
        save_parsed,
    )
    from index_pipeline.pipeline import run_pipeline  # type: ignore[import-not-found]

    db = SessionLocal()
    try:
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            logger.error("Experiment %s not found", experiment_id)
            return

        corpus_path = experiment.corpus_path or ""
        dataset_id = experiment.dataset_id or ""
        max_iterations: int = experiment.max_iterations
        experiment_name: str = experiment.name

        if not dataset_id:
            logger.error("Experiment %s has no Arize dataset ID", experiment_id)
            experiment.status = "error"
            db.commit()
            return

        # Mark experiment as running
        _update_status(experiment_id, "running")

        # --- Parse corpus (once) ---
        _update_status(experiment_id, "indexing")

        parsed_dir = Path(corpus_path).parent / "parsed"
        try:
            parsed_docs = load_parsed(str(parsed_dir))
            logger.info("Loaded cached parsed docs from %s", parsed_dir)
        except FileNotFoundError:
            logger.info("Parsing corpus from %s", corpus_path)
            parsed_docs = parse_corpus(corpus_path)
            save_parsed(parsed_docs, str(parsed_dir))
            logger.info("Saved %d parsed docs to %s", len(parsed_docs), parsed_dir)

        # --- Initialise configs ---
        index_config = IndexPipelineConfig()
        agent_config = AgentConfig()

        # Check for existing iterations (resume scenario).
        existing = (
            db.query(Iteration)
            .filter(Iteration.experiment_id == experiment_id)
            .order_by(Iteration.iteration_number)
            .all()
        )
        start_iteration = len(existing) + 1

        # If resuming, pick up configs from the last iteration.
        if existing:
            last = existing[-1]
            if last.index_pipeline_config:
                index_config = IndexPipelineConfig.from_dict(
                    json.loads(last.index_pipeline_config)
                )
            if last.agent_config:
                agent_config = AgentConfig.from_dict(json.loads(last.agent_config))

        # Collect metrics history for convergence detection.
        metrics_history: list[Metrics] = []
        for it in existing:
            m = it.metrics[0] if it.metrics else None
            if m:
                metrics_history.append(
                    Metrics(
                        hallucination_rate=m.hallucination_rate or 0.0,
                        faithfulness=m.faithfulness or 0.0,
                        recall_at_1=m.recall_at_1 or 0.0,
                        recall_at_5=m.recall_at_5 or 0.0,
                        answer_relevance=m.answer_relevance or 0.0,
                        context_relevance=m.context_relevance or 0.0,
                    )
                )

        # --- Main loop ---
        for iter_num in range(start_iteration, max_iterations + 1):
            if _should_stop(stop_event):
                logger.info("Stop signal received before iteration %d", iter_num)
                _update_status(experiment_id, "stopped")
                return

            logger.info(
                "=== Experiment %s — Iteration %d/%d ===",
                experiment_name,
                iter_num,
                max_iterations,
            )

            index_config_dict = index_config.to_dict()
            agent_config_dict = agent_config.to_dict()

            # -- Create iteration record --
            iteration = Iteration(
                experiment_id=experiment_id,
                iteration_number=iter_num,
                index_pipeline_config=json.dumps(index_config_dict),
                agent_config=json.dumps(agent_config_dict),
            )
            db.add(iteration)
            db.commit()
            db.refresh(iteration)

            # -- Phase 1: Index --
            _update_status(experiment_id, "indexing")
            index_name = f"{experiment_id}_iter_{iter_num}"
            alias_name = f"{experiment_id}_active"

            logger.info("Running index pipeline (index=%s)", index_name)
            await asyncio.to_thread(
                run_pipeline, parsed_docs, index_config, index_name, alias_name
            )

            if _should_stop(stop_event):
                logger.info("Stop signal received after indexing")
                _update_status(experiment_id, "stopped")
                return

            # -- Phase 2: Evaluate --
            _update_status(experiment_id, "evaluating")
            embedding_model = index_config_dict.get(
                "embedding_model", "text-embedding-3-small"
            )

            logger.info("Running evaluation (experiment=%s)", experiment_name)
            metrics, failures = await asyncio.to_thread(
                run_evaluation,
                agent_config_dict,
                alias_name,
                experiment_name,
                dataset_id,
                iter_num,
                embedding_model,
            )

            # -- Save metrics --
            metric_record = Metric(
                iteration_id=iteration.id,
                hallucination_rate=metrics.hallucination_rate,
                faithfulness=metrics.faithfulness,
                recall_at_1=metrics.recall_at_1,
                recall_at_5=metrics.recall_at_5,
                answer_relevance=metrics.answer_relevance,
                context_relevance=metrics.context_relevance,
                raw_results=json.dumps(metrics.to_dict()),
            )
            db.add(metric_record)
            iteration.completed_at = datetime.now(timezone.utc)
            db.commit()

            metrics_history.append(metrics)

            logger.info(
                "Iteration %d metrics: %s",
                iter_num,
                metrics.to_dict(),
            )

            # -- Cleanup old indexes --
            metrics_by_iter: dict[int, float] = {}
            all_iters_for_cleanup = (
                db.query(Iteration)
                .filter(Iteration.experiment_id == experiment_id)
                .order_by(Iteration.iteration_number)
                .all()
            )
            for it_cleanup in all_iters_for_cleanup:
                m_cleanup = it_cleanup.metrics[0] if it_cleanup.metrics else None
                if m_cleanup and m_cleanup.recall_at_5 is not None:
                    metrics_by_iter[it_cleanup.iteration_number] = m_cleanup.recall_at_5

            try:
                await asyncio.to_thread(
                    cleanup_old_indexes,
                    experiment_id,
                    metrics_by_iter,
                )
            except Exception:
                logger.exception("Index cleanup failed (non-fatal)")

            if _should_stop(stop_event):
                logger.info("Stop signal received after evaluation")
                _update_status(experiment_id, "stopped")
                return

            # -- Check convergence --
            if _is_converged(metrics_history):
                logger.info("Convergence detected after iteration %d", iter_num)
                _finish_experiment(db, experiment_id, "converged")
                return

            # -- Last iteration: no need to diagnose/prescribe --
            if iter_num >= max_iterations:
                logger.info("Max iterations (%d) reached", max_iterations)
                _finish_experiment(db, experiment_id, "max_iterations")
                return

            # -- Phase 3: Diagnose & Prescribe --
            _update_status(experiment_id, "improving")

            all_iterations = (
                db.query(Iteration)
                .filter(Iteration.experiment_id == experiment_id)
                .order_by(Iteration.iteration_number)
                .all()
            )
            history = _build_history(all_iterations)

            logger.info("Diagnosing failure modes...")
            diagnosis = await asyncio.to_thread(
                diagnose,
                index_config_dict,
                agent_config_dict,
                metrics,
                failures,
                history,
                iter_num,
            )
            logger.info(
                "Diagnosis: %s (confidence=%.2f)",
                diagnosis.failure_mode.value,
                diagnosis.confidence,
            )

            logger.info("Prescribing improvements...")
            plan = await asyncio.to_thread(
                prescribe,
                diagnosis,
                index_config_dict,
                agent_config_dict,
                history,
            )

            # Save improvement plan + diagnosis on the current iteration.
            plan_data = plan.to_dict()
            plan_data["diagnosis"] = diagnosis.evidence
            iteration.improvement_plan = json.dumps(plan_data)
            db.commit()

            # -- Apply improvements for next iteration --
            new_index_dict, new_agent_dict = apply_improvements(
                index_config_dict, agent_config_dict, plan
            )
            index_config = IndexPipelineConfig.from_dict(new_index_dict)
            agent_config = AgentConfig.from_dict(new_agent_dict)

            logger.info("Applied %d changes for next iteration", len(plan.changes))

        # Should not reach here, but just in case.
        _finish_experiment(db, experiment_id, "max_iterations")

    except Exception:
        logger.exception("Experiment %s failed", experiment_id)
        _update_status(experiment_id, "error")
    finally:
        db.close()


def _finish_experiment(db: Any, experiment_id: str, reason: str) -> None:
    """Mark an experiment as completed.

    Args:
        db: Active SQLAlchemy session.
        experiment_id: Experiment UUID.
        reason: Completion reason ('converged' or 'max_iterations').
    """
    exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if exp:
        exp.status = "completed"
        exp.completed_at = datetime.now(timezone.utc)
        db.commit()
    logger.info("Experiment %s completed: %s", experiment_id, reason)
