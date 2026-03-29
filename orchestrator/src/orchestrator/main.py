"""FastAPI application entry point."""

import asyncio
import csv
import io
import json
import logging
import uuid
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

# Load .env files: orchestrator's own, then agent's (for OpenSearch/OpenAI keys).
_ORCHESTRATOR_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _ORCHESTRATOR_DIR.parent
load_dotenv(_ORCHESTRATOR_DIR / ".env", override=False)
load_dotenv(_REPO_ROOT / "agent" / ".env", override=False)

from fastapi import (  # noqa: E402
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from orchestrator.database import DB_DIR, engine, get_db  # noqa: E402
from orchestrator.evaluation.dataset import upload_qa_dataset  # noqa: E402
from orchestrator.loop import run_experiment  # noqa: E402
from orchestrator.models import Base, Experiment, Iteration  # noqa: E402
from orchestrator.schemas import (  # noqa: E402
    ConfigChangeResponse,
    ExperimentResponse,
    IterationResponse,
    MetricsResponse,
)

logger = logging.getLogger(__name__)

# Registry of stop events keyed by experiment ID.
# When an event is set, the background loop for that experiment should halt.
stop_events: dict[str, asyncio.Event] = {}

app = FastAPI(title="Self-Improving RAG Orchestrator", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    """Create database tables on startup."""
    Base.metadata.create_all(bind=engine)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/experiments")
async def create_experiment(
    background_tasks: BackgroundTasks,
    db: Annotated[Session, Depends(get_db)],
    name: Annotated[str, Form()],
    domain_hint: Annotated[str, Form()] = "general",
    max_iterations: Annotated[int, Form()] = 10,
    corpus_files: list[UploadFile] = File(...),  # noqa: B006
    qa_pairs_file: UploadFile = File(...),
) -> dict[str, str]:
    """Create a new experiment with uploaded corpus and Q&A files."""
    experiment_id = str(uuid.uuid4())

    # Create data directory for this experiment
    experiment_dir = DB_DIR / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = experiment_dir / "corpus"
    corpus_dir.mkdir(exist_ok=True)

    # Save corpus files
    for f in corpus_files:
        if f.filename:
            dest = corpus_dir / f.filename
            content = await f.read()
            dest.write_bytes(content)

    # Read and parse Q&A CSV
    qa_content = await qa_pairs_file.read()
    qa_text = qa_content.decode("utf-8")
    reader = csv.DictReader(io.StringIO(qa_text))
    qa_pairs_list: list[dict[str, str]] = list(reader)

    # Save Q&A CSV file
    if qa_pairs_file.filename:
        qa_dest = experiment_dir / qa_pairs_file.filename
        qa_dest.write_bytes(qa_content)

    # Upload Q&A pairs as Arize dataset
    dataset_id: str | None = None
    try:
        dataset_id = upload_qa_dataset(qa_pairs_list, name)
    except Exception:
        logger.warning(
            "Failed to upload Arize dataset for experiment '%s'", name, exc_info=True
        )

    # Create experiment record
    experiment = Experiment(
        id=experiment_id,
        name=name,
        status="pending",
        domain_hint=domain_hint,
        corpus_path=str(corpus_dir),
        max_iterations=max_iterations,
        qa_pairs=json.dumps(qa_pairs_list),
        dataset_id=dataset_id,
    )
    db.add(experiment)
    db.commit()

    # Create a stop event and start the background loop
    event = asyncio.Event()
    stop_events[experiment_id] = event
    background_tasks.add_task(run_experiment, experiment_id, event)

    return {"id": experiment_id, "status": "pending"}


def _format_duration(iteration: Iteration) -> str:
    """Compute human-readable duration from started_at and completed_at."""
    if iteration.completed_at and iteration.started_at:
        delta = iteration.completed_at - iteration.started_at
        total_seconds = int(delta.total_seconds())
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes}m {seconds:02d}s"
    return "—"


def _build_config_diff(
    current_config: dict[str, object],
    previous_config: dict[str, object],
) -> list[ConfigChangeResponse]:
    """Compute config changes between two iterations."""
    changes: list[ConfigChangeResponse] = []
    for key in current_config:
        cur_val = current_config.get(key)
        prev_val = previous_config.get(key)
        if cur_val != prev_val:
            changes.append(
                ConfigChangeResponse.model_validate(
                    {
                        "parameter": key,
                        "oldValue": str(prev_val) if prev_val is not None else "",
                        "newValue": str(cur_val) if cur_val is not None else "",
                    }
                )
            )
    return changes


def _iteration_to_response(
    iteration: Iteration,
    previous: Iteration | None,
) -> IterationResponse:
    """Convert an Iteration ORM model to a response schema."""
    index_config: dict[str, object] = (
        json.loads(iteration.index_pipeline_config)
        if iteration.index_pipeline_config
        else {}
    )
    agent_config: dict[str, object] = (
        json.loads(iteration.agent_config) if iteration.agent_config else {}
    )
    improvement_plan: dict[str, object] = (
        json.loads(iteration.improvement_plan) if iteration.improvement_plan else {}
    )

    # Metrics from the first (and typically only) Metric record
    metric = iteration.metrics[0] if iteration.metrics else None
    metrics_resp = MetricsResponse.model_validate(
        {
            "hallucinationRate": metric.hallucination_rate or 0.0 if metric else 0.0,
            "faithfulness": metric.faithfulness or 0.0 if metric else 0.0,
            "recallAt1": metric.recall_at_1 or 0.0 if metric else 0.0,
            "recallAt5": metric.recall_at_5 or 0.0 if metric else 0.0,
            "answerRelevance": metric.answer_relevance or 0.0 if metric else 0.0,
            "contextRelevance": metric.context_relevance or 0.0 if metric else 0.0,
        }
    )

    # Config diff against previous iteration
    prev_index: dict[str, object] = {}
    prev_agent: dict[str, object] = {}
    if previous:
        prev_index = (
            json.loads(previous.index_pipeline_config)
            if previous.index_pipeline_config
            else {}
        )
        prev_agent = json.loads(previous.agent_config) if previous.agent_config else {}
    config_diff = _build_config_diff(index_config, prev_index) + _build_config_diff(
        agent_config, prev_agent
    )

    summary = str(improvement_plan.get("summary", ""))
    if not summary and iteration.iteration_number == 1:
        summary = "Baseline run with default configuration"
    elif not summary:
        summary = f"Iteration {iteration.iteration_number}"

    diagnosis = improvement_plan.get("diagnosis")

    return IterationResponse.model_validate(
        {
            "number": iteration.iteration_number,
            "summary": summary,
            "diagnosis": str(diagnosis) if diagnosis else None,
            "configDiff": [cd.model_dump(by_alias=True) for cd in config_diff],
            "metrics": metrics_resp.model_dump(by_alias=True),
            "duration": _format_duration(iteration),
            "indexPipelineConfig": index_config,
            "agentConfig": agent_config,
        }
    )


def _experiment_to_response(experiment: Experiment) -> ExperimentResponse:
    """Convert an Experiment ORM model to a response schema."""
    # Sort iterations by number
    sorted_iterations = sorted(experiment.iterations, key=lambda i: i.iteration_number)

    iteration_responses: list[IterationResponse] = []
    for idx, iteration in enumerate(sorted_iterations):
        previous = sorted_iterations[idx - 1] if idx > 0 else None
        iteration_responses.append(_iteration_to_response(iteration, previous))

    current_iter = sorted_iterations[-1].iteration_number if sorted_iterations else 0

    # Map DB status to dashboard status format
    status_map: dict[str, str] = {
        "pending": "Indexing",
        "running": "Evaluating",
        "indexing": "Indexing",
        "evaluating": "Evaluating",
        "improving": "Improving",
        "completed": "Complete",
        "stopped": "Stopped",
        "error": "Stopped",
    }
    display_status = status_map.get(experiment.status, experiment.status)

    return ExperimentResponse.model_validate(
        {
            "id": experiment.id,
            "name": experiment.name,
            "domain": experiment.domain_hint,
            "status": display_status,
            "currentIteration": current_iter,
            "iterations": [ir.model_dump(by_alias=True) for ir in iteration_responses],
            "createdAt": experiment.created_at.isoformat()
            if experiment.created_at
            else "",
            "completedAt": (
                experiment.completed_at.isoformat() if experiment.completed_at else None
            ),
        }
    )


@app.get("/experiments")
def list_experiments(
    db: Annotated[Session, Depends(get_db)],
) -> list[ExperimentResponse]:
    """Return all experiments with iterations and metrics."""
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    return [_experiment_to_response(exp) for exp in experiments]


@app.get("/experiments/{experiment_id}")
def get_experiment(
    experiment_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> ExperimentResponse:
    """Return a single experiment with full iteration and metric details."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return _experiment_to_response(experiment)


_STOPPABLE_STATUSES = {"pending", "running", "indexing", "evaluating", "improving"}
_RESUMABLE_STATUSES = {"stopped"}


@app.post("/experiments/{experiment_id}/stop")
def stop_experiment(
    experiment_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, str]:
    """Stop a running experiment."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment.status not in _STOPPABLE_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Experiment cannot be stopped in '{experiment.status}' state",
        )

    # Signal the background loop to halt
    event = stop_events.get(experiment_id)
    if event:
        event.set()

    experiment.status = "stopped"
    db.commit()
    return {"id": experiment_id, "status": "stopped"}


@app.post("/experiments/{experiment_id}/resume")
def resume_experiment(
    experiment_id: str,
    background_tasks: BackgroundTasks,
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, str]:
    """Resume a stopped experiment."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment.status not in _RESUMABLE_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Experiment cannot be resumed in '{experiment.status}' state",
        )

    # Reset the stop event and restart the background loop
    event = asyncio.Event()
    stop_events[experiment_id] = event
    background_tasks.add_task(run_experiment, experiment_id, event)

    experiment.status = "running"
    db.commit()
    return {"id": experiment_id, "status": "running"}
