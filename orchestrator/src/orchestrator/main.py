"""FastAPI application entry point."""

import csv
import io
import json
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from orchestrator.database import DB_DIR, engine, get_db
from orchestrator.models import Base, Experiment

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

    # Create experiment record
    experiment = Experiment(
        id=experiment_id,
        name=name,
        status="pending",
        domain_hint=domain_hint,
        corpus_path=str(corpus_dir),
        max_iterations=max_iterations,
        qa_pairs=json.dumps(qa_pairs_list),
    )
    db.add(experiment)
    db.commit()

    return {"id": experiment_id, "status": "pending"}
