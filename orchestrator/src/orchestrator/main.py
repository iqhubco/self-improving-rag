"""FastAPI application entry point."""

from fastapi import FastAPI

from orchestrator.database import engine
from orchestrator.models import Base

app = FastAPI(title="Self-Improving RAG Orchestrator", version="0.1.0")


@app.on_event("startup")
def on_startup() -> None:
    """Create database tables on startup."""
    Base.metadata.create_all(bind=engine)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}
