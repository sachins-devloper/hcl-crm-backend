"""FastAPI application entrypoint for the AI-First CRM — HCP module."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import Base, engine
from .routers import chat, interactions
from .seed import seed

app = FastAPI(
    title="AI-First CRM — HCP Module",
    description="Log Interaction screen powered by a LangGraph agent + Groq LLM.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(interactions.router)


@app.on_event("startup")
def on_startup() -> None:
    # Create tables and seed sample HCPs on first boot.
    Base.metadata.create_all(bind=engine)
    seed()


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "agent_model": settings.agent_model,
        "extraction_model": settings.extraction_model,
        "groq_configured": bool(settings.groq_api_key),
    }
