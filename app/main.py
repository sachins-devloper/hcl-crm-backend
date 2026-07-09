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

# FRONTEND_ORIGIN accepts a comma-separated list, so a deployed frontend and the
# local dev server can be allowed at once.
_allowed_origins = [o.strip().rstrip("/") for o in settings.frontend_origin.split(",") if o.strip()]
for _dev in ("http://localhost:5173", "http://127.0.0.1:5173"):
    if _dev not in _allowed_origins:
        _allowed_origins.append(_dev)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    # Vercel gives every preview deployment its own subdomain.
    allow_origin_regex=settings.frontend_origin_regex or None,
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
