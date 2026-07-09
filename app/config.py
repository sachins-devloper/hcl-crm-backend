"""Application configuration loaded from environment / .env file."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Groq / LLM (PRIMARY — mandated by the assignment)
    # NOTE: the assignment mandates gemma2-9b-it, but Groq has since
    # DECOMMISSIONED that model. We default to the assignment-sanctioned
    # alternative (llama-3.3-70b-versatile), overridable via .env.
    groq_api_key: str = ""
    agent_model: str = "llama-3.3-70b-versatile"
    extraction_model: str = "llama-3.3-70b-versatile"

    # OpenAI (OPTIONAL FALLBACK) — used automatically only if a Groq call fails.
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Database
    database_url: str = "sqlite:///./crm.db"

    # CORS. frontend_origin accepts a comma-separated list of exact origins.
    # frontend_origin_regex additionally allows origins by pattern — useful for
    # Vercel preview deployments, e.g. https://.*\.vercel\.app
    frontend_origin: str = "http://localhost:5173"
    frontend_origin_regex: str = ""


settings = Settings()
