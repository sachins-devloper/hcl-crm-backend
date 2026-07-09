"""SQLAlchemy engine + session factory.

Supports Postgres / MySQL / SQLite via the DATABASE_URL setting.
"""
import ssl
from urllib.parse import parse_qs, urlsplit, urlunsplit

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

# libpq query params that pg8000 doesn't understand — they're stripped from the
# URL and re-expressed as an ssl_context in connect_args (see _ssl_args).
_LIBPQ_SSL_PARAMS = ("sslmode", "channel_binding", "sslrootcert")


def _normalize_url(url: str) -> str:
    """Attach a pure-Python driver so a bare postgresql:// / mysql:// URL
    (as a user would naturally write in .env) works without a C compiler."""
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+pg8000://", 1)
    if url.startswith("mysql://"):
        return url.replace("mysql://", "mysql+pymysql://", 1)
    return url


def _strip_libpq_ssl_params(url: str) -> str:
    """Drop sslmode=/channel_binding= from the query string.

    Managed Postgres providers (Neon, Supabase, RDS) hand you a URL with these
    libpq-style params. psycopg2 accepts them; pg8000 rejects them as unknown
    connection options, so they must move into connect_args instead.
    """
    parts = urlsplit(url)
    if not parts.query:
        return url
    kept = [
        f"{k}={v}"
        for k, values in parse_qs(parts.query, keep_blank_values=True).items()
        if k not in _LIBPQ_SSL_PARAMS
        for v in values
    ]
    return urlunsplit(parts._replace(query="&".join(kept)))


def _ssl_args(raw_url: str, normalized_url: str) -> dict:
    """Build pg8000's ssl_context if the original URL asked for TLS."""
    if not normalized_url.startswith("postgresql+pg8000://"):
        return {}
    query = parse_qs(urlsplit(raw_url).query)
    sslmode = (query.get("sslmode") or [""])[0]
    if sslmode in ("", "disable", "allow", "prefer"):
        return {}
    return {"ssl_context": ssl.create_default_context()}


_RAW_URL = settings.database_url
DATABASE_URL = _strip_libpq_ssl_params(_normalize_url(_RAW_URL))

# SQLite needs a special flag when used across threads (FastAPI workers).
connect_args = (
    {"check_same_thread": False}
    if DATABASE_URL.startswith("sqlite")
    else _ssl_args(_RAW_URL, DATABASE_URL)
)

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
