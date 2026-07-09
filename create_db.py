"""Create the target Postgres database if it doesn't exist yet.

Reads DATABASE_URL from the environment/.env, connects to the server's default
'postgres' maintenance database, and issues CREATE DATABASE for the target.

Usage:  python create_db.py
(No-op for SQLite / MySQL — SQLite needs no creation; for MySQL create the schema
via your MySQL client.)
"""
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.database import DATABASE_URL


def main() -> None:
    url = make_url(DATABASE_URL)
    if not url.drivername.startswith("postgresql"):
        print(f"Not a Postgres URL ({url.drivername}); nothing to do.")
        return

    target_db = url.database
    if not target_db:
        raise SystemExit("DATABASE_URL has no database name (nothing after the last '/').")

    # Connect to the always-present 'postgres' maintenance DB.
    admin_url = url.set(database="postgres")
    engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"),
            {"name": target_db},
        ).scalar()
        if exists:
            print(f'Database "{target_db}" already exists.')
            return
        # Quote the identifier (handles hyphens like "aivoa-task").
        conn.execute(text(f'CREATE DATABASE "{target_db}"'))
        print(f'Created database "{target_db}".')


if __name__ == "__main__":
    main()
