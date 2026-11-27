"""SQLite initialisation and SQLAlchemy sessions.

The engine is created lazily so tests can override FLATHUNT_DATABASE_URL
before the first connection. SQLite runs with foreign_keys and WAL enabled.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


@event.listens_for(Engine, "connect")
def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    if not isinstance(dbapi_connection, sqlite3.Connection):
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
    finally:
        cursor.close()


def _create_engine() -> Engine:
    url = get_settings().database_url
    kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}

    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url or url in ("sqlite://", "sqlite+pysqlite://"):
            # One shared in-memory connection for the whole app; otherwise
            # every session would see an empty database.
            kwargs["poolclass"] = StaticPool

    return create_engine(url, **kwargs)


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = _create_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
    return _session_factory


def _add_missing_columns(engine: Engine) -> list[str]:
    """Add new nullable columns to tables that already exist (SQLite only).

    create_all() never changes an existing table, so a flathunt.db created by
    an earlier stage would miss columns added later. Only nullable columns are
    added, which SQLite supports with a plain ALTER TABLE ADD COLUMN.
    """
    if engine.dialect.name != "sqlite":
        return []
    added: list[str] = []
    with engine.begin() as connection:
        for table in Base.metadata.sorted_tables:
            rows = connection.exec_driver_sql(f'PRAGMA table_info("{table.name}")').fetchall()
            existing = {row[1] for row in rows}
            if not existing:
                continue
            for column in table.columns:
                if column.name in existing or not column.nullable:
                    continue
                ddl_type = column.type.compile(dialect=engine.dialect)
                connection.exec_driver_sql(
                    f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {ddl_type}'
                )
                added.append(f"{table.name}.{column.name}")
    return added


def init_db() -> None:
    """Create tables and add columns introduced by later stages.

    create_all plus a tiny additive migration is enough for a hackathon;
    nothing is ever dropped or rewritten.
    """
    from backend import models  # noqa: F401  (registers models in metadata)

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _add_missing_columns(engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: one session per request, always closed."""
    factory = get_session_factory()
    with factory() as session:
        yield session


def reset_engine() -> None:
    """Reset the engine and session factory (used by tests)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
