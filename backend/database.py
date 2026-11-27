"""Инициализация SQLite и сессии SQLAlchemy.

Движок создаётся лениво, чтобы тесты могли подменить FLATHUNT_DATABASE_URL
до первого подключения. Для SQLite включены foreign_keys и WAL.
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
    """Базовый класс всех ORM-моделей."""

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
            # Одно in-memory соединение на всё приложение, иначе каждая
            # сессия видела бы пустую БД.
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


def init_db() -> None:
    """Создаёт таблицы. Для хакатона достаточно create_all без Alembic."""
    from backend import models  # noqa: F401  (регистрация моделей в metadata)

    Base.metadata.create_all(bind=get_engine())


def get_db() -> Generator[Session, None, None]:
    """FastAPI-зависимость: сессия на запрос с гарантированным закрытием."""
    factory = get_session_factory()
    with factory() as session:
        yield session


def reset_engine() -> None:
    """Сбрасывает движок и фабрику сессий (используется в тестах)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
