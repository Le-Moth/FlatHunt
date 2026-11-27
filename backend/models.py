"""FlatHunt SQLAlchemy models.

Fields follow the spec, section 2. The raw listing text is stored
unchanged: the Stage 2 Evidence Engine depends on it.

Stage 6 adds a few nullable columns (project name, listing address and
coordinates, flag quote offsets). database.init_db() adds them to an
existing SQLite file automatically.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _default_weights() -> dict[str, float]:
    return {"price": 20.0, "commute": 20.0, "quietness": 20.0, "flexibility": 20.0, "space": 20.0}


class Project(Base):
    """A user's comparison session."""

    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str | None] = mapped_column(String(120))
    market_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    currency: Mapped[str] = mapped_column(String(8), nullable=False)
    budget_monthly: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    hour_value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    weights_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=_default_weights
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    points: Mapped[list[UserPoint]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    listings: Mapped[list[Listing]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )


class UserPoint(Base):
    """A personal destination: work, university, gym."""

    __tablename__ = "user_points"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    address: Mapped[str] = mapped_column(String(512), nullable=False)
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    trips_per_week: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    transport_mode: Mapped[str] = mapped_column(
        String(16), nullable=False, default="transit"
    )
    ticket_cost: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    project: Mapped[Project] = relationship(back_populates="points")


class Listing(Base):
    """Source listing. raw_text is immutable once saved."""

    __tablename__ = "listings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str | None] = mapped_column(String(255))
    source_type: Mapped[str] = mapped_column(
        String(16), nullable=False, default="text"
    )  # text | url | image
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="mixed")
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", index=True
    )  # pending | parsed | error
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    address: Mapped[str | None] = mapped_column(String(512))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    geocode_status: Mapped[str | None] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    project: Mapped[Project] = relationship(back_populates="listings")
    extracted_fields: Mapped[list[ExtractedField]] = relationship(
        back_populates="listing", cascade="all, delete-orphan"
    )
    risk_flags: Mapped[list[RiskFlag]] = relationship(
        back_populates="listing", cascade="all, delete-orphan"
    )
    cost_snapshot: Mapped[CostSnapshot | None] = relationship(
        back_populates="listing", cascade="all, delete-orphan", uselist=False
    )


class ExtractedField(Base):
    """Listing field with quote, offsets, and manual verification."""

    __tablename__ = "extracted_fields"
    __table_args__ = (
        UniqueConstraint("listing_id", "field_name", name="uq_extracted_field_listing_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    field_name: Mapped[str] = mapped_column(String(64), nullable=False)
    value_json: Mapped[Any | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="unknown"
    )  # confirmed | unknown | conflict | estimated
    evidence_quote: Mapped[str | None] = mapped_column(Text)
    quote_start_idx: Mapped[int | None] = mapped_column(Integer)
    quote_end_idx: Mapped[int | None] = mapped_column(Integer)
    quote_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    user_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    listing: Mapped[Listing] = relationship(back_populates="extracted_fields")


class RiskFlag(Base):
    """Unified red-flag registry (Red Flag Radar)."""

    __tablename__ = "risk_flags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # qwen | python_rule | rag_mentality
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    severity: Mapped[str] = mapped_column(
        String(16), nullable=False, default="medium"
    )  # low | medium | high
    evidence_quote: Mapped[str | None] = mapped_column(Text)
    evidence_start_idx: Mapped[int | None] = mapped_column(Integer)
    evidence_end_idx: Mapped[int | None] = mapped_column(Integer)
    flag_key: Mapped[str | None] = mapped_column(String(32), index=True)
    rule_id: Mapped[str | None] = mapped_column(String(64))
    kb_doc_id: Mapped[str | None] = mapped_column(String(64))
    explanation: Mapped[str | None] = mapped_column(Text)
    impact: Mapped[str | None] = mapped_column(Text)
    questions_json: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")
    is_resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    listing: Mapped[Listing] = relationship(back_populates="risk_flags")


class CostSnapshot(Base):
    """Cache of the latest deterministic cost and ranking calculation."""

    __tablename__ = "cost_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    c_monthly_min: Mapped[float | None] = mapped_column(Float)
    c_monthly_max: Mapped[float | None] = mapped_column(Float)
    c_move: Mapped[float | None] = mapped_column(Float)
    deposit_separate: Mapped[float | None] = mapped_column(Float)
    c_annual_min: Mapped[float | None] = mapped_column(Float)
    c_annual_max: Mapped[float | None] = mapped_column(Float)
    commute_hours_month: Mapped[float | None] = mapped_column(Float)
    c_time: Mapped[float | None] = mapped_column(Float)
    c_economic: Mapped[float | None] = mapped_column(Float)
    unknown_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    deal_score: Mapped[float | None] = mapped_column(Float)
    data_confidence: Mapped[int | None] = mapped_column(Integer)
    breakdown_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    listing: Mapped[Listing] = relationship(back_populates="cost_snapshot")
