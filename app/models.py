"""SQLAlchemy ORM models for the HCP CRM module."""
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class HCP(Base):
    """A Healthcare Professional (the field rep's customer)."""

    __tablename__ = "hcps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    specialty: Mapped[str] = mapped_column(String(255), default="")
    institution: Mapped[str] = mapped_column(String(255), default="")
    city: Mapped[str] = mapped_column(String(255), default="")
    segment: Mapped[str] = mapped_column(String(64), default="")  # e.g. A/B/C tier
    email: Mapped[str] = mapped_column(String(255), default="")

    interactions: Mapped[list["Interaction"]] = relationship(
        back_populates="hcp", cascade="all, delete-orphan"
    )


class Interaction(Base):
    """A single logged interaction between a rep and an HCP."""

    __tablename__ = "interactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    hcp_id: Mapped[int | None] = mapped_column(
        ForeignKey("hcps.id"), nullable=True
    )
    hcp: Mapped["HCP"] = relationship(back_populates="interactions")

    # --- Core interaction fields (these are what the AI fills in the form) ---
    hcp_name: Mapped[str] = mapped_column(String(255), default="")
    hcp_specialty: Mapped[str] = mapped_column(String(255), default="")
    interaction_type: Mapped[str] = mapped_column(String(64), default="")  # Call/Meeting/Email/Virtual/Conference
    interaction_date: Mapped[str] = mapped_column(String(32), default="")  # ISO date string YYYY-MM-DD
    location: Mapped[str] = mapped_column(String(255), default="")
    products_discussed: Mapped[str] = mapped_column(String(512), default="")
    discussion_summary: Mapped[str] = mapped_column(Text, default="")
    sentiment: Mapped[str] = mapped_column(String(32), default="")  # Positive/Neutral/Negative
    samples_distributed: Mapped[str] = mapped_column(String(512), default="")
    follow_up_required: Mapped[bool] = mapped_column(Boolean, default=False)
    follow_up_date: Mapped[str] = mapped_column(String(32), default="")
    follow_up_notes: Mapped[str] = mapped_column(Text, default="")
    next_best_action: Mapped[str] = mapped_column(Text, default="")

    # Original raw utterance that produced this record (audit trail)
    raw_input: Mapped[str] = mapped_column(Text, default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )
