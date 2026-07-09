"""Database access helpers for HCPs and Interactions."""
from typing import Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from . import models
from .schemas import FORM_FIELDS


def create_interaction(db: Session, data: dict) -> models.Interaction:
    fields = {k: v for k, v in data.items() if k in FORM_FIELDS}
    rec = models.Interaction(
        raw_input=data.get("raw_input", ""),
        hcp_id=data.get("hcp_id"),
        **fields,
    )
    # Attempt to link to a known HCP by name.
    if rec.hcp_name and not rec.hcp_id:
        hcp = find_hcp_by_name(db, rec.hcp_name)
        if hcp:
            rec.hcp_id = hcp.id
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def update_interaction(
    db: Session, interaction_id: int, updates: dict
) -> Optional[models.Interaction]:
    rec = db.get(models.Interaction, interaction_id)
    if rec is None:
        return None
    for key, value in updates.items():
        if key in FORM_FIELDS:
            setattr(rec, key, value)
    db.commit()
    db.refresh(rec)
    return rec


def get_interaction(db: Session, interaction_id: int) -> Optional[models.Interaction]:
    return db.get(models.Interaction, interaction_id)


def list_interactions(db: Session, limit: int = 50) -> list[models.Interaction]:
    return (
        db.query(models.Interaction)
        .order_by(models.Interaction.created_at.desc())
        .limit(limit)
        .all()
    )


def delete_interaction(db: Session, interaction_id: int) -> bool:
    rec = db.get(models.Interaction, interaction_id)
    if rec is None:
        return False
    db.delete(rec)
    db.commit()
    return True


# ----------------------------- HCP helpers ------------------------------

def find_hcp_by_name(db: Session, name: str) -> Optional[models.HCP]:
    if not name:
        return None
    like = f"%{name.strip()}%"
    return (
        db.query(models.HCP)
        .filter(models.HCP.name.ilike(like))
        .first()
    )


def list_hcps(db: Session) -> list[models.HCP]:
    return db.query(models.HCP).order_by(models.HCP.name).all()


def recent_interactions_for_hcp(
    db: Session, hcp_id: int, limit: int = 5
) -> list[models.Interaction]:
    return (
        db.query(models.Interaction)
        .filter(models.Interaction.hcp_id == hcp_id)
        .order_by(models.Interaction.created_at.desc())
        .limit(limit)
        .all()
    )
