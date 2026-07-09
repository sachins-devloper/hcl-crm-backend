"""Seed a few sample HCPs so get_hcp_info / summarize_interactions have data.

Run with:  python -m app.seed
Called automatically on startup if the HCP table is empty.
"""
from sqlalchemy.orm import Session

from . import models
from .database import Base, SessionLocal, engine

SAMPLE_HCPS = [
    {
        "name": "Dr. Jane Smith",
        "specialty": "Cardiology",
        "institution": "St. Mary's Hospital",
        "city": "Boston",
        "segment": "A",
        "email": "jane.smith@stmarys.example",
    },
    {
        "name": "Dr. Arjun Rao",
        "specialty": "Oncology",
        "institution": "Apollo Cancer Centre",
        "city": "Bengaluru",
        "segment": "A",
        "email": "arjun.rao@apollo.example",
    },
    {
        "name": "Dr. Emily Chen",
        "specialty": "Endocrinology",
        "institution": "City Medical Group",
        "city": "San Francisco",
        "segment": "B",
        "email": "emily.chen@citymed.example",
    },
    {
        "name": "Dr. Michael Brown",
        "specialty": "Neurology",
        "institution": "Riverside Clinic",
        "city": "Chicago",
        "segment": "C",
        "email": "michael.brown@riverside.example",
    },
]


def seed(db: Session | None = None) -> None:
    Base.metadata.create_all(bind=engine)
    owns_session = db is None
    db = db or SessionLocal()
    try:
        if db.query(models.HCP).count() > 0:
            return
        for data in SAMPLE_HCPS:
            db.add(models.HCP(**data))
        db.commit()
        print(f"Seeded {len(SAMPLE_HCPS)} HCPs.")
    finally:
        if owns_session:
            db.close()


if __name__ == "__main__":
    seed()
