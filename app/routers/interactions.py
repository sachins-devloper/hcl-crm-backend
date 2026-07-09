"""REST CRUD endpoints for interactions and HCPs (used by the form + list views)."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import crud
from ..database import get_db
from ..schemas import InteractionForm, InteractionOut

router = APIRouter(prefix="/api", tags=["interactions"])


@router.get("/interactions", response_model=list[InteractionOut])
def list_interactions(db: Session = Depends(get_db)):
    return crud.list_interactions(db)


@router.get("/interactions/{interaction_id}", response_model=InteractionOut)
def get_interaction(interaction_id: int, db: Session = Depends(get_db)):
    rec = crud.get_interaction(db, interaction_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Interaction not found")
    return rec


@router.post("/interactions", response_model=InteractionOut, status_code=201)
def create_interaction(form: InteractionForm, db: Session = Depends(get_db)):
    """Manual create (e.g. saving a form directly). The primary path is /api/chat."""
    return crud.create_interaction(db, form.model_dump())


@router.put("/interactions/{interaction_id}", response_model=InteractionOut)
def update_interaction(
    interaction_id: int, form: InteractionForm, db: Session = Depends(get_db)
):
    rec = crud.update_interaction(db, interaction_id, form.model_dump())
    if rec is None:
        raise HTTPException(status_code=404, detail="Interaction not found")
    return rec


@router.delete("/interactions/{interaction_id}", status_code=204)
def delete_interaction(interaction_id: int, db: Session = Depends(get_db)):
    if not crud.delete_interaction(db, interaction_id):
        raise HTTPException(status_code=404, detail="Interaction not found")


@router.get("/hcps")
def list_hcps(db: Session = Depends(get_db)):
    return [
        {
            "id": h.id,
            "name": h.name,
            "specialty": h.specialty,
            "institution": h.institution,
            "city": h.city,
            "segment": h.segment,
        }
        for h in crud.list_hcps(db)
    ]
