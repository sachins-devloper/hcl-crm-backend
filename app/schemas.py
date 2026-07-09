"""Pydantic schemas for API I/O and for the interaction "form" shape."""
from typing import Optional

from pydantic import BaseModel


# The canonical set of form fields the AI populates on the left panel.
FORM_FIELDS = [
    "hcp_name",
    "hcp_specialty",
    "interaction_type",
    "interaction_date",
    "location",
    "products_discussed",
    "discussion_summary",
    "sentiment",
    "samples_distributed",
    "follow_up_required",
    "follow_up_date",
    "follow_up_notes",
    "next_best_action",
]


class InteractionForm(BaseModel):
    """The shape of the interaction form (mirrors the editable fields)."""

    hcp_name: str = ""
    hcp_specialty: str = ""
    interaction_type: str = ""
    interaction_date: str = ""
    location: str = ""
    products_discussed: str = ""
    discussion_summary: str = ""
    sentiment: str = ""
    samples_distributed: str = ""
    follow_up_required: bool = False
    follow_up_date: str = ""
    follow_up_notes: str = ""
    next_best_action: str = ""


class InteractionOut(InteractionForm):
    id: int
    hcp_id: Optional[int] = None
    raw_input: str = ""

    class Config:
        from_attributes = True


class ChatRequest(BaseModel):
    """A turn from the user in the chat panel."""

    message: str
    form: InteractionForm = InteractionForm()
    interaction_id: Optional[int] = None
    # Prior turns as [{role, content}] so the agent keeps conversational context.
    history: list[dict] = []


class ChatResponse(BaseModel):
    """Agent reply + the (possibly updated) form + persisted record id."""

    reply: str
    form: InteractionForm
    interaction_id: Optional[int] = None
    tools_used: list[str] = []
