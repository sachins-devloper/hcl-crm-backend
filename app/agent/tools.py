"""LangGraph tools for the HCP sales agent.

Minimum five tools are implemented. The two MANDATORY tools are:
  1. log_interaction  — extract entities/summary/sentiment from NL -> fill form + persist
  2. edit_interaction — apply targeted corrections, leaving other fields intact

Additional sales-oriented tools:
  3. get_hcp_info            — pull an HCP's profile + interaction history (call prep)
  4. summarize_interactions  — LLM summary of recent engagement with an HCP
  5. schedule_followup       — set a follow-up task on the current interaction
  6. suggest_next_best_action — LLM recommends the rep's next best action

Every tool reads/writes the shared LangGraph state (the interaction "form") via
InjectedState and returns a Command so the graph state — and therefore the UI —
stays in sync. All persistence goes through the SQL database.
"""
from typing import Annotated, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .. import crud
from ..database import SessionLocal
from ..schemas import InteractionForm
from .extraction import compute_field_edits, extract_interaction_fields
from .llm import get_extraction_llm


def _empty_form() -> dict:
    return InteractionForm().model_dump()


def _cmd(update: dict, tool_call_id: str, message: str, tool_name: str) -> Command:
    """Helper to build a Command that also appends a ToolMessage + tracks usage."""
    update = dict(update)
    update["messages"] = [ToolMessage(content=message, tool_call_id=tool_call_id)]
    update.setdefault("tools_used", [tool_name])
    return Command(update=update)


# --------------------------------------------------------------------------
# MANDATORY TOOL 1 — Log Interaction
# --------------------------------------------------------------------------
@tool
def log_interaction(
    raw_text: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Log a brand-new HCP interaction from the rep's natural-language description.

    Use this when the rep describes a meeting/call/email with a healthcare
    professional. It uses the LLM to extract entities (HCP name, specialty,
    date, products, location), write a concise summary, and classify sentiment,
    then persists the record to the CRM database and fills the on-screen form.

    Args:
        raw_text: The rep's full natural-language description of the interaction.
    """
    fields = extract_interaction_fields(raw_text)

    current = state.get("form") or _empty_form()
    new_form = {**current, **fields}

    db = SessionLocal()
    try:
        rec = crud.create_interaction(db, {**new_form, "raw_input": raw_text})
        interaction_id = rec.id
    finally:
        db.close()

    filled = [k for k, v in fields.items() if v not in ("", False, None)]
    msg = (
        f"Logged the interaction (record #{interaction_id}). "
        f"Extracted and filled: {', '.join(filled) or 'no fields'}."
    )
    # Return only the extracted fields; the `form` reducer merges them onto the
    # existing form (so concurrent tool updates in one step don't collide).
    return _cmd(
        {"form": fields, "interaction_id": interaction_id},
        tool_call_id,
        msg,
        "log_interaction",
    )


# --------------------------------------------------------------------------
# MANDATORY TOOL 2 — Edit Interaction
# --------------------------------------------------------------------------
@tool
def edit_interaction(
    instruction: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Modify specific fields of the interaction currently on screen.

    Use this when the rep corrects or adds a detail (e.g. "change the sentiment
    to neutral", "the specialty is oncology", "actually it was on Monday").
    The LLM computes ONLY the fields that should change; every other field is
    left untouched. Changes are persisted if the interaction is already saved.

    Args:
        instruction: The rep's correction/update in natural language.
    """
    current = state.get("form") or _empty_form()
    edits = compute_field_edits(current, instruction)

    if not edits:
        return _cmd(
            {},
            tool_call_id,
            "I couldn't identify a concrete field to change. Could you rephrase?",
            "edit_interaction",
        )

    interaction_id = state.get("interaction_id")
    if interaction_id:
        db = SessionLocal()
        try:
            crud.update_interaction(db, interaction_id, edits)
        finally:
            db.close()

    changed = ", ".join(f"{k} → {v}" for k, v in edits.items())
    return _cmd(
        {"form": edits},  # only the changed fields; reducer merges them in
        tool_call_id,
        f"Updated {len(edits)} field(s): {changed}. Other fields left unchanged.",
        "edit_interaction",
    )


# --------------------------------------------------------------------------
# TOOL 3 — Get HCP Info (call prep)
# --------------------------------------------------------------------------
@tool
def get_hcp_info(
    hcp_name: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Look up a Healthcare Professional's profile and recent interaction history.

    Use this when the rep asks about an HCP before or during logging (e.g.
    "what do we know about Dr. Smith?", "when did I last see Dr. Rao?").

    Args:
        hcp_name: The HCP's name (partial names are matched).
    """
    db = SessionLocal()
    try:
        hcp = crud.find_hcp_by_name(db, hcp_name)
        if not hcp:
            return _cmd(
                {},
                tool_call_id,
                f"No HCP matching '{hcp_name}' was found in the CRM.",
                "get_hcp_info",
            )
        recent = crud.recent_interactions_for_hcp(db, hcp.id, limit=3)
        lines = [
            f"{hcp.name} — {hcp.specialty or 'specialty n/a'} at "
            f"{hcp.institution or 'n/a'} ({hcp.city or 'n/a'}), segment "
            f"{hcp.segment or 'n/a'}."
        ]
        if recent:
            lines.append("Recent interactions:")
            for r in recent:
                lines.append(
                    f"  • {r.interaction_date or '(no date)'} — {r.interaction_type or 'n/a'}: "
                    f"{r.discussion_summary or r.raw_input[:80]} "
                    f"[{r.sentiment or 'n/a'}]"
                )
        else:
            lines.append("No prior interactions logged.")
        message = "\n".join(lines)
    finally:
        db.close()

    return _cmd({}, tool_call_id, message, "get_hcp_info")


# --------------------------------------------------------------------------
# TOOL 4 — Summarize Interactions
# --------------------------------------------------------------------------
@tool
def summarize_interactions(
    hcp_name: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Generate an LLM summary of the recent engagement history with an HCP.

    Use this when the rep wants a quick recap of the relationship, e.g.
    "summarize my recent visits with Dr. Smith".

    Args:
        hcp_name: The HCP's name.
    """
    db = SessionLocal()
    try:
        hcp = crud.find_hcp_by_name(db, hcp_name)
        if not hcp:
            return _cmd(
                {},
                tool_call_id,
                f"No HCP matching '{hcp_name}' was found in the CRM.",
                "summarize_interactions",
            )
        recent = crud.recent_interactions_for_hcp(db, hcp.id, limit=5)
    finally:
        db.close()

    if not recent:
        return _cmd(
            {},
            tool_call_id,
            f"There are no logged interactions with {hcp.name} yet.",
            "summarize_interactions",
        )

    history = "\n".join(
        f"- {r.interaction_date or 'n/a'} ({r.interaction_type or 'n/a'}): "
        f"{r.discussion_summary or r.raw_input} [sentiment: {r.sentiment or 'n/a'}]"
        for r in recent
    )
    prompt = (
        f"You are a pharma sales analyst. Summarize the field rep's recent "
        f"engagement with {hcp.name} ({hcp.specialty}). Provide 2-3 sentences "
        f"covering key themes, products, and overall sentiment trend.\n\n"
        f"Interaction history:\n{history}\n\nSummary:"
    )
    summary = get_extraction_llm().invoke(prompt).content.strip()
    return _cmd({}, tool_call_id, summary, "summarize_interactions")


# --------------------------------------------------------------------------
# TOOL 5 — Schedule Follow-up
# --------------------------------------------------------------------------
@tool
def schedule_followup(
    follow_up_date: str,
    follow_up_notes: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Attach a follow-up task to the current interaction.

    Use this when the rep wants to schedule a next step, e.g.
    "remind me to follow up on the trial data next Tuesday".

    Args:
        follow_up_date: ISO date (YYYY-MM-DD) for the follow-up.
        follow_up_notes: What the follow-up should cover.
    """
    edits = {
        "follow_up_required": True,
        "follow_up_date": follow_up_date,
        "follow_up_notes": follow_up_notes,
    }

    interaction_id = state.get("interaction_id")
    if interaction_id:
        db = SessionLocal()
        try:
            crud.update_interaction(db, interaction_id, edits)
        finally:
            db.close()

    return _cmd(
        {"form": edits},  # merged onto the form by the reducer
        tool_call_id,
        f"Follow-up scheduled for {follow_up_date}: {follow_up_notes}.",
        "schedule_followup",
    )


# --------------------------------------------------------------------------
# TOOL 6 — Suggest Next Best Action
# --------------------------------------------------------------------------
@tool
def suggest_next_best_action(
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Recommend the rep's next best action based on the current interaction.

    Use this when the rep asks "what should I do next?" or wants a
    recommendation. Writes the suggestion into the form's next_best_action field.
    """
    current = state.get("form") or _empty_form()
    prompt = (
        "You are a pharmaceutical sales strategist. Based on the following logged "
        "interaction with a healthcare professional, recommend the single best next "
        "action for the field rep (1 sentence, concrete and actionable).\n\n"
        f"Interaction: {current}\n\nNext best action:"
    )
    nba = get_extraction_llm().invoke(prompt).content.strip()

    interaction_id = state.get("interaction_id")
    if interaction_id:
        db = SessionLocal()
        try:
            crud.update_interaction(db, interaction_id, {"next_best_action": nba})
        finally:
            db.close()

    return _cmd(
        {"form": {"next_best_action": nba}},  # merged onto the form by the reducer
        tool_call_id,
        f"Recommended next best action: {nba}",
        "suggest_next_best_action",
    )


ALL_TOOLS = [
    log_interaction,
    edit_interaction,
    get_hcp_info,
    summarize_interactions,
    schedule_followup,
    suggest_next_best_action,
]
