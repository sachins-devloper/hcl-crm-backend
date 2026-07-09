"""Chat endpoint — the bridge between the React chat panel and the LangGraph agent."""
from fastapi import APIRouter, HTTPException

from ..agent.graph import run_agent
from ..schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Send a natural-language message to the agent.

    The agent decides which LangGraph tool to invoke (log/edit/etc.), updates the
    form + database, and returns a conversational reply plus the new form state.
    """
    try:
        result = run_agent(
            message=req.message,
            form=req.form.model_dump(),
            interaction_id=req.interaction_id,
            history=req.history,
        )
    except Exception as exc:  # surface LLM/agent errors cleanly to the UI
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return ChatResponse(
        reply=result["reply"],
        form=result["form"],
        interaction_id=result["interaction_id"],
        tools_used=result["tools_used"],
    )
