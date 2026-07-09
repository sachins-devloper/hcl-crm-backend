"""The LangGraph agent that orchestrates HCP interaction logging.

Graph shape (a classic ReAct loop):

        ┌─────────┐        tool calls?        ┌────────┐
        │  agent  │ ───────────yes──────────► │  tools │
        └─────────┘                           └────────┘
             ▲                                     │
             │                                     │
             └──────────────(loop back)────────────┘
             │
            no tool calls
             │
             ▼
            END

The `agent` node (an LLM) decides which tool to call based on the rep's message;
the `tools` node executes the chosen tool, which extracts data / edits fields /
persists to the DB and updates the shared form state.
"""
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ..schemas import InteractionForm
from .dates import date_reference
from .llm import build_agent_runnable
from .state import AgentState
from .tools import ALL_TOOLS

SYSTEM_PROMPT = """You are the AI assistant inside an AI-first CRM used by pharmaceutical
field representatives to log their interactions with Healthcare Professionals (HCPs).

The rep talks to you in natural language. You control the interaction form on the
left of the screen — the rep should NOT have to fill it in manually. Use your tools:

- log_interaction: when the rep describes a NEW interaction, call this with their
  full message so entities, a summary, and sentiment are extracted and the form is filled.
- edit_interaction: when the rep corrects or adds a detail to the CURRENT interaction,
  call this with their instruction. Only the mentioned fields change.
- get_hcp_info: when the rep asks about an HCP's profile or history.
- summarize_interactions: when the rep wants a recap of engagement with an HCP.
- schedule_followup: when the rep wants to set a follow-up task.
- suggest_next_best_action: when the rep asks what to do next.

Rules:
- Always prefer calling a tool over answering from memory when the rep is logging or editing.
- After a tool runs, reply briefly and conversationally, confirming what changed.
- Be concise and professional. Never invent clinical claims."""


@lru_cache
def build_graph():
    """Compile the LangGraph agent (cached as a singleton)."""
    llm_with_tools = build_agent_runnable(tuple(ALL_TOOLS))

    def agent_node(state: AgentState) -> dict:
        # Ground the model with a precomputed date table so it resolves relative
        # dates (e.g. "next Monday") correctly when it fills tool arguments.
        system = f"{SYSTEM_PROMPT}\n\n{date_reference()}"
        response = llm_with_tools.invoke(
            [SystemMessage(content=system)] + state["messages"]
        )
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


def _history_to_messages(history: list[dict]) -> list:
    messages = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role in ("assistant", "ai"):
            messages.append(AIMessage(content=content))
    return messages


def run_agent(
    message: str,
    form: dict | None,
    interaction_id: int | None,
    history: list[dict] | None = None,
) -> dict:
    """Run one turn of the agent and return reply + updated form + id."""
    graph = build_graph()
    form = form or InteractionForm().model_dump()

    initial_state: AgentState = {
        "messages": _history_to_messages(history or []) + [HumanMessage(content=message)],
        "form": form,
        "interaction_id": interaction_id,
        "tools_used": [],
    }

    result = graph.invoke(initial_state)

    # The final assistant text is the last AI message with no tool calls.
    reply = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            reply = msg.content
            break

    return {
        "reply": reply or "Done.",
        "form": result.get("form", form),
        "interaction_id": result.get("interaction_id", interaction_id),
        "tools_used": result.get("tools_used", []),
    }
