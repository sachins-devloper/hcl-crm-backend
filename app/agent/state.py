"""LangGraph agent state definition."""
import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


def merge_form(left: dict | None, right: dict | None) -> dict:
    """Reducer for the `form` key.

    Tools return only the fields they changed (partial dicts); this merges them
    onto the existing form. It also lets several tools update the form in the
    SAME step (e.g. log_interaction + schedule_followup) without a concurrent-
    update error, since each partial is merged in turn.
    """
    merged = dict(left or {})
    merged.update(right or {})
    return merged


def take_latest_id(left: Optional[int], right: Optional[int]) -> Optional[int]:
    """Reducer for `interaction_id`: keep the newest non-null id."""
    return right if right is not None else left


class AgentState(TypedDict):
    """Graph state passed between the agent node and the tool node.

    * messages       -> running conversation (add_messages reducer)
    * form           -> the current interaction form (what the UI renders on the left)
    * interaction_id -> DB id once the interaction has been logged/persisted
    * tools_used     -> names of tools invoked this turn (for UI transparency)
    """

    messages: Annotated[list, add_messages]
    form: Annotated[dict, merge_form]
    interaction_id: Annotated[Optional[int], take_latest_id]
    tools_used: Annotated[list[str], operator.add]
