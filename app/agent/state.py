"""LangGraph state definition for Rudra AI."""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    messages: Annotated[list, add_messages]
    needs_search: bool
    search_queries: list[str]
    citations: list[dict]
    used_web_search: bool
    follow_up_questions: list[str]
    blocked_reason: str
