"""Compiled LangGraph StateGraph with SQLite checkpoint persistence."""

from functools import lru_cache
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from app.agent.nodes import (
    query_planner_node,
    route_after_planner,
    synthesize_node,
    web_search_node,
)
from app.agent.state import AgentState
from app.core.config import get_settings


@lru_cache(maxsize=1)
def get_sqlite_connection() -> sqlite3.Connection:
    """Return a shared thread-safe SQLite connection for LangGraph checkpointing."""
    settings = get_settings()
    db_path = settings.resolved_sqlite_path
    return sqlite3.connect(str(db_path), check_same_thread=False)


def build_rudra_graph(checkpointer=None):
    """Build and compile the Rudra AI LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("query_planner", query_planner_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("query_planner")
    graph.add_conditional_edges(
        "query_planner",
        route_after_planner,
        {
            "web_search": "web_search",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("web_search", "synthesize")
    graph.add_edge("synthesize", END)

    if checkpointer is None:
        checkpointer = SqliteSaver(get_sqlite_connection())

    return graph.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_rudra_graph():
    """Return cached compiled Rudra LangGraph application."""
    return build_rudra_graph()
