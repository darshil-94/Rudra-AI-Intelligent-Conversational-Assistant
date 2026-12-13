"""Business logic service for chat execution and SQLite thread history."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.agent.graph import get_rudra_graph
from app.core.config import get_settings
from app.core.logging import logger
from app.schemas.chat import (
    AssistantResponse,
    ChatRequest,
    Citation,
    ThreadHistoryResponse,
    ThreadMessage,
)


class ChatService:
    """Orchestrates Rudra AI LangGraph runs and thread history retrieval."""

    def __init__(self, graph=None):
        self._graph = graph

    @property
    def graph(self):
        """Lazy-load compiled LangGraph instance."""
        if self._graph is None:
            self._graph = get_rudra_graph()
        return self._graph

    def process_message(self, payload: ChatRequest) -> AssistantResponse:
        """Run a user message through Rudra's LangGraph workflow and validate output."""
        config = {"configurable": {"thread_id": payload.thread_id}}
        logger.info("Processing chat message for thread_id=%s", payload.thread_id)

        try:
            result = self.graph.invoke(
                {"messages": [HumanMessage(content=payload.message)]},
                config=config,
            )
        except Exception as exc:
            logger.exception("Chat processing failed for thread_id=%s: %s", payload.thread_id, exc)
            return AssistantResponse(
                thread_id=payload.thread_id,
                answer=get_settings().resolved_fallback_message,
                citations=[],
                search_queries=[],
                used_web_search=False,
                follow_up_questions=[],
            )

        messages = result.get("messages") or []
        answer_text = str(messages[-1].content) if messages else "I could not generate a response."

        raw_citations = result.get("citations") or []
        citations = [Citation.model_validate(c) for c in raw_citations]

        return AssistantResponse(
            thread_id=payload.thread_id,
            answer=answer_text,
            citations=citations,
            search_queries=result.get("search_queries") or [],
            used_web_search=bool(result.get("used_web_search", False)),
            follow_up_questions=result.get("follow_up_questions") or [],
        )

    def get_thread_history(self, thread_id: str) -> ThreadHistoryResponse:
        """Retrieve persisted user/assistant messages for a given thread_id."""
        config = {"configurable": {"thread_id": thread_id}}
        state_snapshot = self.graph.get_state(config)
        values = getattr(state_snapshot, "values", None) or {}
        raw_messages = values.get("messages") or []

        history: list[ThreadMessage] = []
        for msg in raw_messages:
            msg_type = getattr(msg, "type", None)
            if msg_type == "human":
                history.append(ThreadMessage(role="user", content=str(msg.content)))
            elif msg_type == "ai" and str(msg.content).strip():
                history.append(ThreadMessage(role="assistant", content=str(msg.content)))

        return ThreadHistoryResponse(thread_id=thread_id, messages=history)
