"""Single-responsibility LangGraph nodes for planning, web search, and synthesis."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.state import AgentState
from app.core.config import get_settings
from app.core.logging import logger
from app.prompts.system_prompts import (
    PLANNER_SYSTEM_PROMPT,
    SYNTHESIZER_DIRECT_PROMPT,
    SYNTHESIZER_WITH_SOURCES_PROMPT,
)
from app.schemas.chat import Citation, SearchPlan, SynthesizedResponse
from app.services import llm_service
from app.services.llm_service import get_nvidia_llm
from app.tools.web_search import format_citations_for_prompt, search_web_sources


def _latest_user_text(messages: list) -> str:
    """Extract the most recent HumanMessage text from state messages."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
            return str(msg.content)
    return str(messages[-1].content) if messages else ""


def _parse_planner_fallback(raw_text: str, user_query: str) -> SearchPlan:
    """Fallback JSON parser if structured output is unavailable for a model."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return SearchPlan.model_validate(data)
        except Exception:
            pass
    return SearchPlan(needs_search=True, search_queries=[user_query])


def _call_llm(llm_client, messages: list, structured_schema=None):
    """Invoke a LangChain LLM client with optional structured output."""
    if structured_schema is not None:
        if not hasattr(llm_client, "with_structured_output"):
            raise AttributeError("LLM client does not support with_structured_output")
        return llm_client.with_structured_output(structured_schema).invoke(messages)
    return llm_client.invoke(messages)


def _invoke_llm(messages: list, structured_schema=None):
    """Invoke primary LLM and automatically try next live chat models on failure."""
    primary_llm = get_nvidia_llm()
    try:
        return _call_llm(primary_llm, messages, structured_schema)
    except Exception as primary_exc:
        if get_nvidia_llm is not llm_service.get_nvidia_llm:
            raise primary_exc

        candidates = llm_service.get_candidate_chat_models()
        failed_model = candidates[0] if candidates else None
        logger.warning("Model '%s' failed (%s); trying next live chat models.", failed_model, primary_exc)
        last_exc: Exception = primary_exc

        for candidate_model in candidates[1:]:
            try:
                candidate_llm = get_nvidia_llm(candidate_model)
                result = _call_llm(candidate_llm, messages, structured_schema)
                llm_service.set_active_nvidia_model(candidate_model)
                logger.info("Switched active NVIDIA model to '%s'", candidate_model)
                return result
            except Exception as exc:
                logger.warning("Model '%s' failed: %s", candidate_model, exc)
                last_exc = exc

        raise last_exc


def query_planner_node(state: AgentState) -> dict:
    """Determine if web search is needed and generate search queries."""
    user_query = _latest_user_text(state["messages"])

    planner_messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"User message: {user_query}"),
    ]

    try:
        raw_reply = _invoke_llm(planner_messages)
        plan = _parse_planner_fallback(str(raw_reply.content), user_query)
    except Exception as exc:
        logger.warning("Planner invocation failed, defaulting to search: %s", exc)
        plan = SearchPlan(needs_search=True, search_queries=[user_query])

    queries = (
        list(dict.fromkeys(q.strip() for q in plan.search_queries if q.strip()))[:3]
        if plan.needs_search
        else []
    )
    if plan.needs_search and not queries:
        queries = [user_query]

    logger.info("Planner decision: needs_search=%s, queries=%s", plan.needs_search, queries)
    return {
        "needs_search": plan.needs_search,
        "search_queries": queries,
        "citations": [],
        "used_web_search": False,
    }


def route_after_planner(state: AgentState) -> str:
    """Route to web_search_node when search is needed, else synthesize directly."""
    if state.get("needs_search"):
        return "web_search"
    return "synthesize"


def web_search_node(state: AgentState) -> dict:
    """Execute free DuckDuckGo web search and store normalized citations."""
    queries = state.get("search_queries") or [_latest_user_text(state["messages"])]
    citations = search_web_sources(queries)
    logger.info("Web search retrieved %d unique sources", len(citations))

    return {
        "citations": [c.model_dump() for c in citations],
        "used_web_search": len(citations) > 0,
    }


def synthesize_node(state: AgentState) -> dict:
    """Generate grounded, citation-rich Markdown response and follow-ups via structured output."""
    raw_citations = state.get("citations") or []
    citations = [Citation.model_validate(c) for c in raw_citations]

    if citations:
        system_prompt = SYNTHESIZER_WITH_SOURCES_PROMPT.format(
            formatted_sources=format_citations_for_prompt(citations)
        )
    else:
        system_prompt = SYNTHESIZER_DIRECT_PROMPT

    # Keep SystemMessage ephemeral to this invocation so SQLite history never duplicates it.
    conversation = [
        m for m in state["messages"]
        if not isinstance(m, SystemMessage) and getattr(m, "type", None) != "system"
    ]
    # Trim history window to last 12 messages for predictable token usage.
    prompt_messages = [SystemMessage(content=system_prompt), *conversation[-12:]]

    answer_text = ""
    follow_ups: list[str] = []

    try:
        structured = _invoke_llm(prompt_messages, structured_schema=SynthesizedResponse)
        validated = SynthesizedResponse.model_validate(structured)
        answer_text = validated.answer
        follow_ups = [q.strip() for q in validated.follow_up_questions if q.strip()][:3]
    except Exception as exc:
        logger.warning("Structured synthesis failed, falling back to plain invoke: %s", exc)

    if not answer_text:
        try:
            reply = _invoke_llm(prompt_messages)
            answer_text = str(reply.content)
        except Exception as exc:
            logger.error("Synthesis invocation failed, returning technical fallback: %s", exc)
            return {
                "messages": [AIMessage(content=get_settings().resolved_fallback_message)],
                "citations": [],
                "used_web_search": False,
                "follow_up_questions": [],
            }

    return {"messages": [AIMessage(content=answer_text)], "follow_up_questions": follow_ups}
