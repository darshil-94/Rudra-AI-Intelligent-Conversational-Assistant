"""Single-responsibility LangGraph nodes for planning, web search, and synthesis."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.state import AgentState
from app.core.logging import logger
from app.prompts.system_prompts import (
    PLANNER_SYSTEM_PROMPT,
    SYNTHESIZER_DIRECT_PROMPT,
    SYNTHESIZER_WITH_SOURCES_PROMPT,
)
from app.schemas.chat import Citation, SearchPlan, SynthesizedResponse
from app.services.guardrails import SAFE_REFUSAL_FOLLOWUPS, check_user_guardrails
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


def query_planner_node(state: AgentState) -> dict:
    """Determine if web search is needed and generate search queries."""
    user_query = _latest_user_text(state["messages"])
    guardrail = check_user_guardrails(user_query)
    if not guardrail.allowed:
        logger.info("Guardrail blocked query category=%s", guardrail.category)
        return {
            "needs_search": False,
            "search_queries": [],
            "citations": [],
            "used_web_search": False,
            "blocked_reason": guardrail.refusal_message,
        }

    llm = get_nvidia_llm()

    planner_messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"User message: {user_query}"),
    ]

    try:
        raw_reply = llm.invoke(planner_messages)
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
        "blocked_reason": "",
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
    blocked_reason = state.get("blocked_reason") or ""
    if blocked_reason:
        return {
            "messages": [AIMessage(content=blocked_reason)],
            "follow_up_questions": list(SAFE_REFUSAL_FOLLOWUPS),
        }

    llm = get_nvidia_llm()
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

    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(SynthesizedResponse)
            structured = structured_llm.invoke(prompt_messages)
            validated = SynthesizedResponse.model_validate(structured)
            answer_text = validated.answer
            follow_ups = [q.strip() for q in validated.follow_up_questions if q.strip()][:3]
        except Exception as exc:
            logger.warning("Structured synthesis failed, falling back to plain invoke: %s", exc)

    if not answer_text:
        reply = llm.invoke(prompt_messages)
        answer_text = str(reply.content)

    return {"messages": [AIMessage(content=answer_text)], "follow_up_questions": follow_ups}
