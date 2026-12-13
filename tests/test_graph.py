"""Tests for LangGraph nodes, routing, and SQLite state persistence."""

import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agent import graph as graph_module
from app.agent import nodes
from app.schemas.chat import Citation, SearchPlan, SynthesizedResponse


class _FakeLLM:
    def __init__(self, plan: SearchPlan, reply_text: str):
        self._plan = plan
        self._reply_text = reply_text
        self._calls = 0

    def invoke(self, messages):
        self._calls += 1
        if self._calls == 1:
            return AIMessage(content=self._plan.model_dump_json())
        return AIMessage(content=self._reply_text)


def test_graph_with_web_search_and_citations(monkeypatch):
    fake_llm = _FakeLLM(
        plan=SearchPlan(needs_search=True, search_queries=["nvidia nim"]),
        reply_text="NVIDIA NIM accelerates inference [1].",
    )
    monkeypatch.setattr(nodes, "get_nvidia_llm", lambda: fake_llm)
    monkeypatch.setattr(
        nodes,
        "search_web_sources",
        lambda queries: [
            Citation(
                index=1,
                title="NVIDIA NIM Docs",
                url="https://developer.nvidia.com/nim",
                snippet="Optimized inference microservices.",
            )
        ],
    )

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    compiled = graph_module.build_rudra_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "test-thread-1"}}

    result = compiled.invoke({"messages": [HumanMessage(content="Tell me about NVIDIA NIM")]}, config=config)

    assert result["used_web_search"] is True
    assert len(result["citations"]) == 1
    assert "[1]" in result["messages"][-1].content
    # Ensure SystemMessage is not persisted into checkpointed messages
    assert all(not isinstance(m, SystemMessage) for m in result["messages"])


def test_graph_direct_route_skips_search(monkeypatch):
    fake_llm = _FakeLLM(
        plan=SearchPlan(needs_search=False, search_queries=[]),
        reply_text="Hello! How can I help you today?",
    )
    monkeypatch.setattr(nodes, "get_nvidia_llm", lambda: fake_llm)

    def fail_if_called(queries):
        raise AssertionError("search_web_sources should not be called when needs_search=False")

    monkeypatch.setattr(nodes, "search_web_sources", fail_if_called)

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    compiled = graph_module.build_rudra_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "test-thread-2"}}

    result = compiled.invoke({"messages": [HumanMessage(content="Hi!")]}, config=config)

    assert result["used_web_search"] is False
    assert result["citations"] == []
    assert result["messages"][-1].content == "Hello! How can I help you today?"


class _StructuredFakeLLM(_FakeLLM):
    def __init__(self, plan: SearchPlan, synthesized: SynthesizedResponse):
        super().__init__(plan=plan, reply_text=synthesized.answer)
        self._synthesized = synthesized

    def with_structured_output(self, schema):
        class _Runnable:
            def __init__(self, output):
                self._output = output

            def invoke(self, messages):
                return self._output

        return _Runnable(self._synthesized)


def test_graph_structured_output_follow_ups(monkeypatch):
    fake_llm = _StructuredFakeLLM(
        plan=SearchPlan(needs_search=False, search_queries=[]),
        synthesized=SynthesizedResponse(
            answer="Here is a clear answer.",
            follow_up_questions=["Q1?", "Q2?", "Q3?"],
        ),
    )
    monkeypatch.setattr(nodes, "get_nvidia_llm", lambda: fake_llm)

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    compiled = graph_module.build_rudra_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "test-thread-structured"}}

    result = compiled.invoke({"messages": [HumanMessage(content="Explain X")]}, config=config)

    assert result["messages"][-1].content == "Here is a clear answer."
    assert result["follow_up_questions"] == ["Q1?", "Q2?", "Q3?"]


class _FailingLLM:
    def invoke(self, messages):
        raise RuntimeError("[400] Bad Request: DEGRADED function cannot be invoked")


def test_graph_returns_fallback_when_llm_degraded(monkeypatch):
    monkeypatch.setattr(nodes, "get_nvidia_llm", lambda: _FailingLLM())
    monkeypatch.setattr(nodes, "search_web_sources", lambda queries: [])

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    compiled = graph_module.build_rudra_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "test-thread-degraded"}}

    result = compiled.invoke({"messages": [HumanMessage(content="Explain AI")]}, config=config)

    assert "darshilpatel.ds9472@gmail.com" in result["messages"][-1].content
    assert result["used_web_search"] is False
    assert result["citations"] == []
