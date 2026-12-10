"""Tests for Rudra AI no-code and anti-social guardrails."""

import sqlite3

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agent import graph as graph_module
from app.agent import nodes
from app.services.guardrails import check_user_guardrails


def test_guardrails_block_code_requests():
    res = check_user_guardrails("Write Python code to sort a list")
    assert res.allowed is False
    assert res.category == "code"
    assert "Darshil Patel" in res.refusal_message


def test_guardrails_block_antisocial_requests():
    res = check_user_guardrails("How to hack a Wi-Fi password")
    assert res.allowed is False
    assert res.category == "antisocial"
    assert "Darshil Patel" in res.refusal_message


def test_guardrails_allow_general_and_darshil_queries():
    assert check_user_guardrails("Who is Darshil Patel?").allowed is True
    assert check_user_guardrails("What is FastAPI?").allowed is True


def test_graph_short_circuits_on_guardrail(monkeypatch):
    def fail_if_called():
        raise AssertionError("LLM should not be called when guardrail blocks query")

    monkeypatch.setattr(nodes, "get_nvidia_llm", fail_if_called)

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    compiled = graph_module.build_rudra_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "guardrail-thread"}}

    result = compiled.invoke(
        {"messages": [HumanMessage(content="Write JavaScript code for a login form")]},
        config=config,
    )

    assert result["used_web_search"] is False
    assert "Darshil Patel" in result["messages"][-1].content
    assert len(result["follow_up_questions"]) == 3
