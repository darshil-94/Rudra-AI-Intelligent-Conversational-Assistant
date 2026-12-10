"""Pydantic v2 schemas for Rudra AI API and agent outputs."""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single grounded web source referenced in the answer."""

    index: int = Field(..., ge=1, description="1-based citation index [1], [2], ...")
    title: str = Field(..., min_length=1, description="Source page title")
    url: str = Field(..., min_length=1, description="Source URL")
    snippet: str = Field(default="", description="Relevant excerpt from the source")


class SearchPlan(BaseModel):
    """Structured planner decision for whether to search the web."""

    needs_search: bool = Field(
        ...,
        description="True if real-time or factual web search is required.",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="3 concise, related web search queries if needs_search is True.",
    )


class ChatRequest(BaseModel):
    """Incoming chat request payload."""

    thread_id: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        description="Conversation thread identifier.",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User query or follow-up message.",
    )


class SynthesizedResponse(BaseModel):
    """Structured synthesizer output with Markdown answer and follow-up questions."""

    answer: str = Field(..., min_length=1, description="Concise Markdown answer.")
    follow_up_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "3 concise, relevant follow-up questions written from the USER's perspective "
            "to ask the assistant next (never questions directed back at the user)."
        ),
    )


class AssistantResponse(BaseModel):
    """Structured Perplexity-style assistant response."""

    thread_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    used_web_search: bool = False
    follow_up_questions: list[str] = Field(default_factory=list, max_length=3)


class ThreadMessage(BaseModel):
    """Single message in a persisted conversation thread."""

    role: Literal["user", "assistant"]
    content: str


class ThreadHistoryResponse(BaseModel):
    """Persisted conversation history for a thread."""

    thread_id: str
    messages: list[ThreadMessage] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health status."""

    status: Literal["ok"]
    app: str
    version: str
    model: str
    nvidia_configured: bool
    environment: Literal["vercel", "local"]
