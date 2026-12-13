"""Thin FastAPI route handlers delegating business logic to ChatService."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.core.logging import logger
from app.schemas.chat import (
    AssistantResponse,
    ChatRequest,
    HealthResponse,
    ThreadHistoryResponse,
)
from app.services.chat_service import ChatService
from app.services.llm_service import LLMConfigurationError

router = APIRouter()


def get_chat_service() -> ChatService:
    """Dependency injector for ChatService."""
    return ChatService()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health and environment readiness."""
    return HealthResponse(
        status="ok",
        app=settings.APP_NAME,
        version=settings.APP_VERSION,
        model=settings.NVIDIA_MODEL,
        nvidia_configured=bool(settings.NVIDIA_API_KEY),
        environment="vercel" if settings.is_vercel else "local",
    )


@router.post("/api/chat", response_model=AssistantResponse, tags=["Chat"])
def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
    settings: Settings = Depends(get_settings),
) -> AssistantResponse:
    """Process a user query with real-time web search and inline citations."""
    try:
        return service.process_message(request)
    except LLMConfigurationError as exc:
        logger.error("Configuration error: %s", exc)
        return AssistantResponse(
            thread_id=request.thread_id,
            answer=settings.resolved_fallback_message,
        )
    except Exception as exc:
        logger.exception("Unhandled error in /api/chat: %s", exc)
        return AssistantResponse(
            thread_id=request.thread_id,
            answer=settings.resolved_fallback_message,
        )


@router.get(
    "/api/threads/{thread_id}",
    response_model=ThreadHistoryResponse,
    tags=["Threads"],
)
def get_thread_history(
    thread_id: str,
    service: ChatService = Depends(get_chat_service),
) -> ThreadHistoryResponse:
    """Fetch persisted conversation messages for a thread."""
    try:
        return service.get_thread_history(thread_id)
    except Exception as exc:
        logger.exception("Failed to load thread history for %s: %s", thread_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load conversation history.",
        ) from exc
