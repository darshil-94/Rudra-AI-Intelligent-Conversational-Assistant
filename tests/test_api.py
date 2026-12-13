"""FastAPI endpoint integration tests using TestClient."""

from fastapi.testclient import TestClient

from app.api.routes import get_chat_service
from app.main import create_app
from app.schemas.chat import AssistantResponse, Citation, ThreadHistoryResponse, ThreadMessage


class _FakeChatService:
    def process_message(self, payload):
        return AssistantResponse(
            thread_id=payload.thread_id,
            answer="FastAPI is a modern Python web framework [1].",
            citations=[
                Citation(
                    index=1,
                    title="FastAPI",
                    url="https://fastapi.tiangolo.com",
                    snippet="High performance web framework.",
                )
            ],
            search_queries=["FastAPI"],
            used_web_search=True,
        )

    def get_thread_history(self, thread_id: str):
        return ThreadHistoryResponse(
            thread_id=thread_id,
            messages=[
                ThreadMessage(role="user", content="What is FastAPI?"),
                ThreadMessage(role="assistant", content="FastAPI is a modern Python web framework [1]."),
            ],
        )


def test_health_and_chat_endpoints():
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: _FakeChatService()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    chat = client.post("/api/chat", json={"thread_id": "t1", "message": "What is FastAPI?"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["used_web_search"] is True
    assert len(body["citations"]) == 1

    history = client.get("/api/threads/t1")
    assert history.status_code == 200
    assert len(history.json()["messages"]) == 2


class _FailingChatService:
    def process_message(self, payload):
        raise RuntimeError("DEGRADED function cannot be invoked")

    def get_thread_history(self, thread_id: str):
        return ThreadHistoryResponse(thread_id=thread_id, messages=[])


def test_chat_endpoint_returns_technical_fallback_on_error():
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: _FailingChatService()
    client = TestClient(app)

    chat = client.post("/api/chat", json={"thread_id": "t-err", "message": "Hello?"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["thread_id"] == "t-err"
    assert "darshilpatel.ds9472@gmail.com" in body["answer"]
    assert body["used_web_search"] is False
    assert body["citations"] == []
