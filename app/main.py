"""FastAPI application factory for local development and Vercel serverless."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Perplexity-style conversational AI assistant powered by LangGraph, LangChain NVIDIA, and DuckDuckGo.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(router)

    public_dir = Path(__file__).resolve().parent.parent / "public"
    if public_dir.exists():
        application.mount("/static", StaticFiles(directory=str(public_dir)), name="static")

        @application.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(public_dir / "index.html"))

    return application


app = create_app()
