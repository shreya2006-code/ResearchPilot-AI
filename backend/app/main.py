"""FastAPI application entrypoint for ResearchPilot AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.qa import router as qa_router
from app.api.retrieval import router as retrieval_router
from app.core.config import Settings, get_settings
from app.core.database import dispose_engine
from app.core.middleware import UploadSizeLimitMiddleware
from app.services.model_registry import close_shared_llm_providers


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown resources."""
    yield
    try:
        close_shared_llm_providers()
    finally:
        dispose_engine()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()
    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    application.add_middleware(
        UploadSizeLimitMiddleware,
        max_body_bytes=resolved_settings.max_upload_request_bytes,
    )
    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(retrieval_router)
    application.include_router(qa_router)
    return application


app = create_app()
