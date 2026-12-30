"""Pure ASGI security middleware for ResearchPilot AI."""

from __future__ import annotations

import logging
from collections.abc import Collection

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.schemas import APIErrorResponse

logger = logging.getLogger(__name__)

DEFAULT_UPLOAD_PATH = "/api/v1/documents/upload"


class _RequestBodyTooLarge(Exception):
    """Internal sentinel raised when streamed request bytes exceed the body cap."""


def _normalize_path(path: str) -> str:
    stripped = path.rstrip("/")
    return stripped if stripped else "/"


class UploadSizeLimitMiddleware:
    """Pure ASGI middleware enforcing raw HTTP request-body limits on PDF uploads.

    Rejects oversized uploads at the ASGI boundary before Starlette's
    ``MultiPartParser`` can spool unbounded request bodies to OS temporary disk:

    - Fast-fails invalid/negative/conflicting ``Content-Length`` headers with HTTP 400.
    - Fast-fails oversized ``Content-Length`` headers with HTTP 413 without reading
      any request body or invoking multipart parsing.
    - Counts streamed ``http.request`` body chunks incrementally for chunked
      transfer-encoding or omitted/understated ``Content-Length`` headers, aborting
      immediately upon crossing ``max_body_bytes`` so Starlette closes any
      temporary spool file and returns a sanitized HTTP 413 JSON response.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        protected_paths: Collection[str] = (DEFAULT_UPLOAD_PATH,),
        protected_methods: Collection[str] = ("POST",),
    ) -> None:
        if (
            isinstance(max_body_bytes, bool)
            or not isinstance(max_body_bytes, int)
            or max_body_bytes < 1
        ):
            raise ValueError("max_body_bytes must be a positive integer.")

        self.app = app
        self._max_body_bytes = max_body_bytes
        self._protected_paths = frozenset(_normalize_path(p) for p in protected_paths)
        self._protected_methods = frozenset(m.upper() for m in protected_methods)

    @property
    def max_body_bytes(self) -> int:
        return self._max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "")).upper()
        path = _normalize_path(str(scope.get("path", "")))
        if method not in self._protected_methods or path not in self._protected_paths:
            await self.app(scope, receive, send)
            return

        # 1. Inspect Content-Length headers before touching the body or multipart parser.
        content_length, invalid_header = self._parse_content_length(scope)
        if invalid_header:
            logger.warning("Rejected upload with invalid Content-Length header.")
            await self._send_error(
                scope,
                receive,
                send,
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Content-Length header.",
                error_code="invalid_request",
            )
            return

        if content_length is not None and content_length > self._max_body_bytes:
            logger.warning("Rejected upload exceeding maximum request body size via Content-Length.")
            await self._send_error(
                scope,
                receive,
                send,
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Request body exceeds the maximum allowed upload size of "
                    f"{self._max_body_bytes} bytes."
                ),
                error_code="file_too_large",
            )
            return

        # 2. Enforce incremental byte cap on streamed ASGI body chunks.
        bytes_received = 0
        body_too_large = False
        response_started = False

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if body_too_large:
                # Suppress any generic 400 body-parsing response produced by
                # FastAPI after our streaming guard aborted receive().
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        async def guarded_receive() -> Message:
            nonlocal bytes_received, body_too_large
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if body:
                    bytes_received += len(body)
                    if bytes_received > self._max_body_bytes:
                        body_too_large = True
                        raise _RequestBodyTooLarge()
            return message

        try:
            await self.app(scope, guarded_receive, guarded_send)
        except _RequestBodyTooLarge:
            pass

        if body_too_large and not response_started:
            logger.warning("Aborted streamed upload exceeding maximum request body size.")
            await self._send_error(
                scope,
                receive,
                send,
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Request body exceeds the maximum allowed upload size of "
                    f"{self._max_body_bytes} bytes."
                ),
                error_code="file_too_large",
            )

    @staticmethod
    def _parse_content_length(scope: Scope) -> tuple[int | None, bool]:
        """Parse and validate all Content-Length headers from an ASGI scope.

        Returns ``(parsed_length, is_invalid)``. Rejects non-ASCII, non-digit,
        negative, empty, or conflicting duplicate Content-Length values.
        """
        parsed_values: list[int] = []
        for raw_name, raw_value in scope.get("headers", ()):
            if raw_name.lower() != b"content-length":
                continue
            try:
                text_value = raw_value.decode("ascii").strip()
            except UnicodeDecodeError:
                return None, True
            if not text_value or not text_value.isascii() or not text_value.isdigit():
                return None, True
            parsed_values.append(int(text_value))

        if not parsed_values:
            return None, False
        if len(set(parsed_values)) != 1:
            return None, True
        return parsed_values[0], False

    @staticmethod
    async def _send_error(
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        status_code: int,
        detail: str,
        error_code: str,
    ) -> None:
        payload = APIErrorResponse(detail=detail, error_code=error_code)
        response = JSONResponse(
            status_code=status_code,
            content=payload.model_dump(mode="json", exclude_none=True),
        )
        await response(scope, receive, send)
