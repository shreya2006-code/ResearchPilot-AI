"""Dedicated local filesystem storage service for uploaded PDF documents."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.config import PROJECT_ROOT
from app.services.exceptions import (
    FileTooLargeError,
    InvalidDocumentError,
    StorageError,
)

logger = logging.getLogger(__name__)

PDF_MAGIC_HEADER = b"%PDF-"
MAX_FILENAME_LENGTH = 255


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata describing a validated PDF saved to local storage."""

    original_filename: str
    stored_filename: str
    absolute_path: Path
    storage_path: str
    file_size_bytes: int
    sha256_hash: str


def sanitize_original_filename(filename: str | None) -> str:
    """Validate and sanitize a user-provided PDF filename.

    Rejects empty names, control characters, path separators, path traversal
    sequences, overly long names, and non-PDF file extensions.
    """
    if filename is None:
        raise InvalidDocumentError("A filename is required for PDF uploads.")

    cleaned = filename.strip()
    if not cleaned:
        raise InvalidDocumentError("A filename is required for PDF uploads.")

    if any(ord(char) < 32 or ord(char) == 127 for char in cleaned):
        raise InvalidDocumentError("Filename contains invalid control characters.")

    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise InvalidDocumentError(
            "Filename must not contain path separators or traversal sequences."
        )

    if len(cleaned) > MAX_FILENAME_LENGTH:
        raise InvalidDocumentError(
            f"Filename exceeds maximum length of {MAX_FILENAME_LENGTH} characters."
        )

    parsed = Path(cleaned)
    if parsed.suffix.lower() != ".pdf" or not parsed.stem or parsed.stem in {".", ".."}:
        raise InvalidDocumentError("Only PDF files with a .pdf extension are supported.")

    return cleaned


class PDFStorageService:
    """Streams uploaded PDFs to UUID-named files under the configured upload directory."""

    def __init__(
        self,
        upload_dir: Path,
        max_upload_size_bytes: int,
        chunk_size_bytes: int = 64 * 1024,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self._upload_dir = upload_dir.resolve()
        self._max_upload_size_bytes = max_upload_size_bytes
        self._chunk_size_bytes = chunk_size_bytes
        self._project_root = project_root.resolve()

    @property
    def upload_dir(self) -> Path:
        """Return the resolved upload directory path."""
        return self._upload_dir

    def ensure_upload_dir(self) -> Path:
        """Create the upload directory safely if it does not already exist."""
        try:
            self._upload_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create upload directory (%s).", type(exc).__name__)
            raise StorageError("Unable to initialize document storage.") from exc
        return self._upload_dir

    def store_stream(
        self,
        stream: BinaryIO,
        original_filename: str | None,
    ) -> StoredFile:
        """Stream, validate, hash, and persist an uploaded PDF without full-file buffering.

        Validates filename safety, PDF extension, non-empty content, PDF magic bytes,
        and maximum file size incrementally while computing the SHA-256 digest.
        """
        sanitized_name = sanitize_original_filename(original_filename)
        upload_dir = self.ensure_upload_dir()

        stored_filename = f"{uuid.uuid4().hex}.pdf"
        final_path = self._resolve_confined_path(upload_dir / stored_filename)
        temp_path = self._resolve_confined_path(upload_dir / f"{stored_filename}.tmp")

        hasher = hashlib.sha256()
        total_bytes = 0
        header_buffer = bytearray()
        header_verified = False

        try:
            if hasattr(stream, "seekable") and stream.seekable():
                stream.seek(0)

            with temp_path.open("wb") as destination:
                while True:
                    chunk = stream.read(self._chunk_size_bytes)
                    if not chunk:
                        break

                    total_bytes += len(chunk)
                    if total_bytes > self._max_upload_size_bytes:
                        raise FileTooLargeError(self._max_upload_size_bytes)

                    if not header_verified:
                        needed = len(PDF_MAGIC_HEADER) - len(header_buffer)
                        header_buffer.extend(chunk[:needed])
                        if len(header_buffer) >= len(PDF_MAGIC_HEADER):
                            if bytes(header_buffer) != PDF_MAGIC_HEADER:
                                raise InvalidDocumentError(
                                    "Uploaded file is not a valid PDF (invalid file signature)."
                                )
                            header_verified = True

                    hasher.update(chunk)
                    destination.write(chunk)

            if total_bytes == 0:
                raise InvalidDocumentError("Uploaded file is empty.")

            if not header_verified:
                raise InvalidDocumentError(
                    "Uploaded file is not a valid PDF (invalid file signature)."
                )

            os.replace(temp_path, final_path)
        except (InvalidDocumentError, FileTooLargeError):
            self._safe_unlink(temp_path)
            raise
        except OSError as exc:
            self._safe_unlink(temp_path)
            self._safe_unlink(final_path)
            logger.error("Failed to store uploaded PDF (%s).", type(exc).__name__)
            raise StorageError("Failed to store the uploaded PDF file.") from exc
        except Exception:
            self._safe_unlink(temp_path)
            self._safe_unlink(final_path)
            raise

        return StoredFile(
            original_filename=sanitized_name,
            stored_filename=stored_filename,
            absolute_path=final_path,
            storage_path=self._to_storage_path(final_path, stored_filename),
            file_size_bytes=total_bytes,
            sha256_hash=hasher.hexdigest(),
        )

    def delete_file(self, file_path: Path) -> None:
        """Delete a file confined within the upload directory."""
        try:
            confined = self._resolve_confined_path(file_path)
        except StorageError:
            logger.warning("Refused to delete path outside configured upload directory.")
            return
        self._safe_unlink(confined)

    def _resolve_confined_path(self, candidate: Path) -> Path:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._upload_dir):
            raise StorageError("Resolved storage path escapes the upload directory.")
        return resolved

    def _to_storage_path(self, absolute_path: Path, fallback_filename: str) -> str:
        try:
            return absolute_path.relative_to(self._project_root).as_posix()
        except ValueError:
            return fallback_filename

    @staticmethod
    def _safe_unlink(file_path: Path) -> None:
        try:
            file_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "Failed to clean up temporary or stored file (%s).",
                type(exc).__name__,
            )
