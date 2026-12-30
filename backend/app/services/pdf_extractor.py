"""PyMuPDF-based PDF validation and page-level text extraction service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.services.exceptions import (
    DocumentLimitExceededError,
    InvalidDocumentError,
    NoExtractableTextError,
    PDFExtractionError,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_PDF_PAGES = 500
DEFAULT_MAX_PDF_PAGE_CHARS = 200_000
DEFAULT_MAX_PDF_EXTRACTED_CHARS = 5_000_000


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Text content and character count extracted from a single 1-indexed PDF page."""

    page_number: int
    extracted_text: str
    char_count: int


@dataclass(frozen=True, slots=True)
class PDFExtractionResult:
    """Structured result of extracting text across all pages of a PDF."""

    page_count: int
    pages: tuple[ExtractedPage, ...]
    total_char_count: int
    has_extractable_text: bool


class PyMuPDFExtractor:
    """Validates PDF structure and extracts page-level text using PyMuPDF."""

    def __init__(
        self,
        *,
        max_pages: int = DEFAULT_MAX_PDF_PAGES,
        max_page_chars: int = DEFAULT_MAX_PDF_PAGE_CHARS,
        max_total_chars: int = DEFAULT_MAX_PDF_EXTRACTED_CHARS,
    ) -> None:
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("max_pages must be an integer >= 1.")
        if (
            isinstance(max_page_chars, bool)
            or not isinstance(max_page_chars, int)
            or max_page_chars < 1
        ):
            raise ValueError("max_page_chars must be an integer >= 1.")
        if (
            isinstance(max_total_chars, bool)
            or not isinstance(max_total_chars, int)
            or max_total_chars < max_page_chars
        ):
            raise ValueError("max_total_chars must be an integer >= max_page_chars.")

        self._max_pages = max_pages
        self._max_page_chars = max_page_chars
        self._max_total_chars = max_total_chars

    @property
    def max_pages(self) -> int:
        return self._max_pages

    @property
    def max_page_chars(self) -> int:
        return self._max_page_chars

    @property
    def max_total_chars(self) -> int:
        return self._max_total_chars

    def validate_pdf(self, file_path: Path) -> int:
        """Verify that PyMuPDF can open the file as a readable, non-empty PDF within page limits.

        Returns the page count on success. Raises ``DocumentLimitExceededError`` if
        the page count exceeds ``max_pages``, or ``InvalidDocumentError`` if the
        PDF is corrupted, malformed, password-protected, or contains zero pages.
        """
        validation_error: str | None = None
        limit_error: DocumentLimitExceededError | None = None
        try:
            with pymupdf.open(file_path, filetype="pdf") as pdf_doc:
                if not pdf_doc.is_pdf:
                    validation_error = "Uploaded file is not a valid PDF document."
                elif pdf_doc.needs_pass:
                    validation_error = "Password-protected PDFs are not supported."
                elif pdf_doc.page_count < 1:
                    validation_error = "Uploaded PDF contains no pages."
                elif pdf_doc.page_count > self._max_pages:
                    actual_pages = int(pdf_doc.page_count)
                    limit_error = DocumentLimitExceededError(
                        f"Uploaded PDF has {actual_pages} pages, which exceeds the "
                        f"maximum allowed limit of {self._max_pages} pages.",
                        limit_name="max_pdf_pages",
                        limit_value=self._max_pages,
                        actual_value=actual_pages,
                    )
                else:
                    return int(pdf_doc.page_count)
        except (
            pymupdf.FileDataError,
            pymupdf.EmptyFileError,
            RuntimeError,
            ValueError,
        ) as exc:
            logger.warning("PDF validation failed (%s).", type(exc).__name__)
            # Raise outside the except block so CPython immediately releases
            # PyMuPDF's exception frame and closes any OS file handle (Windows).
            validation_error = "Uploaded PDF is corrupted or cannot be opened."

        if limit_error is not None:
            raise limit_error

        raise InvalidDocumentError(
            validation_error or "Uploaded PDF is corrupted or cannot be opened."
        )

    def extract_pages(self, file_path: Path) -> PDFExtractionResult:
        """Extract text from every page of a PDF preserving 1-based page ordering.

        Enforces ``max_pages``, ``max_page_chars``, and ``max_total_chars``
        incrementally, stopping immediately when any limit is exceeded without
        extracting remaining pages or returning partial results.

        Pages without text are preserved with empty text and ``char_count = 0``.
        If the entire document contains no extractable text (for example, a
        scanned image-only PDF), raises ``NoExtractableTextError``.
        """
        validation_error: str | None = None
        extraction_error: str | None = None
        limit_error: DocumentLimitExceededError | None = None
        extracted_pages: list[ExtractedPage] = []
        running_total_chars = 0

        try:
            with pymupdf.open(file_path, filetype="pdf") as pdf_doc:
                if not pdf_doc.is_pdf:
                    validation_error = "Uploaded file is not a valid PDF document."
                elif pdf_doc.needs_pass:
                    validation_error = "Password-protected PDFs are not supported."
                elif pdf_doc.page_count < 1:
                    validation_error = "Uploaded PDF contains no pages."
                elif pdf_doc.page_count > self._max_pages:
                    actual_pages = int(pdf_doc.page_count)
                    limit_error = DocumentLimitExceededError(
                        f"Uploaded PDF has {actual_pages} pages, which exceeds the "
                        f"maximum allowed limit of {self._max_pages} pages.",
                        limit_name="max_pdf_pages",
                        limit_value=self._max_pages,
                        actual_value=actual_pages,
                    )
                else:
                    for page_number, page in enumerate(pdf_doc, start=1):
                        if page_number > self._max_pages:
                            limit_error = DocumentLimitExceededError(
                                f"Uploaded PDF exceeds the maximum allowed limit of "
                                f"{self._max_pages} pages.",
                                limit_name="max_pdf_pages",
                                limit_value=self._max_pages,
                                actual_value=page_number,
                                page_number=page_number,
                            )
                            break

                        raw_text = page.get_text("text") or ""
                        # Strip embedded NUL bytes that PostgreSQL TEXT columns reject.
                        cleaned_text = raw_text.replace("\x00", "")
                        page_char_count = len(cleaned_text)

                        if page_char_count > self._max_page_chars:
                            limit_error = DocumentLimitExceededError(
                                f"Page {page_number} extracted text ({page_char_count} characters) "
                                f"exceeds the maximum allowed limit of {self._max_page_chars} "
                                f"characters per page.",
                                limit_name="max_pdf_page_chars",
                                limit_value=self._max_page_chars,
                                actual_value=page_char_count,
                                page_number=page_number,
                            )
                            break

                        running_total_chars += page_char_count
                        if running_total_chars > self._max_total_chars:
                            limit_error = DocumentLimitExceededError(
                                f"Extracted document text exceeds the maximum allowed limit "
                                f"of {self._max_total_chars} characters (exceeded on page {page_number}).",
                                limit_name="max_pdf_extracted_chars",
                                limit_value=self._max_total_chars,
                                actual_value=running_total_chars,
                                page_number=page_number,
                            )
                            break

                        extracted_pages.append(
                            ExtractedPage(
                                page_number=page_number,
                                extracted_text=cleaned_text,
                                char_count=page_char_count,
                            )
                        )
        except (
            pymupdf.FileDataError,
            pymupdf.EmptyFileError,
            RuntimeError,
            ValueError,
        ) as exc:
            logger.warning("PDF text extraction failed (%s).", type(exc).__name__)
            extraction_error = "Failed to extract text from the uploaded PDF."

        if limit_error is not None:
            raise limit_error
        if validation_error is not None:
            raise InvalidDocumentError(validation_error)
        if extraction_error is not None:
            raise PDFExtractionError(extraction_error)

        has_text = any(page.extracted_text.strip() for page in extracted_pages)
        if not has_text:
            raise NoExtractableTextError(page_count=len(extracted_pages))

        return PDFExtractionResult(
            page_count=len(extracted_pages),
            pages=tuple(extracted_pages),
            total_char_count=running_total_chars,
            has_extractable_text=True,
        )
