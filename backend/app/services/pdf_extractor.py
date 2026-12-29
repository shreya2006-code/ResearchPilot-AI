"""PyMuPDF-based PDF validation and page-level text extraction service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.services.exceptions import (
    InvalidDocumentError,
    NoExtractableTextError,
    PDFExtractionError,
)

logger = logging.getLogger(__name__)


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

    def validate_pdf(self, file_path: Path) -> int:
        """Verify that PyMuPDF can open the file as a readable, non-empty PDF.

        Returns the page count on success. Raises ``InvalidDocumentError`` if the
        PDF is corrupted, malformed, password-protected, or contains zero pages.
        """
        validation_error: str | None = None
        try:
            with pymupdf.open(file_path, filetype="pdf") as pdf_doc:
                if not pdf_doc.is_pdf:
                    validation_error = "Uploaded file is not a valid PDF document."
                elif pdf_doc.needs_pass:
                    validation_error = "Password-protected PDFs are not supported."
                elif pdf_doc.page_count < 1:
                    validation_error = "Uploaded PDF contains no pages."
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

        raise InvalidDocumentError(
            validation_error or "Uploaded PDF is corrupted or cannot be opened."
        )

    def extract_pages(self, file_path: Path) -> PDFExtractionResult:
        """Extract text from every page of a PDF preserving 1-based page ordering.

        Pages without text are preserved with empty text and ``char_count = 0``.
        If the entire document contains no extractable text (for example, a
        scanned image-only PDF), raises ``NoExtractableTextError``.
        """
        validation_error: str | None = None
        extraction_error: str | None = None
        extracted_pages: list[ExtractedPage] = []

        try:
            with pymupdf.open(file_path, filetype="pdf") as pdf_doc:
                if not pdf_doc.is_pdf:
                    validation_error = "Uploaded file is not a valid PDF document."
                elif pdf_doc.needs_pass:
                    validation_error = "Password-protected PDFs are not supported."
                elif pdf_doc.page_count < 1:
                    validation_error = "Uploaded PDF contains no pages."
                else:
                    for page_number, page in enumerate(pdf_doc, start=1):
                        raw_text = page.get_text("text") or ""
                        # Strip embedded NUL bytes that PostgreSQL TEXT columns reject.
                        cleaned_text = raw_text.replace("\x00", "")
                        extracted_pages.append(
                            ExtractedPage(
                                page_number=page_number,
                                extracted_text=cleaned_text,
                                char_count=len(cleaned_text),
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

        if validation_error is not None:
            raise InvalidDocumentError(validation_error)
        if extraction_error is not None:
            raise PDFExtractionError(extraction_error)

        total_chars = sum(page.char_count for page in extracted_pages)
        has_text = any(page.extracted_text.strip() for page in extracted_pages)
        if not has_text:
            raise NoExtractableTextError(page_count=len(extracted_pages))

        return PDFExtractionResult(
            page_count=len(extracted_pages),
            pages=tuple(extracted_pages),
            total_char_count=total_chars,
            has_extractable_text=True,
        )
