"""Document loaders for PDF, DOCX, TXT, and Markdown files.

Uses unstructured for complex documents (PDFs with images/formulas) and 
falls back to simpler parsers when needed.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Document:
    """A loaded document with text content and metadata."""

    content: str
    source: str
    file_type: str


def load_text(file: BinaryIO | Path, source: str = "unknown") -> Document:
    """Load plain text file."""
    logger.debug("Loading text file: %s", source)
    if isinstance(file, Path):
        content = file.read_text(encoding="utf-8")
    else:
        content = file.read().decode("utf-8", errors="ignore")
    logger.info("Loaded text file %s (%d chars)", source, len(content))
    return Document(content=content, source=source, file_type="txt")


def load_markdown(file: BinaryIO | Path, source: str = "unknown") -> Document:
    """Load markdown file, preserving structure for chunking."""
    logger.debug("Loading markdown file: %s", source)
    if isinstance(file, Path):
        content = file.read_text(encoding="utf-8")
    else:
        content = file.read().decode("utf-8", errors="ignore")
    logger.info("Loaded markdown file %s (%d chars)", source, len(content))
    return Document(content=content, source=source, file_type="md")


def load_docx(file: BinaryIO | Path, source: str = "unknown") -> Document:
    """Load DOCX file using python-docx."""
    logger.debug("Loading DOCX file: %s", source)
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for DOCX support. "
            "Install with: poetry add python-docx"
        ) from exc

    if isinstance(file, Path):
        doc = DocxDocument(str(file))
    else:
        doc = DocxDocument(file)

    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)

    content = "\n\n".join(paragraphs)
    logger.info("Loaded DOCX file %s (%d chars, %d paragraphs)", source, len(content), len(paragraphs))
    return Document(content=content, source=source, file_type="docx")


def load_pdf(file: BinaryIO | Path, source: str = "unknown") -> Document:
    """Load PDF file using PyMuPDF (fitz) with fallback to unstructured.
    
    Handles text, images with OCR, diagrams, and formulas.
    """
    logger.debug("Loading PDF file: %s", source)

    # Try PyMuPDF first (faster, handles most PDFs well)
    try:
        import fitz  # PyMuPDF

        if isinstance(file, Path):
            doc = fitz.open(str(file))
        else:
            file_bytes = file.read()
            doc = fitz.open(stream=file_bytes, filetype="pdf")

        text_parts = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                text_parts.append(f"[Page {page_num + 1}]\n{text}")

        doc.close()

        if text_parts:
            content = "\n\n".join(text_parts)
            logger.info(
                "Loaded PDF file %s with PyMuPDF (%d chars, %d pages)",
                source,
                len(content),
                len(text_parts),
            )
            return Document(content=content, source=source, file_type="pdf")

        logger.warning("PyMuPDF extracted no text from %s, trying unstructured", source)

    except ImportError:
        logger.warning("PyMuPDF not available, trying unstructured")
    except Exception as exc:
        logger.warning("PyMuPDF failed for %s: %s, trying unstructured", source, exc)

    # Fallback to unstructured (better for scanned PDFs, images, complex layouts)
    try:
        from unstructured.partition.pdf import partition_pdf

        if isinstance(file, Path):
            elements = partition_pdf(filename=str(file))
        else:
            # Reset file position if it was read by PyMuPDF
            if hasattr(file, "seek"):
                file.seek(0)
            file_bytes = file.read()
            elements = partition_pdf(file=io.BytesIO(file_bytes))

        text_parts = [str(el) for el in elements if str(el).strip()]
        content = "\n\n".join(text_parts)
        logger.info(
            "Loaded PDF file %s with unstructured (%d chars, %d elements)",
            source,
            len(content),
            len(text_parts),
        )
        return Document(content=content, source=source, file_type="pdf")

    except ImportError as exc:
        raise ImportError(
            "unstructured[pdf] is required for PDF support. "
            "Install with: poetry add 'unstructured[pdf]'"
        ) from exc
    except Exception as exc:
        logger.error("Failed to load PDF %s: %s", source, exc)
        raise ValueError(f"Failed to load PDF {source}: {exc}") from exc


def load_document(file: BinaryIO | Path, filename: str) -> Document:
    """Load a document based on its file extension.
    
    Supports: .txt, .md, .markdown, .docx, .pdf
    """
    ext = Path(filename).suffix.lower()
    source = filename

    if ext in {".txt", ".text"}:
        return load_text(file, source)
    elif ext in {".md", ".markdown"}:
        return load_markdown(file, source)
    elif ext == ".docx":
        return load_docx(file, source)
    elif ext == ".pdf":
        return load_pdf(file, source)
    else:
        # Try as plain text
        logger.warning("Unknown file type %s, treating as plain text", ext)
        return load_text(file, source)


def load_documents(files: list[tuple[BinaryIO | Path, str]]) -> list[Document]:
    """Load multiple documents.
    
    Args:
        files: List of (file_handle_or_path, filename) tuples
        
    Returns:
        List of loaded Document objects
    """
    documents = []
    for file, filename in files:
        try:
            doc = load_document(file, filename)
            documents.append(doc)
        except Exception as exc:
            logger.error("Failed to load %s: %s", filename, exc)
            # Continue with other files
    return documents
