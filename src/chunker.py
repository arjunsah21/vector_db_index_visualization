"""Text chunking using LangChain's RecursiveCharacterTextSplitter.

This provides intelligent chunking that respects document structure
(paragraphs, sentences, etc.) rather than splitting at arbitrary positions.
"""
from __future__ import annotations

from collections.abc import Iterable
import logging
from typing import Literal

logger = logging.getLogger(__name__)

# Separators optimized for different content types
SEPARATORS_DEFAULT = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
SEPARATORS_MARKDOWN = [
    "\n## ",  # H2 headers
    "\n### ",  # H3 headers
    "\n#### ",  # H4 headers
    "\n\n",  # Paragraphs
    "\n",  # Lines
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
]
SEPARATORS_CODE = [
    "\nclass ",
    "\ndef ",
    "\n\tdef ",
    "\n\n",
    "\n",
    " ",
    "",
]


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    content_type: Literal["text", "markdown", "code"] = "text",
) -> list[str]:
    """Split text into overlapping chunks using LangChain's RecursiveCharacterTextSplitter.
    
    This splitter tries to split on natural boundaries (paragraphs, sentences)
    before falling back to character splits.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of overlapping characters between chunks
        content_type: Type of content for optimized separators
        
    Returns:
        List of text chunks
    """
    logger.debug(
        "Chunking text length=%d chunk_size=%d overlap=%d type=%s",
        len(text),
        chunk_size,
        overlap,
        content_type,
    )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if not text or not text.strip():
        logger.debug("No text found for chunking")
        return []

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        logger.warning(
            "langchain-text-splitters not installed, falling back to simple chunking"
        )
        return _simple_chunk(text, chunk_size, overlap)

    # Select separators based on content type
    if content_type == "markdown":
        separators = SEPARATORS_MARKDOWN
    elif content_type == "code":
        separators = SEPARATORS_CODE
    else:
        separators = SEPARATORS_DEFAULT

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=separators,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_text(text)
    # Filter out empty chunks
    chunks = [c.strip() for c in chunks if c.strip()]
    logger.debug("Created %d chunks using RecursiveCharacterTextSplitter", len(chunks))
    return chunks


def _simple_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fallback simple character-based chunking."""
    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    logger.debug("Created %d chunks using simple chunking", len(chunks))
    return chunks


def chunk_texts(
    texts: Iterable[str],
    chunk_size: int = 800,
    overlap: int = 100,
    content_type: Literal["text", "markdown", "code"] = "text",
) -> list[str]:
    """Chunk multiple texts.
    
    Args:
        texts: Iterable of text strings
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of overlapping characters between chunks
        content_type: Type of content for optimized separators
        
    Returns:
        List of all chunks from all texts
    """
    chunks: list[str] = []
    text_count = 0
    for text in texts:
        text_count += 1
        chunks.extend(
            chunk_text(text, chunk_size=chunk_size, overlap=overlap, content_type=content_type)
        )
    logger.debug("Chunked %d texts into %d chunks", text_count, len(chunks))
    return chunks


def detect_content_type(filename: str) -> Literal["text", "markdown", "code"]:
    """Detect content type from filename for optimized chunking."""
    ext = filename.lower().split(".")[-1] if "." in filename else ""
    
    if ext in {"md", "markdown"}:
        return "markdown"
    elif ext in {"py", "js", "ts", "java", "cpp", "c", "go", "rs", "rb"}:
        return "code"
    else:
        return "text"
