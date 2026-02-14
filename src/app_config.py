from __future__ import annotations

from pathlib import Path

DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "dummy.txt"
SUPPORTED_EXTENSIONS = ["txt", "md", "markdown", "pdf", "docx"]
STORE_EMBEDDINGS_PATH = DATA_DIR / "vector_store_embeddings.npy"
STORE_TEXTS_PATH = DATA_DIR / "vector_store_texts.json"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
