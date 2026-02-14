from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from src.app_config import STORE_EMBEDDINGS_PATH, STORE_TEXTS_PATH


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def save_store(chunks: list[str], embeddings: np.ndarray) -> None:
    STORE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(STORE_EMBEDDINGS_PATH, embeddings)
    with STORE_TEXTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(chunks, handle, ensure_ascii=True, indent=2)


def load_store() -> tuple[list[str], np.ndarray] | None:
    if not STORE_EMBEDDINGS_PATH.exists() or not STORE_TEXTS_PATH.exists():
        return None
    embeddings = np.load(STORE_EMBEDDINGS_PATH)
    with STORE_TEXTS_PATH.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    if not isinstance(chunks, list):
        return None
    return chunks, np.asarray(embeddings, dtype=np.float32)
