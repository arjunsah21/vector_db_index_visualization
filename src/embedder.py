from __future__ import annotations

from functools import lru_cache
import logging

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    logger.debug("Loading embedding model %s", MODEL_NAME)
    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    logger.debug("Embedding %d texts", len(texts))
    model = _get_model()
    if not texts:
        dim = model.get_sentence_embedding_dimension()
        logger.debug("No texts provided; returning empty array with dim=%d", dim)
        return np.empty((0, dim), dtype=np.float32)

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    output = np.asarray(embeddings, dtype=np.float32)
    logger.debug("Embedding output shape=%s", output.shape)
    return output
