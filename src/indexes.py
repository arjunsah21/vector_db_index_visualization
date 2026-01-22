from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import sys
from typing import Literal, Tuple

import numpy as np

import faiss
import hnswlib

IndexType = Literal["flat", "ivf", "pq", "ivfpq"]
logger = logging.getLogger(__name__)

# Fix FAISS segfaults on macOS by forcing single-threaded mode
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        faiss.omp_set_num_threads(1)
        logger.debug("Set FAISS to single-threaded mode on macOS")
    except Exception:
        pass


@dataclass(slots=True)
class IndexSearchResult:
    distances: np.ndarray
    indices: np.ndarray


def _as_float32_matrix(vectors: np.ndarray) -> np.ndarray:
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2D array")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def _require_non_empty(vectors: np.ndarray) -> None:
    if vectors.shape[0] == 0:
        raise ValueError("vectors must be non-empty to build an index")


def _require_dim_multiple(dim: int, m: int, name: str) -> None:
    if dim % m != 0:
        raise ValueError(f"{name} requires dim % m == 0 (dim={dim}, m={m})")


def build_faiss_index(
    index_type: IndexType,
    embeddings: np.ndarray,
    *,
    nlist: int = 64,
    m: int = 8,
    nbits: int = 8,
    nprobe: int | None = None,
) -> faiss.Index:
    vectors = _as_float32_matrix(embeddings)
    _require_non_empty(vectors)

    dim = vectors.shape[1]
    nlist = max(1, min(int(nlist), vectors.shape[0]))
    logger.debug(
        "Building FAISS index type=%s dim=%d nlist=%d m=%d nbits=%d",
        index_type,
        dim,
        nlist,
        m,
        nbits,
    )
    if index_type == "flat":
        index: faiss.Index = faiss.IndexFlatL2(dim)
        index.add(vectors)
        return index

    if index_type == "ivf":
        min_points_per_centroid = 39
        if vectors.shape[0] < nlist * min_points_per_centroid:
            logger.warning(
                "IVF training may be unstable (need >= %d points, have %d)",
                nlist * min_points_per_centroid,
                vectors.shape[0],
            )
        max_centroids = max(1, vectors.shape[0] // 10)
        if nlist > max_centroids:
            logger.warning(
                "Reducing IVF nlist from %d to %d due to small dataset",
                nlist,
                max_centroids,
            )
            nlist = max_centroids
        # Force single-threaded on macOS to avoid segfaults
        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
        logger.debug("Training IVF index with %d vectors, nlist=%d", vectors.shape[0], nlist)
        index.train(vectors)
        index.add(vectors)
        if nprobe is not None:
            index.nprobe = nprobe
        return index

    if index_type == "pq":
        _require_dim_multiple(dim, m, "IndexPQ")
        # Force single-threaded on macOS to avoid segfaults
        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        index = faiss.IndexPQ(dim, m, nbits)
        logger.debug("Training PQ index with %d vectors, m=%d, nbits=%d", vectors.shape[0], m, nbits)
        index.train(vectors)
        index.add(vectors)
        return index

    if index_type == "ivfpq":
        _require_dim_multiple(dim, m, "IndexIVFPQ")
        min_points_per_centroid = 39
        if vectors.shape[0] < nlist * min_points_per_centroid:
            logger.warning(
                "IVFPQ training may be unstable (need >= %d points, have %d)",
                nlist * min_points_per_centroid,
                vectors.shape[0],
            )
        max_centroids = max(1, vectors.shape[0] // 10)
        if nlist > max_centroids:
            logger.warning(
                "Reducing IVFPQ nlist from %d to %d due to small dataset",
                nlist,
                max_centroids,
            )
            nlist = max_centroids
        # Force single-threaded on macOS to avoid segfaults
        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits)
        logger.debug("Training IVFPQ index with %d vectors, nlist=%d, m=%d", vectors.shape[0], nlist, m)
        index.train(vectors)
        index.add(vectors)
        if nprobe is not None:
            index.nprobe = nprobe
        return index

    raise ValueError(f"Unknown index_type: {index_type}")


def search_faiss(
    index: faiss.Index, query_vectors: np.ndarray, k: int, *, nprobe: int | None = None
) -> IndexSearchResult:
    queries = _as_float32_matrix(query_vectors)
    if nprobe is not None and hasattr(index, "nprobe"):
        index.nprobe = nprobe
    distances, indices = index.search(queries, k)
    logger.debug("FAISS search k=%d queries=%d", k, queries.shape[0])
    return IndexSearchResult(distances=distances, indices=indices)


def build_hnsw_index(
    embeddings: np.ndarray,
    *,
    m: int = 16,
    ef_construction: int = 200,
    ef_search: int = 50,
    ids: np.ndarray | None = None,
) -> hnswlib.Index:
    vectors = _as_float32_matrix(embeddings)
    _require_non_empty(vectors)

    dim = vectors.shape[1]
    logger.debug(
        "Building HNSW index dim=%d m=%d efc=%d efs=%d",
        dim,
        m,
        ef_construction,
        ef_search,
    )
    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(
        max_elements=vectors.shape[0],
        ef_construction=ef_construction,
        M=m,
    )
    if ids is None:
        ids = np.arange(vectors.shape[0], dtype=np.int64)
    index.add_items(vectors, ids)
    index.set_ef(ef_search)
    return index


def search_hnsw(
    index: hnswlib.Index, query_vectors: np.ndarray, k: int
) -> IndexSearchResult:
    queries = _as_float32_matrix(query_vectors)
    indices, distances = index.knn_query(queries, k=k)
    logger.debug("HNSW search k=%d queries=%d", k, queries.shape[0])
    return IndexSearchResult(distances=distances, indices=indices)


def build_index(
    index_type: IndexType | Literal["hnsw"],
    embeddings: np.ndarray,
    *,
    nlist: int = 64,
    m: int = 8,
    nbits: int = 8,
    nprobe: int | None = None,
    ef_construction: int = 200,
    ef_search: int = 50,
) -> Tuple[object, str]:
    if index_type == "hnsw":
        return (
            build_hnsw_index(
                embeddings,
                m=max(2, m),
                ef_construction=ef_construction,
                ef_search=ef_search,
            ),
            "hnsw",
        )
    return (
        build_faiss_index(
            index_type,
            embeddings,
            nlist=nlist,
            m=m,
            nbits=nbits,
            nprobe=nprobe,
        ),
        "faiss",
    )


def search_index(
    backend: str,
    index: object,
    query_vectors: np.ndarray,
    k: int,
    *,
    nprobe: int | None = None,
) -> IndexSearchResult:
    if backend == "hnsw":
        return search_hnsw(index, query_vectors, k)
    if backend == "faiss":
        return search_faiss(index, query_vectors, k, nprobe=nprobe)
    raise ValueError(f"Unknown backend: {backend}")
