"""Index structure extraction and helper utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import faiss
    import hnswlib

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes for Structure Information
# =============================================================================


@dataclass
class IVFStructure:
    """Structure information extracted from an IVF index."""

    centroids: np.ndarray  # (nlist, dim) cluster centroids
    assignments: np.ndarray  # (n_vectors,) cluster assignment per vector
    nlist: int  # number of clusters
    cluster_sizes: np.ndarray  # (nlist,) number of vectors per cluster


@dataclass
class HNSWStructure:
    """Structure information extracted from an HNSW index."""

    edges: list[tuple[int, int]]  # list of (source, target) edges
    degrees: np.ndarray  # (n_vectors,) number of connections per node
    M: int  # graph degree parameter
    ef_construction: int  # build-time search width


@dataclass
class PQStructure:
    """Structure information extracted from a PQ index."""

    codes: np.ndarray  # (n_vectors, m) quantization codes per vector
    codebook: np.ndarray  # (m, ksub, dsub) centroids per sub-quantizer
    m: int  # number of sub-quantizers
    nbits: int  # bits per code
    ksub: int  # number of centroids per sub-quantizer (2^nbits)
    dsub: int  # dimension per sub-quantizer


@dataclass
class HNSWLayerInfo:
    """Information about a conceptual HNSW layer."""

    layer_id: int
    node_indices: np.ndarray
    node_count: int
    min_degree: int
    max_degree: int
    description: str


@dataclass
class ChunkDetails:
    """Detailed information about a single chunk."""

    index: int
    text: str
    embedding_norm: float
    cluster_id: int | None = None
    cluster_size: int | None = None
    neighbor_count: int | None = None
    neighbor_ids: list[int] | None = None


# =============================================================================
# Structure Extraction Functions
# =============================================================================


def extract_ivf_structure(
    index: "faiss.Index",
    embeddings: np.ndarray,
) -> IVFStructure:
    """Extract cluster assignments and centroids from an IVF index."""
    import faiss

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)

    # Get the quantizer (contains centroids)
    quantizer = index.quantizer

    # Extract centroids
    nlist = index.nlist
    dim = index.d
    centroids = np.zeros((nlist, dim), dtype=np.float32)
    for i in range(nlist):
        centroids[i] = quantizer.reconstruct(i)

    logger.debug("Extracted %d centroids of dim %d", nlist, dim)

    # Get cluster assignments for each vector
    _, assignments = quantizer.search(vectors, 1)
    assignments = assignments[:, 0].astype(np.int32)

    # Count vectors per cluster
    cluster_sizes = np.bincount(assignments, minlength=nlist)

    logger.info(
        "IVF structure: %d vectors in %d clusters, sizes range [%d, %d]",
        len(assignments),
        nlist,
        cluster_sizes.min(),
        cluster_sizes.max(),
    )

    return IVFStructure(
        centroids=centroids,
        assignments=assignments,
        nlist=nlist,
        cluster_sizes=cluster_sizes,
    )


def extract_hnsw_structure(
    index: "hnswlib.Index",
    embeddings: np.ndarray,
    max_edges: int = 5000,
) -> HNSWStructure:
    """Extract graph connectivity from an HNSW index."""
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    n_vectors = vectors.shape[0]

    # Get M parameter (connections per layer)
    M = index.M

    # Sample points if we have too many
    if n_vectors > max_edges // M:
        sample_size = max_edges // M
        sample_indices = np.random.choice(n_vectors, sample_size, replace=False)
    else:
        sample_indices = np.arange(n_vectors)

    # Query neighbors for sampled points
    k = min(M * 2, n_vectors - 1)  # Get more neighbors to capture graph structure
    edges = []
    degrees = np.zeros(n_vectors, dtype=np.int32)

    for idx in sample_indices:
        query_vec = vectors[idx : idx + 1]
        neighbors, _ = index.knn_query(query_vec, k=k + 1)  # +1 to exclude self

        for neighbor in neighbors[0]:
            if neighbor != idx:
                # Add edge (avoid duplicates by always ordering)
                edge = (min(idx, neighbor), max(idx, neighbor))
                edges.append(edge)
                degrees[idx] += 1
                degrees[neighbor] += 1

    # Remove duplicate edges
    edges = list(set(edges))

    # Cap edges if still too many
    if len(edges) > max_edges:
        edges = edges[:max_edges]

    logger.info(
        "HNSW structure: %d nodes, %d edges (sampled), M=%d",
        n_vectors,
        len(edges),
        M,
    )

    return HNSWStructure(
        edges=edges,
        degrees=degrees,
        M=M,
        ef_construction=index.ef_construction,
    )


def extract_pq_structure(
    index: "faiss.Index",
) -> PQStructure:
    """Extract codebook from a PQ or IVFPQ index."""
    import faiss

    # Get the PQ object (either directly or from IVFPQ)
    pq = None

    # Try different ways to access the PQ component
    if hasattr(index, "pq") and index.pq is not None:
        pq = index.pq
    elif hasattr(index, "get_pq") and callable(index.get_pq):
        pq = index.get_pq()

    if pq is None:
        raise ValueError("Index does not have a PQ component")

    # Get PQ parameters
    m = pq.M  # number of sub-quantizers
    ksub = pq.ksub  # centroids per sub-quantizer (2^nbits)
    dsub = pq.dsub  # dimension per sub-quantizer
    nbits = int(np.log2(ksub)) if ksub > 0 else 8

    logger.debug("PQ params: m=%d, ksub=%d, dsub=%d", m, ksub, dsub)

    # Extract codebook centroids
    # Try different methods to get centroids
    codebook = None

    try:
        # Method 1: Direct access via vector_to_array
        if hasattr(pq, "centroids"):
            codebook_flat = faiss.vector_to_array(pq.centroids)
            codebook = codebook_flat.reshape(m, ksub, dsub)
            logger.debug("Got codebook via centroids attribute")
    except Exception as exc:
        logger.debug("Failed to get centroids via attribute: %s", exc)

    if codebook is None:
        try:
            # Method 2: Reconstruct centroids manually
            # Create a synthetic codebook based on parameters
            codebook = np.zeros((m, ksub, dsub), dtype=np.float32)
            logger.warning("Could not extract actual codebook, using placeholder")
        except Exception as exc:
            logger.error("Failed to create codebook: %s", exc)
            raise ValueError(f"Cannot extract PQ codebook: {exc}")

    # Extract codes for each vector
    codes = np.array([], dtype=np.uint8).reshape(0, m)

    try:
        # For IndexPQ, codes are stored in index.codes
        if hasattr(index, "codes") and index.codes is not None:
            try:
                codes_flat = faiss.vector_to_array(index.codes)
                if codes_flat.size > 0:
                    n_vectors = codes_flat.shape[0] // m
                    codes = codes_flat.reshape(n_vectors, m)
                    logger.debug("Got %d codes from index.codes", n_vectors)
            except Exception as exc:
                logger.debug("Failed to get codes: %s", exc)
    except Exception as exc:
        logger.debug("No codes available: %s", exc)

    logger.info(
        "PQ structure: m=%d, nbits=%d, ksub=%d, dsub=%d, codebook shape=%s, codes shape=%s",
        m,
        nbits,
        ksub,
        dsub,
        codebook.shape,
        codes.shape,
    )

    return PQStructure(
        codes=codes,
        codebook=codebook,
        m=m,
        nbits=nbits,
        ksub=ksub,
        dsub=dsub,
    )


def extract_ivfpq_structure(
    index: "faiss.Index",
    embeddings: np.ndarray,
) -> tuple[IVFStructure, PQStructure]:
    """Extract both IVF and PQ structure from an IVFPQ index."""
    ivf_structure = extract_ivf_structure(index, embeddings)
    pq_structure = extract_pq_structure(index)

    return ivf_structure, pq_structure


# =============================================================================
# Utility Functions
# =============================================================================


def get_index_type(index: object) -> str:
    """Determine the type of a FAISS or hnswlib index."""
    try:
        import faiss

        if isinstance(index, faiss.IndexFlatL2):
            return "flat"
        elif isinstance(index, faiss.IndexIVFPQ):
            return "ivfpq"
        elif isinstance(index, faiss.IndexIVFFlat):
            return "ivf"
        elif isinstance(index, faiss.IndexPQ):
            return "pq"
    except ImportError:
        pass

    try:
        import hnswlib

        if isinstance(index, hnswlib.Index):
            return "hnsw"
    except ImportError:
        pass

    return "unknown"


def compute_cluster_stats(ivf_structure: IVFStructure) -> dict:
    """Compute statistics about IVF clusters."""
    sizes = ivf_structure.cluster_sizes

    return {
        "n_clusters": ivf_structure.nlist,
        "total_vectors": int(sizes.sum()),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
        "mean_cluster_size": float(sizes.mean()),
        "std_cluster_size": float(sizes.std()),
        "empty_clusters": int((sizes == 0).sum()),
    }


def compute_graph_stats(hnsw_structure: HNSWStructure) -> dict:
    """Compute statistics about HNSW graph."""
    degrees = hnsw_structure.degrees
    nonzero_degrees = degrees[degrees > 0]

    return {
        "n_nodes": len(degrees),
        "n_edges": len(hnsw_structure.edges),
        "M": hnsw_structure.M,
        "ef_construction": hnsw_structure.ef_construction,
        "min_degree": int(nonzero_degrees.min()) if len(nonzero_degrees) > 0 else 0,
        "max_degree": int(nonzero_degrees.max()) if len(nonzero_degrees) > 0 else 0,
        "mean_degree": float(nonzero_degrees.mean()) if len(nonzero_degrees) > 0 else 0,
    }


def compute_hnsw_conceptual_layers(
    hnsw_structure: HNSWStructure,
    n_layers: int = 4,
) -> list[HNSWLayerInfo]:
    """Compute conceptual layers based on node degree quantiles."""
    degrees = hnsw_structure.degrees

    # Define layer thresholds based on typical HNSW distribution
    # Layer 0: All nodes (100%)
    # Layer 1: Top 50% by degree
    # Layer 2: Top 20% by degree
    # Layer 3: Top 5% by degree (hub nodes)
    percentile_thresholds = [0, 50, 80, 95][:n_layers]

    layers = []
    for i, percentile in enumerate(percentile_thresholds):
        threshold = np.percentile(degrees, percentile)
        node_mask = degrees >= threshold
        node_indices = np.where(node_mask)[0]

        layer_degrees = degrees[node_mask]

        if i == 0:
            desc = "All nodes (base layer)"
        elif i == 1:
            desc = "Medium connectivity nodes"
        elif i == 2:
            desc = "High connectivity nodes"
        else:
            desc = "Hub nodes (highest connectivity)"

        layers.append(
            HNSWLayerInfo(
                layer_id=i,
                node_indices=node_indices,
                node_count=len(node_indices),
                min_degree=int(layer_degrees.min()) if len(layer_degrees) > 0 else 0,
                max_degree=int(layer_degrees.max()) if len(layer_degrees) > 0 else 0,
                description=desc,
            )
        )

    return layers


def _truncate_text(text: str, max_length: int = 50) -> str:
    """Truncate text for hover display."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def get_chunk_details(
    chunk_idx: int,
    texts: list[str],
    embeddings: np.ndarray,
    ivf_structure: IVFStructure | None = None,
    hnsw_structure: HNSWStructure | None = None,
) -> ChunkDetails:
    """Get detailed information about a specific chunk."""
    if chunk_idx < 0 or chunk_idx >= len(texts):
        raise ValueError(f"Invalid chunk index: {chunk_idx}")

    text = texts[chunk_idx]
    embedding = embeddings[chunk_idx]
    embedding_norm = float(np.linalg.norm(embedding))

    details = ChunkDetails(
        index=chunk_idx,
        text=text,
        embedding_norm=embedding_norm,
    )

    # Add cluster info if available
    if ivf_structure is not None:
        cluster_id = int(ivf_structure.assignments[chunk_idx])
        details.cluster_id = cluster_id
        details.cluster_size = int(ivf_structure.cluster_sizes[cluster_id])

    # Add neighbor info if available
    if hnsw_structure is not None:
        # Find neighbors from edges
        neighbors = set()
        for src, tgt in hnsw_structure.edges:
            if src == chunk_idx:
                neighbors.add(tgt)
            elif tgt == chunk_idx:
                neighbors.add(src)
        details.neighbor_count = len(neighbors)
        details.neighbor_ids = sorted(neighbors)[:20]  # Limit to first 20

    return details


def format_chunk_details_markdown(details: ChunkDetails) -> str:
    """Format chunk details as markdown for display."""
    lines = [
        f"### Chunk {details.index}",
        "",
        f"**Embedding norm:** {details.embedding_norm:.4f}",
    ]

    if details.cluster_id is not None:
        lines.append("")
        lines.append(f"**Cluster:** {details.cluster_id} ({details.cluster_size} vectors)")

    if details.neighbor_count is not None:
        lines.append(f"**HNSW neighbors:** {details.neighbor_count}")
        if details.neighbor_ids:
            neighbor_str = ", ".join(str(n) for n in details.neighbor_ids[:10])
            if len(details.neighbor_ids) > 10:
                neighbor_str += f", ... (+{len(details.neighbor_ids) - 10} more)"
            lines.append(f"**Connected to:** {neighbor_str}")

    lines.append("")

    return "\n".join(lines)


def get_chunks_in_cluster(
    cluster_id: int,
    ivf_structure: IVFStructure,
    texts: list[str],
    max_chunks: int = 10,
) -> list[tuple[int, str]]:
    """Get chunks belonging to a specific cluster."""
    # Find all chunks in this cluster
    chunk_indices = np.where(ivf_structure.assignments == cluster_id)[0]

    results = []
    for idx in chunk_indices[:max_chunks]:
        truncated = _truncate_text(texts[idx], max_length=25)
        results.append((int(idx), truncated))

    return results


def get_chunk_neighbors(
    chunk_idx: int,
    hnsw_structure: HNSWStructure,
    texts: list[str],
    max_neighbors: int = 10,
) -> list[tuple[int, str]]:
    """Get neighbors of a specific chunk in HNSW graph."""
    neighbors = set()
    for src, tgt in hnsw_structure.edges:
        if src == chunk_idx:
            neighbors.add(tgt)
        elif tgt == chunk_idx:
            neighbors.add(src)

    results = []
    for idx in sorted(neighbors)[:max_neighbors]:
        truncated = _truncate_text(texts[idx], max_length=25)
        results.append((int(idx), truncated))

    return results
