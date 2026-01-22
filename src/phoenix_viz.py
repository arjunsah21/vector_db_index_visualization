from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PhoenixLaunchResult:
    session: object | None
    url: str | None
    error: str | None


@dataclass(slots=True)
class SearchResult:
    """Search result for Phoenix visualization."""

    indices: list[int]
    distances: list[float]


@dataclass
class QueryRecord:
    """A query with its embedding and search results."""
    
    text: str
    embedding: np.ndarray
    search_result: SearchResult
    
    def __hash__(self):
        return hash(self.text)


def launch_phoenix_multi_query(
    embeddings: np.ndarray,
    texts: Iterable[str],
    queries: list[QueryRecord],
    *,
    project_name: str = "vector-indexing",
) -> PhoenixLaunchResult:
    """Launch Phoenix with corpus embeddings and multiple queries with retrieval links.
    
    Each query will be shown with its connections to retrieved documents.
    """
    try:
        import phoenix as px
    except Exception as exc:
        logger.exception("Phoenix import failed")
        return PhoenixLaunchResult(None, None, f"Phoenix import failed: {exc}")

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        logger.error("Invalid embeddings for Phoenix: shape=%s", vectors.shape)
        return PhoenixLaunchResult(None, None, "Embeddings are empty or invalid.")

    text_list = list(texts)

    # Build corpus dataset with document IDs
    corpus_df = pd.DataFrame(
        {
            "document_id": [f"doc_{i}" for i in range(len(text_list))],
            "text": text_list,
            "embedding": list(vectors),
        }
    )

    if queries:
        # Build query dataset with all queries and their retrieval info
        query_rows = []
        for i, q in enumerate(queries):
            query_vec = np.asarray(q.embedding, dtype=np.float32).reshape(-1)
            if query_vec.shape[0] != vectors.shape[1]:
                logger.warning("Query %d has wrong dimension, skipping", i)
                continue
            
            retrieved_ids = [f"doc_{idx}" for idx in q.search_result.indices if idx >= 0]
            retrieved_scores = [
                float(d) for idx, d in zip(q.search_result.indices, q.search_result.distances)
                if idx >= 0
            ]
            
            query_rows.append({
                "query_id": f"query_{i}",
                "query_text": q.text,
                "query_embedding": query_vec,
                "retrieved_document_ids": retrieved_ids,
                "retrieval_scores": retrieved_scores,
            })

        if query_rows:
            query_df = pd.DataFrame(query_rows)

            try:
                logger.info(
                    "Launching Phoenix with corpus=%d, %d queries",
                    len(corpus_df),
                    len(query_rows),
                )

                # Corpus schema
                corpus_schema = px.Schema(
                    id_column_name="document_id",
                    document_column_names=px.EmbeddingColumnNames(
                        vector_column_name="embedding",
                        raw_data_column_name="text",
                    ),
                )

                # Query schema with retrieval relationships
                query_schema = px.Schema(
                    id_column_name="query_id",
                    prompt_column_names=px.RetrievalEmbeddingColumnNames(
                        vector_column_name="query_embedding",
                        raw_data_column_name="query_text",
                        context_retrieval_ids_column_name="retrieved_document_ids",
                        context_retrieval_scores_column_name="retrieval_scores",
                    ),
                )

                corpus_ds = px.Inferences(corpus_df, schema=corpus_schema, name="corpus")
                query_ds = px.Inferences(query_df, schema=query_schema, name="queries")

                session = px.launch_app(primary=query_ds, corpus=corpus_ds)
                url = getattr(session, "url", None) or getattr(session, "ui_url", None)
                logger.info("Phoenix session started with %d queries url=%s", len(query_rows), url)
                return PhoenixLaunchResult(session, url, None)

            except Exception as exc:
                logger.warning("Multi-query schema failed, falling back: %s", exc)

    # Fallback: simple visualization without retrieval links
    return _launch_phoenix_simple(vectors, text_list, queries, project_name)


def _launch_phoenix_simple(
    vectors: np.ndarray,
    text_list: list[str],
    queries: list[QueryRecord],
    project_name: str,
) -> PhoenixLaunchResult:
    """Simple Phoenix launch without retrieval schema."""
    try:
        import phoenix as px
    except Exception as exc:
        return PhoenixLaunchResult(None, None, f"Phoenix import failed: {exc}")

    rows = {
        "text": text_list,
        "embedding": list(vectors),
        "label": ["corpus"] * vectors.shape[0],
    }
    df = pd.DataFrame(rows)

    # Add all queries
    for i, q in enumerate(queries):
        query_vec = np.asarray(q.embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] == vectors.shape[1]:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        {
                            "text": [f"[Q{i+1}] {q.text}"],
                            "embedding": [query_vec],
                            "label": ["query"],
                        }
                    ),
                ],
                ignore_index=True,
            )

    try:
        logger.info("Launching Phoenix (simple mode) with %d rows", df.shape[0])
        schema = px.Schema(
            embedding_feature_column_names={
                "embedding": px.EmbeddingColumnNames(
                    vector_column_name="embedding",
                    raw_data_column_name="text",
                )
            },
            tag_column_names=["label"],
        )
        dataset = px.Inferences(df, schema=schema, name=project_name)
        session = px.launch_app(dataset)
        url = getattr(session, "url", None) or getattr(session, "ui_url", None)
        logger.info("Phoenix session started url=%s", url)
        return PhoenixLaunchResult(session, url, None)
    except Exception as exc:
        logger.exception("Phoenix launch failed")
        return PhoenixLaunchResult(None, None, f"Phoenix launch failed: {exc}")


def launch_phoenix(
    embeddings: np.ndarray,
    texts: Iterable[str],
    *,
    query_embedding: np.ndarray | None = None,
    query_text: str = "query",
    search_result: SearchResult | None = None,
    project_name: str = "vector-indexing",
) -> PhoenixLaunchResult:
    """Launch Phoenix with corpus embeddings and optional single query with retrieval links.
    
    For multiple queries, use launch_phoenix_multi_query instead.
    """
    # Convert single query to multi-query format
    queries = []
    if query_embedding is not None and search_result is not None:
        queries.append(QueryRecord(
            text=query_text,
            embedding=query_embedding,
            search_result=search_result,
        ))
    
    if queries:
        return launch_phoenix_multi_query(embeddings, texts, queries, project_name=project_name)
    
    # No queries - just show corpus
    try:
        import phoenix as px
    except Exception as exc:
        logger.exception("Phoenix import failed")
        return PhoenixLaunchResult(None, None, f"Phoenix import failed: {exc}")

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        logger.error("Invalid embeddings for Phoenix: shape=%s", vectors.shape)
        return PhoenixLaunchResult(None, None, "Embeddings are empty or invalid.")

    text_list = list(texts)

    # Build corpus dataset with document IDs
    corpus_df = pd.DataFrame(
        {
            "document_id": [f"doc_{i}" for i in range(len(text_list))],
            "text": text_list,
            "embedding": list(vectors),
        }
    )

    # If we have a query with search results, set up retrieval visualization
    if query_embedding is not None and search_result is not None:
        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] != vectors.shape[1]:
            logger.error(
                "Query embedding dim mismatch query=%d corpus=%d",
                query_vec.shape[0],
                vectors.shape[1],
            )
            return PhoenixLaunchResult(
                None, None, "Query embedding has incompatible dimensions."
            )

        # Build query dataset with retrieval info
        retrieved_ids = [f"doc_{i}" for i in search_result.indices if i >= 0]
        retrieved_scores = [
            float(d) for i, d in zip(search_result.indices, search_result.distances) if i >= 0
        ]

        query_df = pd.DataFrame(
            {
                "query_text": [query_text],
                "query_embedding": [query_vec],
                "retrieved_document_ids": [retrieved_ids],
                "retrieval_scores": [retrieved_scores],
            }
        )

        try:
            logger.info(
                "Launching Phoenix with corpus=%d, query with %d retrievals",
                len(corpus_df),
                len(retrieved_ids),
            )

            # Corpus schema - documents with embeddings
            corpus_schema = px.Schema(
                id_column_name="document_id",
                document_column_names=px.EmbeddingColumnNames(
                    vector_column_name="embedding",
                    raw_data_column_name="text",
                ),
            )

            # Query schema with retrieval relationships
            query_schema = px.Schema(
                prompt_column_names=px.RetrievalEmbeddingColumnNames(
                    vector_column_name="query_embedding",
                    raw_data_column_name="query_text",
                    context_retrieval_ids_column_name="retrieved_document_ids",
                    context_retrieval_scores_column_name="retrieval_scores",
                ),
            )

            corpus_ds = px.Inferences(corpus_df, schema=corpus_schema, name="corpus")
            query_ds = px.Inferences(query_df, schema=query_schema, name="queries")

            session = px.launch_app(primary=query_ds, corpus=corpus_ds)
            url = getattr(session, "url", None) or getattr(session, "ui_url", None)
            logger.info("Phoenix session started with retrieval links url=%s", url)
            return PhoenixLaunchResult(session, url, None)

        except Exception as exc:
            logger.warning("Retrieval schema failed, falling back to simple view: %s", exc)
            # Fall through to simple visualization

    # Simple visualization without retrieval links
    rows = {
        "text": text_list,
        "embedding": list(vectors),
        "label": ["corpus"] * vectors.shape[0],
    }
    df = pd.DataFrame(rows)

    if query_embedding is not None:
        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] == vectors.shape[1]:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        {
                            "text": [query_text],
                            "embedding": [query_vec],
                            "label": ["query"],
                        }
                    ),
                ],
                ignore_index=True,
            )

    try:
        logger.info("Launching Phoenix (simple mode) with %d rows", df.shape[0])
        schema = px.Schema(
            embedding_feature_column_names={
                "embedding": px.EmbeddingColumnNames(
                    vector_column_name="embedding",
                    raw_data_column_name="text",
                )
            },
            tag_column_names=["label"],
        )
        dataset = px.Inferences(df, schema=schema, name=project_name)
        session = px.launch_app(dataset)
        url = getattr(session, "url", None) or getattr(session, "ui_url", None)
        logger.info("Phoenix session started url=%s", url)
        return PhoenixLaunchResult(session, url, None)
    except Exception as exc:  # pragma: no cover - runtime connection issues
        logger.exception("Phoenix launch failed")
        return PhoenixLaunchResult(None, None, f"Phoenix launch failed: {exc}")


def build_projection_dataframe(
    embeddings: np.ndarray,
    texts: Iterable[str],
    *,
    query_embedding: np.ndarray | None = None,
    query_text: str = "query",
    matched_indices: list[int] | None = None,
) -> pd.DataFrame:
    """Build a DataFrame for 3D scatter visualization.
    
    Args:
        embeddings: Corpus embeddings
        texts: Corpus texts
        query_embedding: Optional query embedding
        query_text: Query text for hover
        matched_indices: Indices of matched chunks (will be colored differently)
    """
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        logger.error("Invalid embeddings for projection: shape=%s", vectors.shape)
        raise ValueError("Embeddings are empty or invalid.")

    text_list = list(texts)
    matched_set = set(matched_indices or [])
    
    # Label corpus chunks, highlighting matches
    labels = []
    for i in range(vectors.shape[0]):
        if i in matched_set:
            labels.append("matched")
        else:
            labels.append("corpus")
    
    hover_texts = text_list
    combined = vectors

    if query_embedding is not None:
        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] != vectors.shape[1]:
            raise ValueError("Query embedding has incompatible dimensions.")
        combined = np.vstack([vectors, query_vec])
        labels.append("query")
        hover_texts = text_list + [query_text]

    from sklearn.decomposition import PCA

    coords = PCA(n_components=3).fit_transform(combined)
    return pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "label": labels,
            "text": hover_texts,
        }
    )


def build_projection_dataframe_multi_query(
    embeddings: np.ndarray,
    texts: Iterable[str],
    queries: list[QueryRecord],
) -> tuple[pd.DataFrame, list[tuple[int, list[int]]]]:
    """Build a DataFrame for 3D scatter visualization with multiple queries.
    
    Args:
        embeddings: Corpus embeddings
        texts: Corpus texts
        queries: List of QueryRecord objects
        
    Returns:
        Tuple of (DataFrame with x,y,z,label,text columns, list of (query_idx, matched_indices))
    """
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        logger.error("Invalid embeddings for projection: shape=%s", vectors.shape)
        raise ValueError("Embeddings are empty or invalid.")

    text_list = list(texts)
    
    # Collect all matched indices from all queries
    all_matched = set()
    for q in queries:
        all_matched.update(idx for idx in q.search_result.indices if idx >= 0)
    
    # Label corpus chunks, highlighting any that were matched
    labels = []
    for i in range(vectors.shape[0]):
        if i in all_matched:
            labels.append("matched")
        else:
            labels.append("corpus")
    
    hover_texts = list(text_list)
    combined = vectors
    
    # Track query indices and their matches for drawing lines
    query_connections: list[tuple[int, list[int]]] = []
    
    # Add all queries
    for i, q in enumerate(queries):
        query_vec = np.asarray(q.embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] != vectors.shape[1]:
            logger.warning("Query %d has wrong dimension, skipping", i)
            continue
        
        query_idx = combined.shape[0]  # Index where this query will be
        combined = np.vstack([combined, query_vec])
        labels.append("query")
        hover_texts.append(f"[Q{i+1}] {q.text}")
        
        # Record connections for this query
        matched_indices = [idx for idx in q.search_result.indices if idx >= 0]
        query_connections.append((query_idx, matched_indices))

    from sklearn.decomposition import PCA

    coords = PCA(n_components=3).fit_transform(combined)
    df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "label": labels,
            "text": hover_texts,
        }
    )
    
    return df, query_connections
