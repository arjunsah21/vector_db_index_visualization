from __future__ import annotations

from pathlib import Path
import io
import json
import logging
import warnings

import numpy as np
import pandas as pd
import streamlit as st

from src.chunker import chunk_text, detect_content_type
from src.doc_loader import load_document, Document
from src.embedder import embed
from src.indexes import build_index, search_index
from src.phoenix_viz import (
    build_projection_dataframe,
    build_projection_dataframe_multi_query,
    launch_phoenix,
    launch_phoenix_multi_query,
    SearchResult,
    QueryRecord,
)


DATA_PATH = Path("data/dummy.txt")
SUPPORTED_EXTENSIONS = ["txt", "md", "markdown", "pdf", "docx"]
STORE_EMBEDDINGS_PATH = Path("data/vector_store_embeddings.npy")
STORE_TEXTS_PATH = Path("data/vector_store_texts.json")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s:%(lineno)d - %(message)s",
    )
    logging.captureWarnings(True)
    logging.getLogger("aiosqlite").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
    logging.getLogger("phoenix").setLevel(logging.INFO)
    logging.getLogger("phoenix.metrics").setLevel(logging.ERROR)  # Suppress empty array warnings
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    warnings.filterwarnings(
        "ignore",
        message="n_neighbors is larger than the dataset size; truncating to X.shape[0] - 1",
        category=UserWarning,
        module="umap",
    )
    # Suppress Phoenix metrics warnings about empty prediction arrays
    warnings.filterwarnings(
        "ignore",
        message="Found empty input array",
        category=UserWarning,
    )


logger = logging.getLogger(__name__)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _save_store(chunks: list[str], embeddings: np.ndarray) -> None:
    STORE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(STORE_EMBEDDINGS_PATH, embeddings)
    with STORE_TEXTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(chunks, handle, ensure_ascii=True, indent=2)


def _load_store() -> tuple[list[str], np.ndarray] | None:
    if not STORE_EMBEDDINGS_PATH.exists() or not STORE_TEXTS_PATH.exists():
        return None
    embeddings = np.load(STORE_EMBEDDINGS_PATH)
    with STORE_TEXTS_PATH.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    if not isinstance(chunks, list):
        return None
    return chunks, np.asarray(embeddings, dtype=np.float32)


def _ensure_state() -> None:
    st.session_state.setdefault("chunks", [])
    st.session_state.setdefault("embeddings", np.empty((0, 0), dtype=np.float32))
    st.session_state.setdefault("index", None)
    st.session_state.setdefault("backend", None)
    st.session_state.setdefault("last_query", None)
    st.session_state.setdefault("last_query_embedding", None)
    st.session_state.setdefault("search_results", None)
    st.session_state.setdefault("search_meta", None)
    st.session_state.setdefault("last_search_indices", None)
    st.session_state.setdefault("last_search_distances", None)
    st.session_state.setdefault("phoenix_session", None)
    st.session_state.setdefault("phoenix_synced_count", 0)  # Track how many queries Phoenix has
    st.session_state.setdefault("query_history", [])  # List of QueryRecord objects
    st.session_state.setdefault("auto_refresh_phoenix", True)  # Auto-refresh toggle


def _render_plotly_fallback() -> None:
    """Render 3D scatter with all queries and their retrieval links."""
    try:
        import plotly.express as plotly_express
        import plotly.graph_objects as go
    except Exception:
        st.info("Plotly not installed. Run `poetry add plotly` for 3D fallback.")
        return

    embeddings = st.session_state["embeddings"]
    chunks = st.session_state["chunks"]
    query_history = st.session_state.get("query_history", [])

    if embeddings.size == 0:
        st.warning("Load embeddings first.")
        return

    # Color mapping: corpus=blue, matched=green, query=red
    color_map = {"corpus": "#636EFA", "matched": "#00CC96", "query": "#EF553B"}
    
    # Use different colors for different queries
    query_colors = ["#EF553B", "#FF6B6B", "#FF8E72", "#FFA07A", "#FFB347"]

    if query_history:
        # Multi-query visualization
        try:
            df, query_connections = build_projection_dataframe_multi_query(
                embeddings,
                chunks,
                query_history,
            )
        except ValueError as exc:
            st.warning(str(exc))
            return

        fig = plotly_express.scatter_3d(
            df,
            x="x",
            y="y",
            z="z",
            color="label",
            color_discrete_map=color_map,
            hover_data=["text"],
            title=f"Embedding projection (PCA 3D) - {len(query_history)} queries",
        )

        # Add lines from each query to its matched chunks
        for i, (query_idx, matched_indices) in enumerate(query_connections):
            color = query_colors[i % len(query_colors)]
            query_coords = df.iloc[query_idx]
            
            for match_idx in matched_indices:
                if match_idx < len(df):
                    match_coords = df.iloc[match_idx]
                    fig.add_trace(
                        go.Scatter3d(
                            x=[query_coords["x"], match_coords["x"]],
                            y=[query_coords["y"], match_coords["y"]],
                            z=[query_coords["z"], match_coords["z"]],
                            mode="lines",
                            line=dict(color=color, width=2),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
    else:
        # No queries - just show corpus
        try:
            df = build_projection_dataframe(
                embeddings,
                chunks,
                query_embedding=None,
                query_text="",
                matched_indices=None,
            )
        except ValueError as exc:
            st.warning(str(exc))
            return

        fig = plotly_express.scatter_3d(
            df,
            x="x",
            y="y",
            z="z",
            color="label",
            color_discrete_map=color_map,
            hover_data=["text"],
            title="Embedding projection (PCA 3D) - Corpus only",
        )

    st.plotly_chart(fig, width="stretch")


def _launch_phoenix_with_all_queries():
    """Launch or refresh Phoenix with all queries from history."""
    embeddings = st.session_state["embeddings"]
    chunks = st.session_state["chunks"]
    query_history = st.session_state.get("query_history", [])
    
    if embeddings.size == 0:
        st.warning("Load embeddings first.")
        return
    
    # Close existing Phoenix session if any
    old_session = st.session_state.get("phoenix_session")
    if old_session is not None:
        try:
            if hasattr(old_session, "close"):
                old_session.close()
            logger.info("Closed previous Phoenix session")
        except Exception as exc:
            logger.warning("Failed to close Phoenix session: %s", exc)
    
    if query_history:
        logger.info("Launching Phoenix with %d queries", len(query_history))
        result = launch_phoenix_multi_query(
            embeddings,
            chunks,
            query_history,
        )
    else:
        logger.info("Launching Phoenix without queries (corpus only)")
        result = launch_phoenix(
            embeddings,
            chunks,
            query_embedding=None,
            query_text="",
            search_result=None,
        )
    
    if result.error:
        logger.error("Phoenix launch failed: %s", result.error)
        st.warning(result.error)
        st.session_state["phoenix_session"] = None
        st.session_state["phoenix_synced_count"] = 0
        _render_plotly_fallback()
    else:
        logger.info("Phoenix launched url=%s", result.url)
        st.session_state["phoenix_session"] = result.session
        st.session_state["phoenix_synced_count"] = len(query_history)
        
        if query_history:
            query_texts = [q.text for q in query_history[-3:]]  # Show last 3
            if len(query_history) > 3:
                query_texts.append(f"... and {len(query_history) - 3} more")
            st.success(f"✅ Phoenix updated with {len(query_history)} queries: {', '.join(query_texts)}")
        else:
            st.success("Phoenix launched (run searches to see retrieval links).")
        
        if result.url:
            st.markdown(
                f'<a href="{result.url}" target="_blank">'
                "Open Phoenix UI</a>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Phoenix is running; check the terminal for the URL.")


def _auto_refresh_phoenix():
    """Auto-refresh Phoenix after a search (called from search handler)."""
    if st.session_state["embeddings"].size == 0:
        return
    
    query_history = st.session_state.get("query_history", [])
    if not query_history:
        return
    
    # Close existing Phoenix session
    old_session = st.session_state.get("phoenix_session")
    if old_session is not None:
        try:
            if hasattr(old_session, "close"):
                old_session.close()
        except Exception:
            pass
    
    logger.info("Auto-refreshing Phoenix with %d queries", len(query_history))
    result = launch_phoenix_multi_query(
        st.session_state["embeddings"],
        st.session_state["chunks"],
        query_history,
    )
    
    if result.error:
        logger.warning("Phoenix auto-refresh failed: %s", result.error)
        st.session_state["phoenix_session"] = None
        st.session_state["phoenix_synced_count"] = 0
    else:
        st.session_state["phoenix_session"] = result.session
        st.session_state["phoenix_synced_count"] = len(query_history)
        logger.info("Phoenix auto-refreshed with %d queries", len(query_history))


_setup_logging()
logger.info("Starting Vector Index Visualization app")

st.set_page_config(page_title="Vector Index Visualization", layout="wide")
st.title("Vector Index Visualization")

_ensure_state()

with st.sidebar:
    st.header("Data")
    
    # Chunking settings with help text
    chunk_size = st.slider(
        "Chunk size (chars)",
        200,
        4000,
        1000,
        step=100,
        help="Size of each text chunk in characters. Larger chunks retain more context but may reduce search precision.",
    )
    max_overlap = max(0, chunk_size - 1)
    overlap = st.slider(
        "Overlap (chars)",
        0,
        min(500, max_overlap),
        min(200, max_overlap),
        step=50,
        help="Overlap between adjacent chunks. Higher overlap helps preserve context across chunk boundaries.",
    )
    
    # File uploader with expanded format support
    uploads = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, Markdown. PDFs with images/formulas are processed with OCR.",
    )
    use_dummy = st.checkbox("Include sample data", value=False if uploads else True)
    append_to_store = st.checkbox(
        "Append to existing store",
        value=True,
        help="When enabled, new documents are added to the existing vector store instead of replacing it.",
    )

    # Show current chunk count with info button
    stored_count = len(st.session_state["chunks"])
    col_info, col_count = st.columns([1, 3])
    with col_info:
        st.markdown(
            "ℹ️",
            help=f"**Vector Store Stats**\n\n"
            f"- Total chunks: {stored_count}\n"
            f"- Embedding dim: {st.session_state['embeddings'].shape[1] if st.session_state['embeddings'].size > 0 else 'N/A'}\n"
            f"- Store files: `data/vector_store_*.npy/json`",
        )
    with col_count:
        st.metric("Chunks", stored_count)

    if st.button("Load & embed", width="stretch"):
        documents: list[Document] = []
        
        # Load uploaded files
        if uploads:
            with st.spinner("Loading documents..."):
                for upload in uploads:
                    try:
                        # Reset file position
                        upload.seek(0)
                        doc = load_document(io.BytesIO(upload.read()), upload.name)
                        documents.append(doc)
                        logger.info(
                            "Loaded %s (%s, %d chars)",
                            upload.name,
                            doc.file_type,
                            len(doc.content),
                        )
                    except Exception as exc:
                        st.error(f"Failed to load {upload.name}: {exc}")
                        logger.error("Failed to load %s: %s", upload.name, exc)
        
        # Load sample data if requested
        if use_dummy or not documents:
            try:
                doc = load_document(DATA_PATH, DATA_PATH.name)
                documents.append(doc)
            except Exception as exc:
                st.error(f"Failed to load sample data: {exc}")
                logger.error("Failed to load sample data: %s", exc)

        if not documents:
            st.warning("No documents loaded.")
            st.stop()

        # Chunk all documents
        with st.spinner("Chunking documents..."):
            chunks = []
            for doc in documents:
                content_type = detect_content_type(doc.source)
                doc_chunks = chunk_text(
                    doc.content,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    content_type=content_type,
                )
                chunks.extend(doc_chunks)
                logger.info(
                    "Chunked %s into %d chunks (type=%s)",
                    doc.source,
                    len(doc_chunks),
                    content_type,
                )

        if not chunks:
            st.warning("No chunks created from the provided documents.")
            st.stop()

        # Generate embeddings
        with st.spinner(f"Generating embeddings for {len(chunks)} chunks..."):
            embeddings = embed(chunks)
            logger.info(
                "Generated embeddings: %d chunks, shape=%s",
                len(chunks),
                embeddings.shape,
            )

        # Merge or replace store
        if append_to_store and st.session_state["embeddings"].size > 0:
            existing = st.session_state["embeddings"]
            if existing.shape[1] == embeddings.shape[1]:
                st.session_state["chunks"].extend(chunks)
                st.session_state["embeddings"] = np.vstack([existing, embeddings])
                logger.info("Appended to store, new total: %d chunks", len(st.session_state["chunks"]))
            else:
                st.warning("Embedding dimensions changed; resetting store.")
                st.session_state["chunks"] = chunks
                st.session_state["embeddings"] = embeddings
        else:
            st.session_state["chunks"] = chunks
            st.session_state["embeddings"] = embeddings

        _save_store(st.session_state["chunks"], st.session_state["embeddings"])
        st.session_state["index"] = None
        st.session_state["backend"] = None
        st.session_state["last_query"] = None
        st.session_state["last_query_embedding"] = None
        st.session_state["search_results"] = None
        st.session_state["search_meta"] = None
        st.session_state["last_search_indices"] = None
        st.session_state["last_search_distances"] = None
        st.session_state["query_history"] = []
        st.session_state["phoenix_synced_count"] = 0
        
        # Show summary
        file_summary = ", ".join(d.source for d in documents)
        st.success(f"✅ Loaded {len(chunks)} chunks from: {file_summary}")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Load stored vectors", width="stretch"):
            loaded = _load_store()
            if loaded is None:
                st.warning("No stored vectors found.")
            else:
                chunks, embeddings = loaded
                st.session_state["chunks"] = chunks
                st.session_state["embeddings"] = embeddings
                st.session_state["index"] = None
                st.session_state["backend"] = None
                st.session_state["last_query"] = None
                st.session_state["last_query_embedding"] = None
                st.session_state["search_results"] = None
                st.session_state["search_meta"] = None
                st.session_state["last_search_indices"] = None
                st.session_state["last_search_distances"] = None
                st.session_state["query_history"] = []
                st.session_state["phoenix_synced_count"] = 0
                st.success(f"Loaded {len(chunks)} stored chunks.")
    with col_b:
        if st.button("Clear stored vectors", width="stretch"):
            if STORE_EMBEDDINGS_PATH.exists():
                STORE_EMBEDDINGS_PATH.unlink()
            if STORE_TEXTS_PATH.exists():
                STORE_TEXTS_PATH.unlink()
            st.session_state["chunks"] = []
            st.session_state["embeddings"] = np.empty((0, 0), dtype=np.float32)
            st.session_state["index"] = None
            st.session_state["backend"] = None
            st.session_state["last_query"] = None
            st.session_state["last_query_embedding"] = None
            st.session_state["search_results"] = None
            st.session_state["last_search_indices"] = None
            st.session_state["last_search_distances"] = None
            st.session_state["search_meta"] = None
            st.session_state["query_history"] = []
            st.session_state["phoenix_synced_count"] = 0
            st.success("Cleared stored vectors.")

    st.divider()
    st.header("Index")
    index_type = st.selectbox("Index type", ["flat", "ivf", "pq", "ivfpq", "hnsw"])
    embeddings = st.session_state["embeddings"]
    has_embeddings = embeddings.size > 0
    vector_count = int(embeddings.shape[0]) if has_embeddings else 0
    vector_dim = int(embeddings.shape[1]) if has_embeddings else 0

    k_max = max(1, min(50, vector_count)) if has_embeddings else 20
    k_default = min(5, k_max)
    k = st.slider("Top k", 1, k_max, k_default)

    nlist = 64
    nprobe = None
    m = 8
    nbits = 8
    ef_construction = 200
    ef_search = 50

    if index_type in {"ivf", "ivfpq"}:
        min_points_per_centroid = 39
        max_nlist = (
            max(1, min(256, vector_count // min_points_per_centroid))
            if has_embeddings
            else 256
        )
        ivf_disabled = has_embeddings and max_nlist < 2
        if ivf_disabled:
            st.info("IVF needs more chunks to enable tuning. Using defaults.")
        nlist = st.slider(
            "IVF nlist",
            1,
            max_nlist,
            min(64, max_nlist),
            step=1,
            disabled=ivf_disabled,
        )
        nprobe = st.slider(
            "IVF nprobe",
            1,
            max(1, nlist),
            min(10, max(1, nlist)),
            disabled=ivf_disabled,
        )

    if index_type in {"pq", "ivfpq"}:
        if has_embeddings and vector_dim > 0:
            m_options = [
                candidate
                for candidate in range(2, min(64, vector_dim) + 1, 2)
                if vector_dim % candidate == 0
            ]
            if not m_options:
                m_options = [vector_dim]
        else:
            m_options = [8, 16, 32]
        m_default = m_options[0] if 8 not in m_options else 8
        m = st.selectbox("PQ m", m_options, index=m_options.index(m_default))
        nbits = st.selectbox("PQ nbits", [4, 6, 8], index=2)

    if index_type == "hnsw":
        max_m = max(4, min(64, max(4, vector_count - 1))) if has_embeddings else 64
        m = st.slider("HNSW M", 4, max_m, min(16, max_m), step=2)
        ef_construction_max = 400 if not has_embeddings else max(50, min(400, vector_count * 10))
        ef_search_max = 200 if not has_embeddings else max(10, min(200, vector_count * 5))
        ef_construction = st.slider(
            "HNSW ef_construction", 50, ef_construction_max, min(200, ef_construction_max), step=10
        )
        ef_search = st.slider(
            "HNSW ef_search", 10, ef_search_max, min(50, ef_search_max), step=10
        )

    if st.button("Build index", width="stretch"):
        embeddings = st.session_state["embeddings"]
        if embeddings.size == 0:
            st.warning("Load embeddings first.")
        else:
            logger.info(
                "Building index type=%s nlist=%s m=%s nbits=%s nprobe=%s efc=%s efs=%s",
                index_type,
                nlist,
                m,
                nbits,
                nprobe,
                ef_construction,
                ef_search,
            )
            index, backend = build_index(
                index_type,
                embeddings,
                nlist=nlist,
                m=m,
                nbits=nbits,
                nprobe=nprobe,
                ef_construction=ef_construction,
                ef_search=ef_search,
            )
            st.session_state["index"] = index
            st.session_state["backend"] = backend
            st.session_state["search_results"] = None
            st.session_state["search_meta"] = None
            st.session_state["last_search_indices"] = None
            st.session_state["last_search_distances"] = None
            st.session_state["query_history"] = []
            st.session_state["phoenix_synced_count"] = 0
            logger.info("Built index type=%s backend=%s", index_type, backend)
            st.success(f"Built {index_type.upper()} index.")

    st.divider()
    st.header("Phoenix")
    
    # Query history info
    query_count = len(st.session_state.get("query_history", []))
    phoenix_synced_count = st.session_state.get("phoenix_synced_count", 0)
    
    # Auto-refresh toggle
    st.session_state["auto_refresh_phoenix"] = st.checkbox(
        "Auto-refresh Phoenix after each search",
        value=st.session_state.get("auto_refresh_phoenix", True),
        help="Automatically update Phoenix visualization when you run a new search",
    )
    
    # Show sync status
    if query_count > 0:
        if phoenix_synced_count == 0:
            st.info(f"📊 {query_count} queries in history. Launch Phoenix to visualize.")
        elif phoenix_synced_count < query_count:
            st.warning(
                f"⚠️ Phoenix shows {phoenix_synced_count} queries but you have {query_count}. "
                "Click 'Refresh Phoenix' to update."
            )
        else:
            st.success(f"✅ Phoenix is synced with all {query_count} queries.")
    
    if st.button("Launch Phoenix", width="stretch"):
        _launch_phoenix_with_all_queries()
    
    col_clear, col_refresh = st.columns(2)
    with col_clear:
        if st.button("🗑️ Clear Query History", width="stretch", disabled=query_count == 0):
            st.session_state["query_history"] = []
            st.session_state["phoenix_synced_count"] = 0
            logger.info("Cleared query history")
            st.rerun()
    with col_refresh:
        if st.button(
            "🔄 Refresh Phoenix",
            width="stretch",
            disabled=phoenix_synced_count >= query_count or query_count == 0,
        ):
            _launch_phoenix_with_all_queries()


st.subheader("Search")
query = st.text_input("Query text")
run_search = st.button("Search")

if run_search:
    if not query:
        st.warning("Enter a query.")
    elif st.session_state["index"] is None:
        st.warning("Build an index first.")
    else:
        logger.info("Running search query=%s", query)
        query_vector = embed([query])
        st.session_state["last_query"] = query
        st.session_state["last_query_embedding"] = query_vector[0]
        result = search_index(
            st.session_state["backend"],
            st.session_state["index"],
            query_vector,
            k,
            nprobe=nprobe,
        )
        indices = result.indices[0]
        distances = result.distances[0]
        rows = []
        for rank, (idx, dist) in enumerate(zip(indices, distances), start=1):
            if idx < 0:
                continue
            rows.append(
                {
                    "rank": rank,
                    "index": int(idx),
                    "distance": float(dist),
                    "text": st.session_state["chunks"][int(idx)],
                }
            )
        st.session_state["search_results"] = pd.DataFrame(rows)
        st.session_state["search_meta"] = {
            "query": query,
            "k": k,
            "index_type": index_type,
        }
        # Save raw search results for Phoenix visualization
        search_indices = [int(i) for i in indices if i >= 0]
        search_distances = [float(d) for i, d in zip(indices, distances) if i >= 0]
        st.session_state["last_search_indices"] = search_indices
        st.session_state["last_search_distances"] = search_distances
        
        # Add to query history
        query_record = QueryRecord(
            text=query,
            embedding=query_vector[0],
            search_result=SearchResult(indices=search_indices, distances=search_distances),
        )
        st.session_state["query_history"].append(query_record)
        logger.info("Search returned %d results, query history now has %d queries", len(rows), len(st.session_state["query_history"]))
        
        # Auto-refresh Phoenix if enabled and session exists
        if st.session_state.get("auto_refresh_phoenix") and st.session_state.get("phoenix_session") is not None:
            _auto_refresh_phoenix()

st.subheader("Search Results")
results_df = st.session_state.get("search_results")
results_meta = st.session_state.get("search_meta") or {}
if results_df is None:
    st.info("Run a search to see results.")
elif results_df.empty:
    st.info("No results returned.")
else:
    st.caption(
        f"{len(results_df)} results for '{results_meta.get('query', '')}' "
        f"using {results_meta.get('index_type', '').upper()}"
    )
    st.dataframe(results_df, width="stretch")
