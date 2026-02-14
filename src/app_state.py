from __future__ import annotations

import logging
import warnings

import numpy as np
import streamlit as st


def setup_logging() -> None:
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
    logging.getLogger("numba").setLevel(logging.WARNING)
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


def ensure_state() -> None:
    st.session_state.setdefault("chunks", [])
    st.session_state.setdefault("embeddings", np.empty((0, 0), dtype=np.float32))
    st.session_state.setdefault("index", None)
    st.session_state.setdefault("backend", None)
    st.session_state.setdefault("index_type", None)  # Track current index type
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
    # Index structure visualization
    st.session_state.setdefault("ivf_structure", None)
    st.session_state.setdefault("hnsw_structure", None)
    st.session_state.setdefault("pq_structure", None)
    st.session_state.setdefault("selected_chunk_idx", None)  # For detail panel
    st.session_state.setdefault("expanded_ivf_clusters", set())  # Expanded clusters in IVF viz
