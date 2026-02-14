from __future__ import annotations

from dataclasses import dataclass
import io
import logging

import numpy as np
import streamlit as st

from src.app_config import SUPPORTED_EXTENSIONS, STORE_EMBEDDINGS_PATH, STORE_TEXTS_PATH
from src.app_phoenix import launch_phoenix_with_all_queries
from src.app_storage import load_store, save_store
from src.chunker import chunk_text, detect_content_type
from src.doc_loader import load_document, Document
from src.embedder import embed
from src.indexes import build_index
from src.index_viz import extract_ivf_structure, extract_hnsw_structure, extract_pq_structure

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SidebarSearchConfig:
    index_type: str
    k: int
    nprobe: int | None


def render_sidebar() -> SidebarSearchConfig:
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
        append_to_store = st.checkbox(
            "Append to existing store",
            value=True,
            help="When enabled, new documents are added to the existing vector store instead of replacing it.",
        )

        stored_count = len(st.session_state["chunks"])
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

            if not documents:
                st.warning(
                    "No documents loaded. Please upload files to continue."
                )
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
                    logger.info(
                        "Appended to store, new total: %d chunks",
                        len(st.session_state["chunks"]),
                    )
                else:
                    st.warning("Embedding dimensions changed; resetting store.")
                    st.session_state["chunks"] = chunks
                    st.session_state["embeddings"] = embeddings
            else:
                st.session_state["chunks"] = chunks
                st.session_state["embeddings"] = embeddings

            save_store(st.session_state["chunks"], st.session_state["embeddings"])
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
                loaded = load_store()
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
                st.session_state["expanded_ivf_clusters"] = set()  # Clear expanded clusters
                st.session_state.pop("ivf_cluster_select", None)  # Clear multiselect state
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
            m_options = [2, 4, 8, 16, 32, 64]
            m_default = 8
            if vector_dim > 0:
                valid_m_options = [val for val in m_options if vector_dim % val == 0]
                if valid_m_options:
                    m_options = valid_m_options
                    m_default = min(m_default, max(m_options))
                else:
                    st.warning("No valid m values (dim must be divisible by m). Using m=8.")
            m = st.selectbox("PQ m", m_options, index=m_options.index(m_default))
            nbits = st.selectbox("PQ nbits", [4, 6, 8], index=2)

        if index_type == "hnsw":
            max_m = 64 if not has_embeddings else max(4, min(64, vector_count // 4))
            m = st.slider("HNSW M", 4, max_m, min(16, max_m), step=2)
            ef_construction_max = (
                500 if not has_embeddings else max(50, min(500, vector_count * 10))
            )
            ef_search_max = 200 if not has_embeddings else max(10, min(200, vector_count * 5))
            ef_construction = st.slider(
                "HNSW ef_construction",
                50,
                ef_construction_max,
                min(200, ef_construction_max),
                step=10,
            )
            ef_search = st.slider(
                "HNSW ef_search",
                10,
                ef_search_max,
                min(50, ef_search_max),
                step=10,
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
                st.session_state["index_type"] = index_type
                st.session_state["search_results"] = None
                st.session_state["search_meta"] = None
                st.session_state["last_search_indices"] = None
                st.session_state["last_search_distances"] = None
                st.session_state["query_history"] = []
                st.session_state["phoenix_synced_count"] = 0

                # Extract index structure for visualization
                st.session_state["ivf_structure"] = None
                st.session_state["hnsw_structure"] = None
                st.session_state["pq_structure"] = None
                st.session_state["selected_chunk_idx"] = None
                st.session_state["expanded_ivf_clusters"] = set()  # Clear expanded clusters
                st.session_state.pop("ivf_cluster_select", None)  # Clear multiselect state

                # Extract index structures for visualization
                if index_type in ["ivf", "ivfpq"]:
                    try:
                        st.session_state["ivf_structure"] = extract_ivf_structure(index, embeddings)
                        logger.info(
                            "Extracted IVF structure: %d clusters",
                            st.session_state["ivf_structure"].nlist,
                        )
                    except Exception as exc:
                        logger.warning("Failed to extract IVF structure: %s", exc)
                        st.warning(f"Could not extract IVF structure: {exc}")

                if index_type in ["pq", "ivfpq"]:
                    try:
                        st.session_state["pq_structure"] = extract_pq_structure(index)
                        logger.info(
                            "Extracted PQ structure: m=%d",
                            st.session_state["pq_structure"].m,
                        )
                    except Exception as exc:
                        logger.warning("Failed to extract PQ structure: %s", exc)
                        st.warning(f"Could not extract PQ structure: {exc}")

                if index_type == "hnsw":
                    try:
                        st.session_state["hnsw_structure"] = extract_hnsw_structure(
                            index, embeddings
                        )
                        logger.info(
                            "Extracted HNSW structure: %d edges",
                            len(st.session_state["hnsw_structure"].edges),
                        )
                    except Exception as exc:
                        logger.warning("Failed to extract HNSW structure: %s", exc)
                        st.warning(f"Could not extract HNSW structure: {exc}")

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
            launch_phoenix_with_all_queries()

        col_clear, col_refresh = st.columns(2)
        with col_clear:
            if st.button(
                "🗑️ Clear Query History",
                width="stretch",
                disabled=query_count == 0,
            ):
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
                launch_phoenix_with_all_queries()

    return SidebarSearchConfig(index_type=index_type, k=k, nprobe=nprobe)
