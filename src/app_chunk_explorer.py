from __future__ import annotations

import streamlit as st

from src.index_viz import format_chunk_details_markdown, get_chunk_details


def render_chunk_explorer_sidebar() -> None:
    # Chunk Detail Panel (sidebar)
    with st.sidebar:
        st.divider()
        st.subheader("Chunk Explorer")

        chunks = st.session_state["chunks"]
        embeddings = st.session_state["embeddings"]

        if len(chunks) == 0:
            st.info("Load documents to explore chunks.")
        else:
            explore_idx = st.number_input(
                "Chunk ID",
                min_value=0,
                max_value=len(chunks) - 1,
                value=0,
                help="Enter a chunk ID to view its details",
            )

            if st.button("View Chunk", width="stretch"):
                st.session_state["selected_chunk_idx"] = explore_idx

            selected_idx = st.session_state.get("selected_chunk_idx")
            if selected_idx is not None and 0 <= selected_idx < len(chunks):
                details = get_chunk_details(
                    selected_idx,
                    chunks,
                    embeddings,
                    ivf_structure=st.session_state.get("ivf_structure"),
                    hnsw_structure=st.session_state.get("hnsw_structure"),
                )

                st.markdown(format_chunk_details_markdown(details))
                st.text_area(
                    "Chunk Text",
                    details.text,
                    height=200,
                    key=f"chunk_detail_text_{selected_idx}",
                )
