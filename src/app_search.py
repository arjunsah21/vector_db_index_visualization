from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from src.app_phoenix import auto_refresh_phoenix
from src.embedder import embed
from src.indexes import search_index
from src.phoenix_viz import QueryRecord, SearchResult

logger = logging.getLogger(__name__)


def render_search_panel(*, k: int, index_type: str, nprobe: int | None) -> None:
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
            logger.info(
                "Search returned %d results, query history now has %d queries",
                len(rows),
                len(st.session_state["query_history"]),
            )

            # Auto-refresh Phoenix if enabled and session exists
            if (
                st.session_state.get("auto_refresh_phoenix")
                and st.session_state.get("phoenix_session") is not None
            ):
                auto_refresh_phoenix()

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
