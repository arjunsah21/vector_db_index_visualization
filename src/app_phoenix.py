from __future__ import annotations

import logging

import streamlit as st

from src.phoenix_viz import (
    build_projection_dataframe,
    build_projection_dataframe_multi_query,
    launch_phoenix,
    launch_phoenix_multi_query,
)

logger = logging.getLogger(__name__)


def render_plotly_fallback() -> None:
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


def launch_phoenix_with_all_queries() -> None:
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
        render_plotly_fallback()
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


def auto_refresh_phoenix() -> None:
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
