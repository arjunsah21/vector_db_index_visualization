from __future__ import annotations

import streamlit as st

from src.index_viz import (
    build_hnsw_graph_figure,
    build_hnsw_graph_stats_text,
    build_hnsw_layer_figure,
    build_hnsw_layer_stats_text,
    build_ivf_cluster_figure,
    build_ivf_cluster_stats_text,
    build_pq_codebook_figure,
    build_pq_stats_text,
    compute_hnsw_conceptual_layers,
    get_chunk_neighbors,
    get_chunks_in_cluster,
)


def render_index_structure() -> None:
    st.divider()
    st.subheader("Index Structure Visualization")

    current_index_type = st.session_state.get("index_type")
    embeddings = st.session_state["embeddings"]
    chunks = st.session_state["chunks"]

    if st.session_state["index"] is None:
        st.info("Build an index to visualize its structure.")
        return
    if current_index_type == "flat":
        st.info("Flat index has no internal structure - it stores vectors as-is for exact search.")
        return

    # Visualization mode selector - build based on index type
    if current_index_type == "pq":
        # PQ only has codebook visualization
        viz_modes = ["PQ Codebook"]
    else:
        viz_modes = ["Index Structure"]
        if current_index_type in ["ivf", "ivfpq"]:
            viz_modes.append("Cluster Details")
        if current_index_type == "hnsw":
            viz_modes.append("Layer View")
            viz_modes.append("Graph Details")
        if current_index_type == "ivfpq":
            viz_modes.append("PQ Codebook")

    viz_mode = st.radio("View", viz_modes, horizontal=True)

    # IVF / IVFPQ Visualization
    if current_index_type in ["ivf", "ivfpq"]:
        ivf_structure = st.session_state.get("ivf_structure")

        if ivf_structure is None:
            st.warning("Index structure not available. Try rebuilding the index.")
        else:
            if viz_mode == "Index Structure":
                col_viz, col_stats = st.columns([3, 1])

                with col_stats:
                    st.markdown(build_ivf_cluster_stats_text(ivf_structure))

                    st.divider()
                    st.markdown("**Cluster Controls**")

                    # Expand All / Collapse All buttons (before multiselect to update state first)
                    col_expand, col_collapse = st.columns(2)
                    with col_expand:
                        if st.button("Expand All", key="expand_all_ivf", use_container_width=True):
                            st.session_state["expanded_ivf_clusters"] = set(
                                range(ivf_structure.nlist)
                            )
                            # Also update the multiselect key directly
                            st.session_state["ivf_cluster_select"] = list(
                                range(ivf_structure.nlist)
                            )
                            st.rerun()
                    with col_collapse:
                        if st.button(
                            "Collapse All",
                            key="collapse_all_ivf",
                            use_container_width=True,
                        ):
                            st.session_state["expanded_ivf_clusters"] = set()
                            # Also update the multiselect key directly
                            st.session_state["ivf_cluster_select"] = []
                            st.rerun()

                    # Multiselect for cluster expansion
                    cluster_options = list(range(ivf_structure.nlist))

                    # Initialize multiselect key from expanded_ivf_clusters if not set
                    if "ivf_cluster_select" not in st.session_state:
                        st.session_state["ivf_cluster_select"] = list(
                            st.session_state.get("expanded_ivf_clusters", set())
                        )

                    selected_clusters = st.multiselect(
                        "Expand clusters",
                        options=cluster_options,
                        help="Select clusters to show their vectors",
                        key="ivf_cluster_select",
                    )

                    # Sync multiselect selection back to expanded_ivf_clusters
                    st.session_state["expanded_ivf_clusters"] = set(selected_clusters)

                with col_viz:
                    with st.spinner("Generating cluster visualization..."):
                        expanded_clusters = st.session_state.get("expanded_ivf_clusters", set())
                        fig = build_ivf_cluster_figure(
                            embeddings,
                            chunks,
                            ivf_structure,
                            title=f"{current_index_type.upper()} Clusters",
                            expanded_clusters=expanded_clusters,
                        )
                        st.plotly_chart(fig, width="stretch")

            elif viz_mode == "Cluster Details":
                # Cluster selector
                col_cluster, col_search = st.columns([1, 1])

                with col_cluster:
                    cluster_id = st.number_input(
                        "Select cluster ID",
                        min_value=0,
                        max_value=ivf_structure.nlist - 1,
                        value=0,
                        help="Enter a cluster ID to see its contents",
                    )

                with col_search:
                    search_chunk_id = st.number_input(
                        "Search for chunk ID (optional)",
                        min_value=-1,
                        max_value=len(chunks) - 1,
                        value=-1,
                        help="Enter a chunk ID to find which cluster it belongs to (-1 to skip)",
                    )

                # If searching for a chunk, show its cluster
                if search_chunk_id >= 0:
                    found_cluster = ivf_structure.assignments[search_chunk_id]
                    if found_cluster == cluster_id:
                        st.success(f"✅ Chunk {search_chunk_id} is in Cluster {cluster_id}")
                    else:
                        st.info(
                            f"ℹ️ Chunk {search_chunk_id} is in Cluster {found_cluster} (not Cluster {cluster_id})"
                        )

                cluster_size = ivf_structure.cluster_sizes[cluster_id]
                st.markdown(f"**Cluster {cluster_id}**: {cluster_size} vectors")

                # Get ALL chunks in this cluster
                cluster_chunks = get_chunks_in_cluster(
                    cluster_id, ivf_structure, chunks, max_chunks=cluster_size
                )

                if cluster_chunks:
                    # Pagination
                    chunks_per_page = 20
                    total_pages = (len(cluster_chunks) + chunks_per_page - 1) // chunks_per_page

                    if total_pages > 1:
                        page = st.slider(
                            f"Page (showing {chunks_per_page} chunks per page)",
                            min_value=1,
                            max_value=total_pages,
                            value=1,
                        )
                        start_idx = (page - 1) * chunks_per_page
                        end_idx = min(start_idx + chunks_per_page, len(cluster_chunks))
                        st.caption(
                            f"Showing chunks {start_idx + 1}-{end_idx} of {len(cluster_chunks)}"
                        )
                    else:
                        start_idx = 0
                        end_idx = len(cluster_chunks)

                    for idx, text in cluster_chunks[start_idx:end_idx]:
                        preview = text[:50] + "..." if len(text) > 50 else text
                        with st.expander(f"Chunk {idx}: {preview}"):
                            st.text_area(
                                "Full text",
                                chunks[idx],
                                height=150,
                                key=f"cluster_chunk_{idx}",
                            )
                else:
                    st.info("No chunks in this cluster.")

    # HNSW Visualization
    elif current_index_type == "hnsw":
        hnsw_structure = st.session_state.get("hnsw_structure")

        if hnsw_structure is None:
            st.warning("Index structure not available. Try rebuilding the index.")
        else:
            if viz_mode == "Index Structure":
                col_viz, col_stats = st.columns([3, 1])

                with col_stats:
                    st.markdown(build_hnsw_graph_stats_text(hnsw_structure))

                with col_viz:
                    with st.spinner("Generating graph visualization..."):
                        fig = build_hnsw_graph_figure(
                            embeddings,
                            chunks,
                            hnsw_structure,
                            title="HNSW Graph",
                        )
                        st.plotly_chart(fig, width="stretch")

            elif viz_mode == "Layer View":
                # Compute conceptual layers
                layer_info = compute_hnsw_conceptual_layers(hnsw_structure, n_layers=4)

                col_viz, col_stats = st.columns([3, 1])

                with col_stats:
                    st.markdown(build_hnsw_layer_stats_text(layer_info))

                # Layer selector
                layer_options = ["All Layers"] + [
                    f"Layer {l.layer_id}: {l.description}" for l in layer_info
                ]
                selected_layer_name = st.selectbox("Select Layer", layer_options)

                if selected_layer_name == "All Layers":
                    selected_layer = None
                else:
                    selected_layer = int(selected_layer_name.split(":")[0].replace("Layer ", ""))

                with col_viz:
                    with st.spinner("Generating layer visualization..."):
                        fig = build_hnsw_layer_figure(
                            embeddings,
                            chunks,
                            hnsw_structure,
                            layer_info,
                            selected_layer=selected_layer,
                            title="HNSW Conceptual Layers",
                        )
                        st.plotly_chart(fig, width="stretch")

                # Show layer details
                if selected_layer is not None:
                    layer = layer_info[selected_layer]
                    st.markdown(f"### Layer {layer.layer_id} Chunks")
                    st.caption(f"{layer.description} - {layer.node_count} nodes")

                    # Show sample chunks from this layer
                    sample_indices = layer.node_indices[:20]
                    for idx in sample_indices:
                        preview = (
                            chunks[idx][:50] + "..." if len(chunks[idx]) > 50 else chunks[idx]
                        )
                        with st.expander(
                            f"Chunk {idx} (degree: {hnsw_structure.degrees[idx]}): {preview}"
                        ):
                            st.text_area(
                                "Full text",
                                chunks[idx],
                                height=150,
                                key=f"layer_chunk_{idx}",
                            )

            elif viz_mode == "Graph Details":
                # Node selector
                chunk_idx = st.number_input(
                    "Select chunk ID",
                    min_value=0,
                    max_value=len(chunks) - 1,
                    value=0,
                    help="Enter a chunk ID to see its neighbors",
                )

                neighbors = get_chunk_neighbors(
                    chunk_idx, hnsw_structure, chunks, max_neighbors=20
                )
                st.markdown(f"**Chunk {chunk_idx}** - {len(neighbors)} neighbors (sampled)")

                with st.expander("Selected chunk text", expanded=True):
                    st.text_area("Full text", chunks[chunk_idx], height=150, key="selected_chunk")

                if neighbors:
                    st.markdown("**Connected neighbors:**")
                    for idx, text in neighbors:
                        with st.expander(f"Neighbor {idx}: {text[:50]}..."):
                            st.text_area(
                                "Full text",
                                chunks[idx],
                                height=150,
                                key=f"neighbor_{idx}",
                            )
                else:
                    st.info("No neighbors found (graph edges may not include this node).")

    # PQ Visualization (only has PQ Codebook mode)
    elif current_index_type == "pq" and viz_mode == "PQ Codebook":
        pq_structure = st.session_state.get("pq_structure")

        if pq_structure is None:
            st.warning("Index structure not available. Try rebuilding the index.")
        else:
            col_viz, col_stats = st.columns([3, 1])

            with col_stats:
                st.markdown(build_pq_stats_text(pq_structure))

            with col_viz:
                with st.spinner("Generating codebook visualization..."):
                    fig = build_pq_codebook_figure(pq_structure, title="PQ Codebook")
                    st.plotly_chart(fig, width="stretch")

    # IVFPQ - show both IVF clusters and PQ codebook option
    if current_index_type == "ivfpq" and viz_mode == "PQ Codebook":
        pq_structure = st.session_state.get("pq_structure")

        if pq_structure is None:
            st.warning("PQ structure not available.")
        else:
            col_viz, col_stats = st.columns([3, 1])

            with col_stats:
                st.markdown(build_pq_stats_text(pq_structure))

            with col_viz:
                with st.spinner("Generating codebook visualization..."):
                    fig = build_pq_codebook_figure(pq_structure, title="IVFPQ Codebook")
                    st.plotly_chart(fig, width="stretch")
