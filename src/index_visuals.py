"""Index structure visualization helpers."""

from __future__ import annotations

import logging

import numpy as np

from src.index_structures import (
    HNSWLayerInfo,
    HNSWStructure,
    IVFStructure,
    PQStructure,
    _truncate_text,
    compute_cluster_stats,
    compute_graph_stats,
)

logger = logging.getLogger(__name__)


def _apply_pca_3d(vectors: np.ndarray) -> np.ndarray:
    """Apply PCA to reduce vectors to 3 dimensions."""
    from sklearn.decomposition import PCA

    if vectors.shape[0] < 3:
        # Not enough points for PCA, pad with zeros
        coords = np.zeros((vectors.shape[0], 3), dtype=np.float32)
        coords[:, : min(vectors.shape[1], 3)] = vectors[:, :3]
        return coords

    n_components = min(3, vectors.shape[0], vectors.shape[1])
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(vectors)

    # Pad to 3D if needed
    if coords.shape[1] < 3:
        padding = np.zeros((coords.shape[0], 3 - coords.shape[1]))
        coords = np.hstack([coords, padding])

    return coords


def _generate_distinct_colors(n_colors: int) -> list[str]:
    """Generate n distinct, highly contrasting colors for cluster visualization."""
    import colorsys

    # Combined qualitative palettes with maximally distinct colors
    # These are hand-picked for maximum visual distinction
    distinct_palette = [
        "#e6194B",  # Red
        "#3cb44b",  # Green
        "#4363d8",  # Blue
        "#f58231",  # Orange
        "#911eb4",  # Purple
        "#42d4f4",  # Cyan
        "#f032e6",  # Magenta
        "#bfef45",  # Lime
        "#fabed4",  # Pink
        "#469990",  # Teal
        "#dcbeff",  # Lavender
        "#9A6324",  # Brown
        "#fffac8",  # Beige
        "#800000",  # Maroon
        "#aaffc3",  # Mint
        "#808000",  # Olive
        "#ffd8b1",  # Apricot
        "#000075",  # Navy
        "#a9a9a9",  # Grey
        "#ffffff",  # White
        "#e6beff",  # Light purple
        "#ff4500",  # OrangeRed
        "#2e8b57",  # SeaGreen
        "#00ced1",  # DarkTurquoise
        "#ff1493",  # DeepPink
        "#1e90ff",  # DodgerBlue
        "#ffd700",  # Gold
        "#7b68ee",  # MediumSlateBlue
        "#00fa9a",  # MediumSpringGreen
        "#dc143c",  # Crimson
    ]

    if n_colors <= len(distinct_palette):
        return distinct_palette[:n_colors]

    # For more colors, generate using HSL with golden ratio for maximum spread
    colors = list(distinct_palette)

    # Use golden ratio to spread hues evenly
    golden_ratio = 0.618033988749895
    h = 0.0

    # Generate additional colors
    saturation_levels = [0.7, 0.9, 0.5]
    lightness_levels = [0.5, 0.65, 0.35]

    while len(colors) < n_colors:
        for s in saturation_levels:
            for l in lightness_levels:
                if len(colors) >= n_colors:
                    break
                # Convert HSL to RGB to Hex
                r, g, b = colorsys.hls_to_rgb(h, l, s)
                hex_color = "#{:02x}{:02x}{:02x}".format(
                    int(r * 255), int(g * 255), int(b * 255)
                )
                # Avoid colors too similar to existing ones
                if hex_color not in colors:
                    colors.append(hex_color)
            if len(colors) >= n_colors:
                break
        h = (h + golden_ratio) % 1.0

    return colors[:n_colors]


def build_ivf_cluster_figure(
    embeddings: np.ndarray,
    texts: list[str],
    ivf_structure: IVFStructure,
    title: str = "IVF Clusters",
    show_centroids: bool = True,
    max_points: int = 10000,
    expanded_clusters: set[int] | None = None,
):
    """Build a Plotly 3D figure showing IVF clusters with interactive expansion."""
    import plotly.graph_objects as go

    if expanded_clusters is None:
        expanded_clusters = set()

    vectors = np.asarray(embeddings, dtype=np.float32)
    n_vectors = vectors.shape[0]
    nlist = ivf_structure.nlist

    # Create distinct colors for clusters
    colors = _generate_distinct_colors(nlist)

    # Always compute PCA on all vectors + centroids for consistent coordinates
    all_vectors = np.vstack([vectors, ivf_structure.centroids])
    coords_all = _apply_pca_3d(all_vectors)
    coords_vectors = coords_all[:n_vectors]
    coords_centroids = coords_all[n_vectors:]

    # Create figure
    fig = go.Figure()

    # FIRST: Add centroid markers (trace 0)
    centroid_hover = []
    for i in range(nlist):
        expanded_marker = " [EXPANDED]" if i in expanded_clusters else ""
        centroid_hover.append(
            f"<b>Centroid {i}</b>{expanded_marker}<br>"
            f"Cluster size: {ivf_structure.cluster_sizes[i]} vectors"
        )

    centroid_colors = [colors[i % len(colors)] for i in range(nlist)]
    # Mark expanded centroids with different symbol
    centroid_symbols = [
        "diamond-open" if i in expanded_clusters else "diamond" for i in range(nlist)
    ]

    fig.add_trace(
        go.Scatter3d(
            x=coords_centroids[:, 0],
            y=coords_centroids[:, 1],
            z=coords_centroids[:, 2],
            mode="markers",
            marker=dict(
                size=14,
                color=centroid_colors,
                symbol=centroid_symbols,
                opacity=1.0,
                line=dict(color="black", width=2),
            ),
            text=centroid_hover,
            hoverinfo="text",
            customdata=np.arange(nlist),  # Cluster IDs for click detection
            name="Centroids",
        )
    )

    # THEN: Add vector points only for expanded clusters
    if expanded_clusters:
        for cluster_id in sorted(expanded_clusters):
            if cluster_id >= nlist:
                continue

            # Get vectors in this cluster
            cluster_mask = ivf_structure.assignments == cluster_id
            cluster_indices = np.where(cluster_mask)[0]

            # Sample if too many vectors in this cluster
            if len(cluster_indices) > max_points // max(1, len(expanded_clusters)):
                sample_size = max_points // max(1, len(expanded_clusters))
                cluster_indices = np.random.choice(
                    cluster_indices, sample_size, replace=False
                )

            if len(cluster_indices) == 0:
                continue

            # Get coordinates and texts for this cluster
            cluster_coords = coords_vectors[cluster_indices]
            cluster_texts = [texts[i] for i in cluster_indices]
            cluster_color = colors[cluster_id % len(colors)]

            # Prepare hover text
            hover_texts = []
            for idx, text in zip(cluster_indices, cluster_texts):
                truncated = _truncate_text(text)
                hover_texts.append(
                    f"<b>Chunk {idx}</b><br>"
                    f"Cluster: {cluster_id} ({ivf_structure.cluster_sizes[cluster_id]} vectors)<br>"
                    f"Text: {truncated}"
                )

            fig.add_trace(
                go.Scatter3d(
                    x=cluster_coords[:, 0],
                    y=cluster_coords[:, 1],
                    z=cluster_coords[:, 2],
                    mode="markers",
                    marker=dict(
                        size=4,
                        color=cluster_color,
                        opacity=0.7,
                    ),
                    text=hover_texts,
                    hoverinfo="text",
                    customdata=cluster_indices,
                    name=f"Cluster {cluster_id} ({len(cluster_indices)} pts)",
                )
            )

    # Build subtitle
    n_expanded = len(expanded_clusters)
    if n_expanded == 0:
        subtitle = f"{n_vectors} vectors in {nlist} clusters (select from dropdown to expand)"
    else:
        subtitle = f"{n_vectors} vectors in {nlist} clusters ({n_expanded} expanded)"

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{subtitle}</sub>",
            x=0.5,
        ),
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3",
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def build_ivf_cluster_stats_text(ivf_structure: IVFStructure) -> str:
    """Build a text summary of IVF cluster statistics."""
    stats = compute_cluster_stats(ivf_structure)

    lines = [
        f"**Clusters:** {stats['n_clusters']}",
        f"**Total Vectors:** {stats['total_vectors']}",
        f"**Cluster Sizes:**",
        f"  - Min: {stats['min_cluster_size']}",
        f"  - Max: {stats['max_cluster_size']}",
        f"  - Mean: {stats['mean_cluster_size']:.1f}",
        f"  - Std: {stats['std_cluster_size']:.1f}",
    ]

    if stats["empty_clusters"] > 0:
        lines.append(f"  - Empty: {stats['empty_clusters']}")

    return "\n".join(lines)


def build_hnsw_graph_figure(
    embeddings: np.ndarray,
    texts: list[str],
    hnsw_structure: HNSWStructure,
    title: str = "HNSW Graph",
    max_points: int = 5000,
    max_edges: int = 5000,
):
    """Build a Plotly 3D figure showing HNSW graph structure."""
    import plotly.graph_objects as go

    vectors = np.asarray(embeddings, dtype=np.float32)
    n_vectors = vectors.shape[0]
    edges = hnsw_structure.edges
    degrees = hnsw_structure.degrees

    # Sample points if too many
    if n_vectors > max_points:
        sample_idx = np.random.choice(n_vectors, max_points, replace=False)
        sample_set = set(sample_idx)
        vectors_sample = vectors[sample_idx]
        texts_sample = [texts[i] for i in sample_idx]
        degrees_sample = degrees[sample_idx]

        # Remap indices for sampled points
        old_to_new = {old: new for new, old in enumerate(sample_idx)}

        # Filter edges to only include sampled points
        edges_sample = []
        for src, tgt in edges:
            if src in sample_set and tgt in sample_set:
                edges_sample.append((old_to_new[src], old_to_new[tgt]))

        logger.info(
            "Sampled %d/%d points, %d/%d edges for visualization",
            max_points,
            n_vectors,
            len(edges_sample),
            len(edges),
        )
    else:
        sample_idx = np.arange(n_vectors)
        vectors_sample = vectors
        texts_sample = texts
        degrees_sample = degrees
        edges_sample = edges

    # Apply PCA
    coords = _apply_pca_3d(vectors_sample)

    # Limit edges if still too many
    if len(edges_sample) > max_edges:
        edges_sample = edges_sample[:max_edges]

    # Color nodes by degree (connectivity)
    # Normalize degrees for color mapping
    if degrees_sample.max() > 0:
        degree_normalized = degrees_sample / degrees_sample.max()
    else:
        degree_normalized = np.zeros_like(degrees_sample, dtype=np.float32)

    # Prepare hover text
    hover_texts = []
    for idx, text, degree in zip(sample_idx, texts_sample, degrees_sample):
        truncated = _truncate_text(text)
        hover_texts.append(
            f"<b>Chunk {idx}</b><br>"
            f"Connections: {degree}<br>"
            f"Text: {truncated}"
        )

    # Create figure
    fig = go.Figure()

    # Add edges first (so they're behind nodes)
    if edges_sample:
        # Build edge traces
        edge_x = []
        edge_y = []
        edge_z = []

        for src, tgt in edges_sample:
            edge_x.extend([coords[src, 0], coords[tgt, 0], None])
            edge_y.extend([coords[src, 1], coords[tgt, 1], None])
            edge_z.extend([coords[src, 2], coords[tgt, 2], None])

        fig.add_trace(
            go.Scatter3d(
                x=edge_x,
                y=edge_y,
                z=edge_z,
                mode="lines",
                line=dict(color="rgba(150, 150, 150, 0.3)", width=1),
                hoverinfo="skip",
                name="Edges",
            )
        )

    # Add node points
    fig.add_trace(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers",
            marker=dict(
                size=5,
                color=degree_normalized,
                colorscale="Viridis",
                opacity=0.8,
                colorbar=dict(
                    title="Degree",
                    thickness=15,
                    len=0.5,
                ),
            ),
            text=hover_texts,
            hoverinfo="text",
            customdata=np.column_stack([sample_idx, degrees_sample]),
            name="Nodes",
        )
    )

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{n_vectors} nodes, {len(edges)} edges (M={hnsw_structure.M})</sub>",
            x=0.5,
        ),
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3",
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def build_hnsw_graph_stats_text(hnsw_structure: HNSWStructure) -> str:
    """Build a text summary of HNSW graph statistics."""
    stats = compute_graph_stats(hnsw_structure)

    lines = [
        f"**Nodes:** {stats['n_nodes']}",
        f"**Edges:** {stats['n_edges']} (sampled)",
        f"**Parameters:**",
        f"  - M: {stats['M']}",
        f"  - ef_construction: {stats['ef_construction']}",
        f"**Degree Distribution:**",
        f"  - Min: {stats['min_degree']}",
        f"  - Max: {stats['max_degree']}",
        f"  - Mean: {stats['mean_degree']:.1f}",
    ]

    return "\n".join(lines)


def build_hnsw_layer_figure(
    embeddings: np.ndarray,
    texts: list[str],
    hnsw_structure: HNSWStructure,
    layer_info: list[HNSWLayerInfo],
    selected_layer: int | None = None,
    title: str = "HNSW Conceptual Layers",
    max_points: int = 5000,
    max_edges: int = 3000,
):
    """Build a Plotly 3D figure showing HNSW conceptual layers."""
    import plotly.graph_objects as go

    vectors = np.asarray(embeddings, dtype=np.float32)
    n_vectors = vectors.shape[0]
    edges = hnsw_structure.edges
    degrees = hnsw_structure.degrees

    # Apply PCA to all vectors
    coords = _apply_pca_3d(vectors)

    # Layer colors (from bottom to top: blue -> green -> orange -> red)
    layer_colors = ["#636EFA", "#00CC96", "#FFA15A", "#EF553B"]

    fig = go.Figure()

    # If showing all layers, add vertical offset to separate them visually
    if selected_layer is None:
        z_offsets = [0, 2, 4, 6]  # Vertical separation between layers
    else:
        z_offsets = [0, 0, 0, 0]  # No offset when showing single layer

    # Track which nodes are shown (for edge filtering)
    shown_nodes = set()

    for layer in layer_info:
        layer_id = layer.layer_id

        # Skip if we're showing only a specific layer
        if selected_layer is not None and layer_id != selected_layer:
            continue

        node_indices = layer.node_indices

        # Sample if too many nodes
        if len(node_indices) > max_points // len(layer_info):
            sample_size = max_points // len(layer_info)
            node_indices = np.random.choice(node_indices, sample_size, replace=False)

        shown_nodes.update(node_indices)

        # Get coordinates for this layer's nodes
        layer_coords = coords[node_indices].copy()

        # Add vertical offset for layer separation
        if selected_layer is None and layer_id < len(z_offsets):
            layer_coords[:, 2] += z_offsets[layer_id]

        # Prepare hover text
        hover_texts = []
        for idx in node_indices:
            truncated = _truncate_text(texts[idx])
            hover_texts.append(
                f"<b>Chunk {idx}</b><br>"
                f"Layer: {layer_id} ({layer.description})<br>"
                f"Degree: {degrees[idx]}<br>"
                f"Text: {truncated}"
            )

        # Add nodes for this layer
        fig.add_trace(
            go.Scatter3d(
                x=layer_coords[:, 0],
                y=layer_coords[:, 1],
                z=layer_coords[:, 2],
                mode="markers",
                marker=dict(
                    size=4 + layer_id * 2,  # Larger markers for upper layers
                    color=layer_colors[layer_id % len(layer_colors)],
                    opacity=0.8,
                ),
                text=hover_texts,
                hoverinfo="text",
                name=f"Layer {layer_id}: {layer.description} ({layer.node_count} nodes)",
            )
        )

    # Add edges (only between shown nodes)
    if edges and len(shown_nodes) > 0:
        edge_x = []
        edge_y = []
        edge_z = []

        edge_count = 0
        for src, tgt in edges:
            if src in shown_nodes and tgt in shown_nodes and edge_count < max_edges:
                src_coords = coords[src].copy()
                tgt_coords = coords[tgt].copy()

                # Add z offset based on node's layer
                if selected_layer is None:
                    for layer in layer_info:
                        if src in set(layer.node_indices):
                            src_coords[2] += z_offsets[layer.layer_id]
                            break
                    for layer in layer_info:
                        if tgt in set(layer.node_indices):
                            tgt_coords[2] += z_offsets[layer.layer_id]
                            break

                edge_x.extend([src_coords[0], tgt_coords[0], None])
                edge_y.extend([src_coords[1], tgt_coords[1], None])
                edge_z.extend([src_coords[2], tgt_coords[2], None])
                edge_count += 1

        if edge_x:
            fig.add_trace(
                go.Scatter3d(
                    x=edge_x,
                    y=edge_y,
                    z=edge_z,
                    mode="lines",
                    line=dict(color="rgba(150, 150, 150, 0.2)", width=1),
                    hoverinfo="skip",
                    name="Edges",
                    showlegend=False,
                )
            )

    # Update layout
    layer_desc = f"Layer {selected_layer}" if selected_layer is not None else "All Layers"
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{n_vectors} nodes - {layer_desc}</sub>",
            x=0.5,
        ),
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3 (+ layer offset)" if selected_layer is None else "PC3",
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def build_hnsw_layer_stats_text(layer_info: list[HNSWLayerInfo]) -> str:
    """Build a text summary of HNSW conceptual layers."""
    lines = [
        "**Conceptual Layers**",
        "(Based on node degree)",
        "",
    ]

    for layer in reversed(layer_info):  # Top to bottom
        lines.append(
            f"**Layer {layer.layer_id}**: {layer.node_count} nodes "
            f"(degree {layer.min_degree}-{layer.max_degree})"
        )
        lines.append(f"  *{layer.description}*")

    lines.extend(
        [
            "",
            "---",
            "*Note: Real HNSW layers are determined",
            "during index construction. This view",
            "groups nodes by connectivity to",
            "approximate the hierarchical structure.*",
        ]
    )

    return "\n".join(lines)


def build_pq_codebook_figure(
    pq_structure: PQStructure,
    title: str = "PQ Codebook Usage",
):
    """Build a Plotly heatmap showing PQ codebook usage."""
    import plotly.graph_objects as go

    m = pq_structure.m
    ksub = pq_structure.ksub
    codes = pq_structure.codes

    # If we have codes, compute usage frequency
    if codes.size > 0:
        # Count usage of each code in each sub-quantizer
        usage = np.zeros((m, ksub), dtype=np.int32)
        for sub_idx in range(m):
            sub_codes = codes[:, sub_idx]
            for code in sub_codes:
                if 0 <= code < ksub:
                    usage[sub_idx, code] += 1

        # Normalize to percentage
        n_vectors = codes.shape[0]
        usage_pct = (usage / n_vectors * 100).astype(np.float32)

        hover_text = []
        for sub_idx in range(m):
            row_hover = []
            for code_idx in range(ksub):
                count = usage[sub_idx, code_idx]
                pct = usage_pct[sub_idx, code_idx]
                row_hover.append(
                    f"Sub-quantizer: {sub_idx}<br>"
                    f"Code: {code_idx}<br>"
                    f"Usage: {count} vectors ({pct:.1f}%)"
                )
            hover_text.append(row_hover)

        fig = go.Figure(
            data=go.Heatmap(
                z=usage_pct,
                x=list(range(ksub)),
                y=[f"Sub {i}" for i in range(m)],
                colorscale="Viridis",
                hovertext=hover_text,
                hoverinfo="text",
                colorbar=dict(
                    title="Usage %",
                    thickness=15,
                ),
            )
        )

        subtitle = f"{n_vectors} vectors encoded with m={m}, {ksub} codes each"

    else:
        # No codes available - show codebook structure only
        # Compute average norm of centroids per sub-quantizer
        codebook = pq_structure.codebook  # (m, ksub, dsub)
        centroid_norms = np.linalg.norm(codebook, axis=2)  # (m, ksub)

        hover_text = []
        for sub_idx in range(m):
            row_hover = []
            for code_idx in range(ksub):
                norm = centroid_norms[sub_idx, code_idx]
                row_hover.append(
                    f"Sub-quantizer: {sub_idx}<br>"
                    f"Code: {code_idx}<br>"
                    f"Centroid norm: {norm:.3f}"
                )
            hover_text.append(row_hover)

        fig = go.Figure(
            data=go.Heatmap(
                z=centroid_norms,
                x=list(range(ksub)),
                y=[f"Sub {i}" for i in range(m)],
                colorscale="Viridis",
                hovertext=hover_text,
                hoverinfo="text",
                colorbar=dict(
                    title="Centroid Norm",
                    thickness=15,
                ),
            )
        )

        subtitle = f"Codebook structure: m={m}, {ksub} centroids each (codes not available)"

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{subtitle}</sub>",
            x=0.5,
        ),
        xaxis_title="Code ID",
        yaxis_title="Sub-quantizer",
        margin=dict(l=0, r=0, t=80, b=0),
    )

    return fig


def build_pq_stats_text(pq_structure: PQStructure) -> str:
    """Build a text summary of PQ structure statistics."""
    m = pq_structure.m
    ksub = pq_structure.ksub
    dsub = pq_structure.dsub
    nbits = pq_structure.nbits
    codes = pq_structure.codes

    # Calculate compression ratio
    original_dim = m * dsub
    compressed_bytes = m * (nbits / 8)
    original_bytes = original_dim * 4  # float32
    compression_ratio = original_bytes / compressed_bytes

    lines = [
        f"**Sub-quantizers (m):** {m}",
        f"**Codes per sub (2^nbits):** {ksub}",
        f"**Bits per code:** {nbits}",
        f"**Dimension per sub:** {dsub}",
        f"**Original dimension:** {original_dim}",
        f"**Compression:**",
        f"  - Original: {original_bytes:.0f} bytes/vector",
        f"  - Compressed: {compressed_bytes:.1f} bytes/vector",
        f"  - Ratio: {compression_ratio:.1f}x",
    ]

    if codes.size > 0:
        n_vectors = codes.shape[0]
        lines.append(f"**Encoded vectors:** {n_vectors}")

        # Code diversity per sub-quantizer
        diversities = []
        for sub_idx in range(m):
            unique_codes = len(np.unique(codes[:, sub_idx]))
            diversities.append(unique_codes)
        avg_diversity = np.mean(diversities)
        lines.append(f"**Avg code diversity:** {avg_diversity:.1f} / {ksub}")

    return "\n".join(lines)
