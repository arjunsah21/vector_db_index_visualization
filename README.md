# Vector Index Visualization

## Overview

An interactive Streamlit application for **learning and exploring vector indexing algorithms**. 

### Key Features

- **Document Ingestion**: Load PDF, DOCX, TXT, Markdown files with intelligent chunking
- **Embedding Generation**: Convert text chunks to 384-dim vectors using sentence-transformers
- **Multiple Index Types**: Build and compare Flat, IVF, PQ, IVFPQ (FAISS) and HNSW indexes
- **Semantic Search**: Find similar chunks using nearest-neighbor search
- **3D Embedding Visualization**: 
  - Arize Phoenix for interactive exploration with retrieval links
  - Plotly fallback for offline use
  - Multi-query tracking with color-coded connections
- **Index Structure Visualization**:
  - **IVF**: See how vectors cluster with centroid markers
  - **HNSW**: Visualize the navigable graph connections
  - **PQ**: Explore codebook usage heatmaps
- **Chunk Explorer**: Inspect any chunk with its cluster assignment, neighbors, and full text
- **Persistence**: Save and reload your vector store across sessions

Perfect for understanding how vector databases work under the hood.

---

## Supported Document Formats

- **PDF**: Text extraction with PyMuPDF, falls back to unstructured for
  scanned PDFs with images, diagrams, and formulas (OCR support)
- **DOCX**: Full text and table extraction via python-docx
- **TXT/Markdown**: Plain text with structure-aware chunking

## Chunking

Uses LangChain's RecursiveCharacterTextSplitter for intelligent chunking:
- Respects document structure (paragraphs, sentences)
- Custom separators for Markdown (headers) and code
- Configurable chunk size and overlap
- Falls back to simple character splits if needed

---

## Deep Dive: Embeddings & 3D Visualization

### What Are Embeddings?

Embeddings are dense numerical representations of text that capture semantic meaning.
Unlike keyword search, embeddings understand that "car" and "automobile" are similar
even though they share no letters.

### The Embedder: Sentence Transformers

This project uses **`sentence-transformers/all-MiniLM-L6-v2`**, a lightweight but
powerful embedding model.

#### Model Specifications

| Property | Value |
|----------|-------|
| Output Dimensions | 384 |
| Max Sequence Length | 256 tokens |
| Model Size | ~90 MB |
| Speed | ~14,000 sentences/sec (GPU) |
| Training | Trained on 1B+ sentence pairs |

#### How It Works

```
Input Text                    Neural Network                 Output Vector
─────────────────────────────────────────────────────────────────────────────

"The cat sat on the mat"  →   [Transformer Layers]    →    [0.023, -0.156, 0.089, 
                              [Attention Mechanism]         0.234, -0.045, 0.178,
                              [Pooling Layer]               ... 378 more values]
                                                            
                                                            Total: 384 dimensions
```

#### Why 384 Dimensions?

Each dimension captures a different aspect of meaning:

```
Dimension examples (conceptual, not actual):
─────────────────────────────────────────────
Dim 1:   Formality        (formal ←──────→ casual)
Dim 2:   Sentiment        (negative ←────→ positive)
Dim 3:   Topic: Tech      (low ←─────────→ high)
Dim 4:   Tense            (past ←────────→ future)
Dim 5:   Concreteness     (abstract ←────→ concrete)
...
Dim 384: [some learned feature]

The model learns these dimensions automatically during training.
We can't easily interpret what each dimension means, but together
they create a rich semantic space where similar meanings cluster.
```

#### Popular Embedding Models Comparison

| Model | Dimensions | Quality | Speed | Use Case |
|-------|-----------|---------|-------|----------|
| all-MiniLM-L6-v2 | 384 | Good | Fast | General purpose, this project |
| all-mpnet-base-v2 | 768 | Better | Medium | Higher quality needs |
| text-embedding-ada-002 (OpenAI) | 1536 | Excellent | API | Production systems |
| text-embedding-3-large (OpenAI) | 3072 | Best | API | Maximum quality |
| e5-large-v2 | 1024 | Excellent | Slow | Research, benchmarks |
| BGE-large | 1024 | Excellent | Slow | Multilingual |

### The Visualization Challenge: 384D → 3D

#### The Problem

Humans can only perceive 3 dimensions. Our embeddings live in 384 dimensions.
How do we visualize them?

```
384-Dimensional Space              3-Dimensional Space
(Where embeddings actually live)   (What we can see)

    [0.02, -0.15, 0.08, 0.23,          
     -0.04, 0.17, 0.31, -0.09,              z
     0.14, -0.22, 0.05, 0.19,               │    • point
     ... 372 more values ...]               │   /
                                            │  /
           ↓                                │ /
     Dimensionality                         └───────── y
       Reduction                           /
           ↓                              /
                                         x
    [1.23, -0.45, 2.67]           
    (x, y, z coordinates)
```

### Dimensionality Reduction Techniques

#### 1. PCA (Principal Component Analysis)

**Used in this project for the Plotly fallback visualization.**

**Concept:** Find the directions of maximum variance and project onto them.

```
Original 2D data:                After PCA rotation:
                                 
    •  •                         PC1 (most variance)
  •    •  •                        ↑
    •  •  •                        │  • • • • • •
      •  •                         │  • • • • •
    •    •                         └──────────────→ PC2
                                   
The first principal component captures the direction
where data varies the most. We keep top 3 for 3D viz.
```

**How PCA Works (Step by Step):**

```
Step 1: Center the data (subtract mean)
─────────────────────────────────────────
Original:  [0.5, 0.3, 0.8, ...]
Mean:      [0.4, 0.4, 0.5, ...]
Centered:  [0.1, -0.1, 0.3, ...]

Step 2: Compute covariance matrix
─────────────────────────────────────────
Measures how dimensions vary together.
384×384 matrix showing correlations.

Step 3: Find eigenvectors (principal components)
─────────────────────────────────────────
These are the "directions" of maximum variance.
Eigenvalues tell us how much variance each captures.

Step 4: Project onto top 3 components
─────────────────────────────────────────
384D vector • PC1 → x coordinate
384D vector • PC2 → y coordinate  
384D vector • PC3 → z coordinate
```

**Variance Explained:**
```
Typical variance captured by top components:

PC1: ████████████████████░░░░░░░░░░  ~35%
PC2: ██████████░░░░░░░░░░░░░░░░░░░░  ~15%
PC3: ██████░░░░░░░░░░░░░░░░░░░░░░░░  ~10%
─────────────────────────────────────────
Total captured in 3D:              ~60%

We lose ~40% of the information, but the most
important structure is preserved!
```

**Pros:**
- Very fast (linear algebra)
- Deterministic (same input → same output)
- Preserves global structure

**Cons:**
- Only captures linear relationships
- May miss non-linear clusters

#### 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)

**Often used in Phoenix for embedding visualization.**

**Concept:** Preserve local neighborhoods. Points close in high-D should be close in low-D.

```
High-dimensional space:          t-SNE output:
                                 
Cluster A    Cluster B           Cluster A    Cluster B
  • • •        • • •               • • •        • • •
  • • •        • • •               • • •        • • •
                                 
      Cluster C                        Cluster C
        • • •                            • • •
        • • •                            • • •

t-SNE excels at revealing clusters!
```

**How t-SNE Works:**

```
Step 1: Compute pairwise similarities in high-D
─────────────────────────────────────────────────
For each pair of points, calculate probability
that they would be neighbors (Gaussian kernel).

     P(i,j) ∝ exp(-||xi - xj||² / 2σ²)

Step 2: Initialize random low-D positions
─────────────────────────────────────────────────
Start with random x, y, z coordinates.

Step 3: Iteratively adjust positions
─────────────────────────────────────────────────
Minimize the difference between high-D and low-D
similarities using gradient descent.

     - If points should be close but aren't → pull together
     - If points should be far but aren't → push apart

Step 4: After many iterations, clusters emerge
─────────────────────────────────────────────────
```

**The "Perplexity" Parameter:**
```
Perplexity ≈ effective number of neighbors considered

Low perplexity (5-10):     High perplexity (30-50):
┌─────────────────────┐    ┌─────────────────────┐
│  •••    •••    •••  │    │     ••••••••••      │
│  •••    •••    •••  │    │     ••••••••••      │
│     •••    •••      │    │     ••••••••••      │
└─────────────────────┘    └─────────────────────┘
Many small clusters        Fewer, larger clusters
(local structure)          (global structure)

Typical: 30 for most datasets
```

**Pros:**
- Excellent at revealing clusters
- Captures non-linear relationships
- Beautiful visualizations

**Cons:**
- Slow (O(n²) or O(n log n) with approximations)
- Non-deterministic (different runs → different layouts)
- Distances between clusters are NOT meaningful
- Can create artificial clusters

#### 3. UMAP (Uniform Manifold Approximation and Projection)

**Also commonly used in Phoenix.**

**Concept:** Similar to t-SNE but faster and preserves more global structure.

```
UMAP vs t-SNE comparison:

t-SNE output:                    UMAP output:
┌─────────────────────┐          ┌─────────────────────┐
│  ••••      ••••     │          │  ••••   ──   ••••   │
│  ••••      ••••     │          │  ••••         ••••  │
│       ••••          │          │       ••••          │
│       ••••          │          │       ••••          │
└─────────────────────┘          └─────────────────────┘
Clusters clearly visible         Clusters + relative distances
but distances arbitrary          are more meaningful
```

**How UMAP Works:**

```
Step 1: Build a fuzzy topological representation
─────────────────────────────────────────────────
Create a weighted graph where edge weights represent
the probability that points are connected.

Step 2: Optimize low-D layout
─────────────────────────────────────────────────
Find positions that preserve this graph structure.
Uses stochastic gradient descent with negative sampling.

Key parameters:
- n_neighbors: Size of local neighborhood (like perplexity)
- min_dist: How tightly points can pack together
```

**Pros:**
- Much faster than t-SNE
- Better preserves global structure
- More consistent across runs
- Scales to millions of points

**Cons:**
- Hyperparameters affect results significantly
- Can still distort distances

### Visual Comparison: Same Data, Different Methods

```
Original high-dimensional data: 3 clusters with some overlap

PCA:                    t-SNE:                  UMAP:
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│    ••••••••••    │    │  ••••    ••••    │    │  ••••    ••••    │
│   ••••••••••••   │    │  ••••    ••••    │    │  ••••    ••••    │
│  ••••••••••••••  │    │                  │    │        \  /      │
│    ••••••••••    │    │      ••••        │    │      ••••        │
└──────────────────┘    │      ••••        │    │      ••••        │
                        └──────────────────┘    └──────────────────┘
                        
Linear projection       Clusters separated      Clusters + connections
Overlap preserved       Local structure         Global + local structure
Fast, deterministic     Slow, varies            Fast, more stable
```

### What Gets Lost in 3D Projection?

When we reduce 384 dimensions to 3, we inevitably lose information:

```
384D Reality                     3D Projection
────────────────────────────────────────────────────────────────

Two points A and B might        In 3D they might appear
be far apart in 384D            close together (or vice versa)

    A •──────────────• B            A • • B
    (distance = 15.2)               (appears close!)

This is called "projection distortion"
```

**What IS preserved:**
- General cluster structure
- Relative positions within clusters
- Outliers (usually)

**What may be distorted:**
- Exact distances between points
- Distances between different clusters (especially t-SNE)
- Fine-grained relationships

### Why Visualize If Information Is Lost?

Despite the limitations, 3D visualization is incredibly valuable:

```
1. PATTERN DISCOVERY
─────────────────────────────────────────────────
   "I see 3 distinct clusters - my documents naturally
    group into 3 topics!"

2. QUALITY CHECKING
─────────────────────────────────────────────────
   "My query (red dot) landed far from all documents -
    maybe my query is too different from my corpus?"

3. DEBUGGING
─────────────────────────────────────────────────
   "Why is this document about cats near dogs? 
    Oh, it's about 'animal shelters' - makes sense!"

4. INTUITION BUILDING
─────────────────────────────────────────────────
   "Watching how different queries land helps me
    understand what the embedding space captures."
```

### How This Project Builds the 3D Graph

```
┌─────────────────────────────────────────────────────────────────┐
│                        PIPELINE                                  │
└─────────────────────────────────────────────────────────────────┘

     Documents              Chunks                Embeddings
    ┌─────────┐           ┌─────────┐           ┌─────────────┐
    │  PDF    │           │ Chunk 1 │           │ [384 floats]│
    │  DOCX   │──Chunk───▶│ Chunk 2 │──Embed───▶│ [384 floats]│
    │  TXT    │           │ Chunk 3 │           │ [384 floats]│
    │  MD     │           │   ...   │           │     ...     │
    └─────────┘           └─────────┘           └─────────────┘
                                                      │
                                                      ▼
                                              ┌─────────────┐
                                              │    PCA      │
                                              │  384D → 3D  │
                                              └─────────────┘
                                                      │
                                                      ▼
                                              ┌─────────────┐
                                              │   Plotly    │
                                              │  3D Scatter │
                                              └─────────────┘
                                                      │
                          Phoenix uses                │
                          UMAP/t-SNE                  │
                               │                      │
                               ▼                      ▼
                        ┌─────────────┐       ┌─────────────┐
                        │   Phoenix   │       │   Plotly    │
                        │  (UMAP/tSNE)│       │   (PCA)     │
                        └─────────────┘       └─────────────┘
```

### Understanding the 3D Plot Symbols

```
In Phoenix / Plotly visualization:

    Symbol    Color (in app)    Meaning
    ──────    ──────────────    ────────────────────────────
    ○         Blue              Corpus chunks (your documents)
    ◆         Green             Matched chunks (search results)  
    ★         Red               Query points (your searches)
    ─ lines   Red/Orange        Retrieval links (query → matches)

Example visualization:

                        z
                        ↑
                        │   ○ ○ ○           ○ = corpus chunks
                        │  ○     ○          ◆ = matched chunks  
                        │ ○  ◆─────★        ★ = query point
                        │    ◆  ○  │        ─ = retrieval links
                        │   ○ ◆────┘
                        │  ○   ○ ○
                        └─────────────→ x
                       ╱
                      ╱
                     ↙ y

    The query (★) connects via lines to matched chunks (◆)
    showing which documents were retrieved for that search.
```

### Tips for Interpreting 3D Visualizations

```
DO:
✓ Look for clusters (groups of related documents)
✓ Check if queries land near relevant documents
✓ Use rotation to see structure from different angles
✓ Compare relative positions within clusters

DON'T:
✗ Trust exact distances between far-apart points
✗ Assume separate visual clusters are truly separate
✗ Compare distances across different runs (t-SNE)
✗ Expect perfect representation of 384D relationships
```

---

### What this project demonstrates
- How vector embeddings turn text into fixed-length numeric vectors.
- How vector indexes accelerate nearest-neighbor search over embeddings.
- The trade-offs between exact search (Flat) and approximate search (IVF, PQ,
  IVFPQ, HNSW).
- Document ingestion pipeline: load → chunk → embed → index → search.

Indexing principles
- The goal is to retrieve the closest vectors to a query in high-dimensional
  space using distance (L2 here).
- Flat (exact) compares against every vector: best accuracy, slowest at scale.
- IVF clusters vectors into centroids (nlist) and searches only a few clusters
  (nprobe): faster, slightly approximate.
- PQ/IVFPQ compress vectors into sub-quantizers (m, nbits): reduces memory and
  speeds up search with more approximation.
- HNSW builds a multi-layer graph for fast approximate search with strong
  recall and good latency.

---

## Deep Dive: Vector Index Algorithms

### The Problem: Why Do We Need Indexes?

Imagine you have 1 million document chunks, each represented as a 384-dimensional
vector. To find the 10 most similar chunks to a query:

**Brute Force (Flat Index):**
- Compare query against ALL 1,000,000 vectors
- Calculate 1,000,000 distance computations
- Each computation: 384 multiplications + 384 additions
- Total: ~768 million operations PER QUERY

This is too slow for real-time applications. Vector indexes solve this by
trading a small amount of accuracy for massive speed improvements.

---

### IVF (Inverted File Index)

#### Concept: Divide and Conquer

IVF is like organizing a library into sections. Instead of searching every book,
you first identify which section(s) are relevant, then only search within those.

#### How It Works

**1. Training Phase (Building the Index):**
```
Original vectors:        After clustering (nlist=4):
                        
    •  •                     Cluster 0: ★
  •      •  •               ┌─────────┐
    •  •     •              │ •  •    │
  •    •  •                 │   •  •  │
    •      •                └─────────┘
  •  •   •                  
                            Cluster 1: ★
                           ┌─────────┐
                           │  •   •  │
                           │ •  •    │
                           └─────────┘
                            ... etc
```

- K-means clustering groups all vectors into `nlist` clusters
- Each cluster has a centroid (center point)
- Each vector is assigned to its nearest centroid

**2. Search Phase:**
```
Query: Q                   Step 1: Find nearest centroids
   ↓                       Q is closest to Cluster 1 and 2
                          
                           Step 2: Search only those clusters
   Q ──→ Cluster 1 ──→ Compare with vectors in Cluster 1
     └─→ Cluster 2 ──→ Compare with vectors in Cluster 2
                          
                           Step 3: Return top-k from combined results
```

- Find the `nprobe` closest centroids to the query
- Only search vectors within those clusters
- Return top-k results

#### Example with Numbers

**Setup:**
- 10,000 vectors, 384 dimensions
- nlist = 100 clusters
- nprobe = 10 (search 10 clusters)

**Brute Force:** 10,000 distance calculations

**IVF:**
- Step 1: 100 centroid comparisons → find 10 nearest clusters
- Step 2: ~1,000 vector comparisons (100 vectors per cluster on average)
- Total: ~1,100 comparisons

**Speedup:** ~9x faster with minimal accuracy loss

#### Parameters Explained

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `nlist` | Number of clusters | Higher = faster search, but needs more training data |
| `nprobe` | Clusters searched at query time | Higher = better recall, slower search |

#### When to Use IVF

✅ Good for:
- Medium to large datasets (1K - 10M vectors)
- When you need speed but can't sacrifice too much accuracy
- When you have enough data to train good clusters (need ≥ nlist × 39 vectors)

❌ Avoid when:
- Very small datasets (< 1000 vectors) - overhead isn't worth it
- You need 100% accuracy - use Flat instead

---

### PQ (Product Quantization)

#### Concept: Lossy Compression for Vectors

PQ is like JPEG compression for vectors. It reduces memory usage dramatically
by approximating vectors with a codebook of prototypes.

#### How It Works

**1. Divide the vector into sub-vectors:**
```
Original 384-dim vector:
[0.1, 0.2, ..., 0.5]  (384 values)
       ↓
Split into m=8 sub-vectors of 48 dimensions each:

Sub 1      Sub 2      Sub 3      ...  Sub 8
[48 dims]  [48 dims]  [48 dims]       [48 dims]
```

**2. Train a codebook for each sub-vector:**
```
For each sub-vector position, create 2^nbits centroids:

Sub-vector 1 codebook (nbits=8 → 256 centroids):
  Code 0:   [0.01, 0.02, ..., 0.05]  (48 dims)
  Code 1:   [0.11, 0.12, ..., 0.15]  (48 dims)
  ...
  Code 255: [0.91, 0.92, ..., 0.95]  (48 dims)

Repeat for all 8 sub-vectors → 8 codebooks
```

**3. Encode vectors:**
```
Original vector → Split → Find nearest centroid in each codebook

[384 floats] → [48d, 48d, 48d, 48d, 48d, 48d, 48d, 48d]
                 ↓     ↓     ↓     ↓     ↓     ↓     ↓     ↓
              [23,  156,   8,  201,  45,   99,  178,  12]  (8 bytes!)

Compression: 384 × 4 bytes = 1,536 bytes → 8 bytes = 192x compression
```

**4. Search using asymmetric distance computation:**
```
Query: Q (not compressed, stays as 384 floats)

For each database vector (compressed as 8 codes):
  1. Look up the sub-vector from each codebook
  2. Compute partial distances
  3. Sum to get approximate total distance

This is fast because codebook lookups are just array indexing!
```

#### Visual Example

```
                    ENCODING
                    ========
                    
Original:  [0.12, 0.34, 0.56, 0.78, 0.23, 0.45, 0.67, 0.89, ...]
                         ↓
Split:     [0.12, 0.34] [0.56, 0.78] [0.23, 0.45] [0.67, 0.89] ...
               ↓             ↓             ↓             ↓
Find nearest  Code 5      Code 201     Code 88      Code 134    ...
in codebook:
               ↓             ↓             ↓             ↓
Encoded:   [    5    ,     201    ,     88     ,    134    , ...]

                    SEARCHING
                    =========
                    
Query Q → Precompute distance from Q's sub-vectors to all codes

Distance table for sub-vector 1:
  Code 0: 0.82
  Code 1: 0.45
  ...
  Code 5: 0.12  ← This is used for our encoded vector
  ...

Total distance ≈ sum of looked-up partial distances
```

#### Memory Savings Example

| Dataset | Original Size | PQ Compressed (m=8, nbits=8) | Savings |
|---------|---------------|------------------------------|---------|
| 1M vectors × 384d | 1.5 GB | 8 MB | 187x |
| 10M vectors × 384d | 15 GB | 80 MB | 187x |
| 100M vectors × 384d | 150 GB | 800 MB | 187x |

#### Parameters Explained

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `m` | Number of sub-vectors | Higher = better accuracy, larger codes, must divide dimension evenly |
| `nbits` | Bits per sub-quantizer | Higher = more centroids (2^nbits), better accuracy, more memory |

Common configurations:
- `m=8, nbits=8`: 8-byte codes, 256 centroids per sub-vector, good balance
- `m=16, nbits=8`: 16-byte codes, better accuracy
- `m=32, nbits=8`: 32-byte codes, high accuracy but less compression

#### When to Use PQ

✅ Good for:
- Very large datasets that don't fit in memory
- When memory is the primary constraint
- Acceptable accuracy loss (typically 5-15% recall drop)

❌ Avoid when:
- High accuracy is critical
- Dataset is small enough to fit in memory
- Embedding dimension isn't divisible by your chosen `m`

---

### IVFPQ (IVF + Product Quantization)

#### Concept: Best of Both Worlds

IVFPQ combines IVF's fast candidate pruning with PQ's memory efficiency.
It's the workhorse for billion-scale vector search.

#### How It Works

```
                    BUILD TIME
                    ==========
                    
Step 1: Cluster vectors using IVF (nlist clusters)

    Cluster 0        Cluster 1        Cluster 2
    ┌─────────┐      ┌─────────┐      ┌─────────┐
    │ • • • • │      │ • • • • │      │ • • • • │
    │ • • • • │      │ • • • • │      │ • • • • │
    └─────────┘      └─────────┘      └─────────┘

Step 2: Within each cluster, PQ-encode the residuals
        (residual = vector - cluster centroid)

    Cluster 0 (PQ encoded):
    ┌─────────────────────────────┐
    │ [23, 156, 8, 201, 45, ...]  │  ← 8 bytes per vector
    │ [45, 12, 89, 34, 167, ...]  │     instead of 1536 bytes
    │ [201, 88, 12, 145, 23, ...] │
    └─────────────────────────────┘


                    SEARCH TIME
                    ===========
                    
Query: Q
   │
   ├─→ Step 1: Find nprobe nearest cluster centroids
   │            (same as IVF)
   │
   └─→ Step 2: For each selected cluster:
                - Compute residual: Q - centroid
                - Use PQ distance tables to find nearest vectors
                - Much faster than full distance computation!
```

#### Example: 1 Billion Vectors

**Brute Force:** 1,000,000,000 distance calculations (impossible)

**IVFPQ Configuration:**
- nlist = 65,536 clusters (~15K vectors per cluster)
- nprobe = 64 (search 64 clusters)
- m = 8, nbits = 8 (8-byte codes)

**Memory:**
- Centroids: 65,536 × 384 × 4 bytes = 100 MB
- Vectors: 1B × 8 bytes = 8 GB (vs 1.5 TB uncompressed!)
- Total: ~8.1 GB fits in RAM

**Search:**
- Step 1: 65,536 centroid comparisons
- Step 2: 64 × 15,000 = 960,000 PQ distance computations
- PQ computation is ~10x faster than full distance
- Effective: ~96,000 equivalent full comparisons

**Speedup:** ~10,000x faster than brute force

#### Parameters Explained

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `nlist` | Number of IVF clusters | Higher = faster search but more training data needed |
| `nprobe` | Clusters to search | Higher = better recall, slower search |
| `m` | PQ sub-vectors | Higher = better accuracy, larger codes |
| `nbits` | Bits per sub-quantizer | Higher = better accuracy, more memory |

#### When to Use IVFPQ

✅ Perfect for:
- Billion-scale datasets
- Memory-constrained environments
- Production systems with high QPS requirements

❌ Avoid when:
- Small datasets (< 100K) - overhead not worth it
- Accuracy is paramount - use IVF or HNSW instead
- Real-time index updates needed - retraining is expensive

---

### HNSW (Hierarchical Navigable Small World)

#### Concept: Multi-Layer Navigation Graph

HNSW is inspired by social networks and "six degrees of separation."
It builds a multi-layer graph where you can quickly navigate from any point
to any other point by following edges.

#### How It Works

**1. Multi-Layer Structure:**
```
Layer 2 (sparse):    A ────────────────── B
                     │                    │
                     │                    │
Layer 1 (medium):    A ───── C ───── D ─── B
                     │       │       │     │
                     │       │       │     │
Layer 0 (dense):     A ─ E ─ C ─ F ─ D ─ G ─ B ─ H
                         │   │   │   │   │   │
                         I ─ J ─ K ─ L ─ M ─ N

- Layer 2: Express highways (few nodes, long-range connections)
- Layer 1: Regional roads (more nodes, medium-range connections)  
- Layer 0: Local streets (all nodes, short-range connections)
```

**2. Building the Graph:**
```
For each new vector V:
  1. Randomly assign a maximum layer L (exponential distribution)
     Most vectors only appear in Layer 0
     Few vectors appear in higher layers (these are "hubs")
  
  2. Starting from the top layer's entry point:
     - Greedily navigate to V's neighborhood
     - Add M edges to nearest neighbors
     - Descend to next layer and repeat
  
Example: Adding vector V (assigned to Layer 1)
  
  Layer 2:  [unchanged - V not in this layer]
  
  Layer 1:  A ───── C ───── D ───── B
                    │
                    V  ← New! Connected to C (nearest in layer)
                    
  Layer 0:  ... existing graph ...
                │
                V  ← Connected to M nearest neighbors
```

**3. Searching:**
```
Query: Q, find k=3 nearest neighbors

Step 1: Start at entry point in top layer
        ┌─────────────────────────────────┐
Layer 2 │  A ══════════════════════► B    │  A→B, B closer to Q
        └─────────────────────────────────┘
                                     ↓
Step 2: Descend to Layer 1, continue from B
        ┌─────────────────────────────────┐
Layer 1 │        B ──→ D ──→ F            │  Navigate toward Q
        └─────────────────────────────────┘
                            ↓
Step 3: Descend to Layer 0, do thorough search
        ┌─────────────────────────────────┐
Layer 0 │   F ──→ G ──→ H ──→ Q_approx    │  Explore neighbors
        │   ↑     ↑     ↑                 │  Track ef_search best
        │   I ←── J ←── K                 │  candidates
        └─────────────────────────────────┘
        
Step 4: Return top-k from candidates
        Result: [H, G, K] (3 nearest to Q)
```

#### Visual: Graph Navigation

```
Finding nearest neighbors to Query Q:

Legend: ● = node, ★ = query, ─ = edge, ══► = search path

Layer 2:  ●────────────────●────────────────●
          A                B                C
                           ║
                           ↓ (descend)
                           
Layer 1:  ●────●────●────●────●────●────●
          │    │    │    ║    │    │    │
          │    │    │    B    │    │    │
                           ║
                           ↓ (descend)
                           
Layer 0:  ●─●─●─●─●─●─●─●─●─●─●─●─●─●─●─●
                        ↓
                     Navigate to Q
                        ↓
                  ●─●─●─★─●─●
                  found! return neighbors
```

#### Example with Numbers

**Setup:**
- 1,000,000 vectors, 384 dimensions
- M = 16 (each node connects to 16 neighbors per layer)
- ef_construction = 200 (build quality)
- ef_search = 100 (search quality)

**Memory:**
- Each vector: 384 × 4 = 1,536 bytes
- Graph edges: ~32 edges × 4 bytes × 1M = 128 MB
- Total: ~1.66 GB

**Search Complexity:**
- Layers: log(N) ≈ 6 layers
- Operations per layer: O(M × log(N))
- Total: ~6 × 16 × 6 + 100 (ef_search at layer 0) ≈ 676 distance computations

**vs Brute Force:** 1,000,000 → 676 = **1,479x speedup**

#### Parameters Explained

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `M` | Edges per node per layer | Higher = better recall, more memory, slower build |
| `ef_construction` | Build-time search width | Higher = better graph quality, slower build |
| `ef_search` | Query-time search width | Higher = better recall, slower queries |

**Typical configurations:**

| Use Case | M | ef_construction | ef_search |
|----------|---|-----------------|-----------|
| Memory-constrained | 8-12 | 100-150 | 50-100 |
| Balanced | 16-24 | 200-300 | 100-200 |
| High accuracy | 32-48 | 400-500 | 200-500 |

#### When to Use HNSW

✅ Excellent for:
- Real-time applications (very fast queries)
- When you need high recall (95%+)
- Dynamic datasets (easy to add new vectors)
- Small to large datasets (1K - 100M vectors)

❌ Avoid when:
- Memory is severely constrained (graph overhead)
- Dataset is huge (> 100M) and memory is limited - use IVFPQ
- You need 100% accuracy - use Flat

---

### Comparison Summary

| Index | Search Speed | Memory | Build Time | Recall | Best For |
|-------|-------------|--------|------------|--------|----------|
| **Flat** | Slow (O(n)) | High | Instant | 100% | Small datasets, ground truth |
| **IVF** | Fast | High | Medium | 90-99% | Medium datasets |
| **PQ** | Fast | Very Low | Slow | 80-95% | Memory-constrained |
| **IVFPQ** | Very Fast | Low | Slow | 85-95% | Billion-scale |
| **HNSW** | Very Fast | Medium | Medium | 95-99% | Real-time, dynamic data |

### Decision Flowchart

```
                    How many vectors?
                           │
           ┌───────────────┼───────────────┐
           │               │               │
       < 10,000      10K - 10M         > 10M
           │               │               │
           ↓               ↓               ↓
      Use FLAT        Need high      Memory OK?
    (simple, exact)    recall?            │
                           │         ┌────┴────┐
                      ┌────┴────┐    Yes      No
                      Yes      No     │        │
                       │        │     ↓        ↓
                       ↓        ↓   HNSW    IVFPQ
                    HNSW      IVF   (big M)  (billion-scale)
                (high recall)
```

---

How to tune index parameters
- Flat: no tuning.
- IVF
  - nlist: number of clusters. Higher improves recall but needs more training
    points and memory. Rule of thumb: 1–4k for large corpora; lower for small
    datasets.
  - nprobe: number of clusters searched at query time. Higher improves recall
    but increases latency. Start with 5–10.
- PQ
  - m: number of sub-quantizers. Must evenly divide embedding dimension.
    Higher improves recall but increases index size and compute.
  - nbits: bits per sub-quantizer. Higher improves accuracy but increases size.
- IVFPQ
  - Combine IVF + PQ settings. Use IVF to prune candidates, PQ to compress.
- HNSW
  - M: graph degree. Higher improves recall but increases memory/build time.
  - ef_construction: build-time accuracy/latency trade-off. Higher improves
    recall but slows builds.
  - ef_search: query-time accuracy/latency trade-off. Higher improves recall
    but slows queries.

Practical tuning tips
- Small datasets: use Flat or HNSW with low M; IVF may fall back to Flat.
- Medium/large datasets: start with IVF (nlist ~ sqrt(N)), set nprobe to 5–20.
- If memory is tight: switch to PQ/IVFPQ with moderate m and nbits.
- Always measure recall vs latency for your data before locking settings.

Example parameter ranges by chunk count
The app adjusts slider ranges after you load embeddings. Below are rough starting
points by chunk count (N) for 384-dim embeddings:

- N = 50
  - Flat: use as-is (exact)
  - IVF: nlist 2–4, nprobe 1–2 (may fall back to Flat if too small)
  - PQ: m 8 or 12, nbits 6–8
  - IVFPQ: nlist 2–4, m 8, nbits 6–8
  - HNSW: M 8–16, ef_construction 100–200, ef_search 20–50

- N = 500
  - Flat: ok for accuracy checks, slower than IVF/HNSW
  - IVF: nlist 16–32, nprobe 5–10
  - PQ: m 8–16, nbits 6–8
  - IVFPQ: nlist 16–32, m 8–16, nbits 6–8
  - HNSW: M 16–24, ef_construction 200–300, ef_search 50–100

- N = 5,000
  - Flat: only for validation
  - IVF: nlist 64–256, nprobe 10–20
  - PQ: m 16–32, nbits 6–8
  - IVFPQ: nlist 64–256, m 16–32, nbits 6–8
  - HNSW: M 24–32, ef_construction 200–400, ef_search 80–150

Notes on scaling
- IVF/IVFPQ: nlist grows slowly with N; too large hurts training.
- HNSW: M and ef_search rise with N for better recall.
- PQ/IVFPQ: keep m a divisor of the embedding dimension.

---

## Installation & Running Instructions

### Prerequisites (All Platforms)
- Python 3.10 or higher
- Poetry (Python package manager)

---

### macOS

**1. Install Homebrew (if not installed):**
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

**2. Install Python and Poetry:**
```bash
brew install python@3.11
brew install poetry
```

**3. Clone and setup:**
```bash
cd /path/to/vector_indexing
poetry install
```

**4. Run the app:**
```bash
poetry run streamlit run app.py
```

**Optional - For OCR support (scanned PDFs):**
```bash
brew install tesseract
```

**Note (macOS ARM - M1/M2/M3):**
- FAISS IVF indexes may be unstable due to threading issues.
- The app automatically sets `OMP_NUM_THREADS=1` to mitigate this.
- If you still experience crashes, use Flat or HNSW indexes instead.

---

### Linux (Ubuntu/Debian)

**1. Install system dependencies:**
```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip curl
```

**2. Install Poetry:**
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

Add Poetry to PATH (add to `~/.bashrc` or `~/.zshrc`):
```bash
export PATH="$HOME/.local/bin:$PATH"
```

**3. Clone and setup:**
```bash
cd /path/to/vector_indexing
poetry install
```

**4. Run the app:**
```bash
poetry run streamlit run app.py
```

**Optional - For OCR support (scanned PDFs):**
```bash
sudo apt install -y tesseract-ocr
```

---

### Linux (Fedora/RHEL/CentOS)

**1. Install system dependencies:**
```bash
sudo dnf install -y python3.11 python3-pip curl
```

**2. Install Poetry:**
```bash
curl -sSL https://install.python-poetry.org | python3 -
export PATH="$HOME/.local/bin:$PATH"
```

**3. Clone and setup:**
```bash
cd /path/to/vector_indexing
poetry install
```

**4. Run the app:**
```bash
poetry run streamlit run app.py
```

**Optional - For OCR support:**
```bash
sudo dnf install -y tesseract
```

---

### Windows

**1. Install Python:**
- Download Python 3.11+ from [python.org](https://www.python.org/downloads/)
- During installation, check "Add Python to PATH"

**2. Install Poetry:**
Open PowerShell (as Administrator) and run:
```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
```

Add Poetry to PATH:
```powershell
$Env:Path += ";$Env:APPDATA\Python\Scripts"
```

Or add permanently via System Properties → Environment Variables.

**3. Clone and setup:**
```powershell
cd C:\path\to\vector_indexing
poetry install
```

**4. Run the app:**
```powershell
poetry run streamlit run app.py
```

**Optional - For OCR support (scanned PDFs):**
- Download Tesseract from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- Install and add to PATH

---

### Docker (All Platforms)

**1. Build the image:**
```bash
docker build -t vector-indexing .
```

**2. Run the container:**
```bash
docker run -p 8501:8501 vector-indexing
```

**3. Open in browser:**
Navigate to `http://localhost:8501`

---

## System Architecture

The following diagram shows the complete architecture of the Vector Index Visualization application:

```mermaid
flowchart TB
    subgraph input [Document Input]
        upload[File Upload]
        dummy[Sample Data]
    end

    subgraph processing [Document Processing]
        loader[doc_loader.py]
        chunker[chunker.py]
        embedder[embedder.py]
    end

    subgraph storage [Storage]
        chunks[(Chunks List)]
        embeddings[(Embeddings Array)]
        vectorStore[(Vector Store Files)]
    end

    subgraph indexing [Index Building]
        direction TB
        indexBuilder[indexes.py]
        flat[Flat Index]
        ivf[IVF Index]
        pq[PQ Index]
        ivfpq[IVFPQ Index]
        hnsw[HNSW Index]
    end

    subgraph structureExtraction [Structure Extraction]
        indexViz[index_viz.py]
        ivfStruct[IVF Structure]
        hnswStruct[HNSW Structure]
        pqStruct[PQ Structure]
    end

    subgraph visualization [Visualization Layer]
        direction TB
        phoenixViz[phoenix_viz.py]
        phoenix[Phoenix 3D]
        plotly[Plotly 3D]
        heatmap[Plotly Heatmap]
    end

    subgraph ui [Streamlit UI]
        sidebar[Sidebar Controls]
        mainArea[Main Display Area]
        chunkExplorer[Chunk Explorer]
    end

    subgraph search [Search Flow]
        queryInput[Query Input]
        searchEngine[Search Engine]
        results[Search Results]
    end

    %% Document flow
    upload --> loader
    dummy --> loader
    loader --> chunker
    chunker --> chunks
    chunks --> embedder
    embedder --> embeddings
    embeddings --> vectorStore
    chunks --> vectorStore

    %% Index building
    embeddings --> indexBuilder
    indexBuilder --> flat
    indexBuilder --> ivf
    indexBuilder --> pq
    indexBuilder --> ivfpq
    indexBuilder --> hnsw

    %% Structure extraction
    ivf --> indexViz
    pq --> indexViz
    ivfpq --> indexViz
    hnsw --> indexViz
    indexViz --> ivfStruct
    indexViz --> hnswStruct
    indexViz --> pqStruct

    %% Visualization
    embeddings --> phoenixViz
    ivfStruct --> plotly
    hnswStruct --> plotly
    pqStruct --> heatmap
    phoenixViz --> phoenix
    phoenixViz --> plotly

    %% Search
    queryInput --> embedder
    embedder --> searchEngine
    searchEngine --> results

    %% UI connections
    sidebar --> indexBuilder
    sidebar --> phoenixViz
    mainArea --> results
    mainArea --> plotly
    mainArea --> heatmap
    chunkExplorer --> chunks
```

### Component Overview

| Component | File | Purpose |
|-----------|------|---------|
| **Document Loader** | `src/doc_loader.py` | Load PDF, DOCX, TXT, Markdown files |
| **Chunker** | `src/chunker.py` | Split documents into chunks with overlap |
| **Embedder** | `src/embedder.py` | Generate 384-dim vectors using sentence-transformers |
| **Index Builder** | `src/indexes.py` | Build FAISS (Flat/IVF/PQ/IVFPQ) or HNSW indexes |
| **Index Visualizer** | `src/index_structures.py`, `src/index_visuals.py`, `src/index_viz.py` | Extract and visualize index structure |
| **Phoenix Visualizer** | `src/phoenix_viz.py` | 3D embedding visualization with retrieval links |
| **Streamlit App** | `app.py` | Main UI with controls, search, and visualizations |

### Data Flow

1. **Input**: Documents uploaded
2. **Processing**: Documents → Chunks → Embeddings (384-dim vectors)
3. **Storage**: Chunks and embeddings persisted to disk
4. **Indexing**: Embeddings organized into searchable index structure
5. **Search**: Query embedded → Index searched → Top-k results returned
6. **Visualization**: 
   - Phoenix/Plotly for embedding space exploration
   - Plotly 3D scatter for index structure (clusters/graph)
   - Plotly heatmap for PQ codebook

---

## Usage

1. Upload documents (PDF, DOCX, TXT, Markdown).
2. Adjust chunk size and overlap, then click "Load & embed".
3. Choose an index type and configure parameters, then click "Build index".
4. Enter a query and click "Search".
5. (Optional) Click "Launch Phoenix" to explore embeddings in 3D.
   - Auto-refresh: Automatically updates Phoenix after each search
   - Query history: All searches are tracked and visualized together
6. (Optional) Explore the **Index Structure Visualization** to see how your index organizes vectors.

---

## Index Structure Visualization

After building an index, you can visualize its internal structure to understand how vectors are organized.

### Available Visualizations by Index Type

| Index Type | Visualizations Available |
|------------|-------------------------|
| **Flat** | No structure (exact search, vectors stored as-is) |
| **IVF** | Cluster view (3D), Cluster details |
| **HNSW** | Graph view (3D), Layer view (conceptual), Node neighbors |
| **PQ** | Codebook heatmap |
| **IVFPQ** | Cluster view + Codebook heatmap |

### IVF Cluster Visualization

Shows how vectors are partitioned into clusters:

```
┌─────────────────────────────────────────────────────────┐
│  IVF Clusters: 5000 vectors in 100 clusters             │
│                                                         │
│    [3D Plotly scatter]                                  │
│    - Each color = one cluster                           │
│    - Diamond markers = cluster centroids                │
│    - Hover: chunk ID, cluster ID, text preview          │
│                                                         │
│  Stats panel:                                           │
│    Clusters: 100                                        │
│    Cluster sizes: min=12, max=89, mean=50.0            │
└─────────────────────────────────────────────────────────┘
```

**Cluster Details view:**
- Select a cluster ID to see all chunks in that cluster
- Expandable panels show full chunk text
- Useful for understanding what topics each cluster captures

### HNSW Graph Visualization

Shows the navigable small-world graph structure:

```
┌─────────────────────────────────────────────────────────┐
│  HNSW Graph: 5000 nodes, M=16                           │
│                                                         │
│    [3D Plotly scatter with edges]                       │
│    - Lines = graph connections between nodes            │
│    - Color intensity = node degree (connectivity)       │
│    - Hover: chunk ID, neighbor count, text preview      │
│                                                         │
│  Stats panel:                                           │
│    Nodes: 5000, Edges: 4500 (sampled)                  │
│    M: 16, ef_construction: 200                         │
│    Degree: min=8, max=32, mean=18.2                    │
└─────────────────────────────────────────────────────────┘
```

### HNSW Layer View (Conceptual)

Since the actual HNSW layer assignments aren't exposed by hnswlib, this view
creates **conceptual layers based on node connectivity**:

```
┌─────────────────────────────────────────────────────────┐
│  HNSW Conceptual Layers: 5000 nodes                     │
│                                                         │
│    Layer 3 (red):    Hub nodes - top 5% connectivity    │
│    Layer 2 (orange): High connectivity - top 20%        │
│    Layer 1 (green):  Medium connectivity - top 50%      │
│    Layer 0 (blue):   All nodes (base layer)             │
│                                                         │
│    [3D view with vertical layer separation]             │
│    Select a layer to see only its nodes                 │
│                                                         │
│  Conceptual Layers panel:                               │
│    Layer 3: 250 nodes (degree 28-45)                   │
│    Layer 2: 1000 nodes (degree 18-45)                  │
│    Layer 1: 2500 nodes (degree 12-45)                  │
│    Layer 0: 5000 nodes (degree 8-45)                   │
└─────────────────────────────────────────────────────────┘
```

**How it works:**
- Nodes are grouped by degree (connectivity) percentiles
- Higher-degree nodes appear in upper conceptual layers
- In real HNSW, upper-layer nodes act as "express highways" for navigation
- This approximates the hierarchical structure based on observable connectivity

**Layer View options:**
- **All Layers**: Shows all layers with vertical separation
- **Single Layer**: Select a specific layer to view its nodes and explore chunks

**Graph Details view:**
- Select a chunk ID to see its connected neighbors
- Shows full text of selected chunk
- Lists neighbor chunks with expandable text

### PQ Codebook Visualization

Shows how Product Quantization compresses vectors:

```
┌─────────────────────────────────────────────────────────┐
│  PQ Codebook: m=8 sub-quantizers, 256 codes each        │
│                                                         │
│    [Heatmap]                                            │
│    - Rows = sub-quantizers (0 to m-1)                   │
│    - Columns = code IDs (0 to 255)                      │
│    - Color = usage frequency (%)                        │
│    - Hover: sub-quantizer, code ID, usage count         │
│                                                         │
│  Stats panel:                                           │
│    Compression: 1536 bytes → 8 bytes (192x)            │
│    Code diversity: 180.5 / 256 codes used              │
└─────────────────────────────────────────────────────────┘
```

### Chunk Explorer (Sidebar)

The sidebar includes a **Chunk Explorer** panel:

1. Enter any chunk ID in the number input
2. Click "View Chunk" to see details:
   - Embedding norm
   - Cluster assignment (for IVF indexes)
   - Neighbor count (for HNSW indexes)
   - Full text content

This helps you inspect specific chunks and understand how they relate to the index structure.

### Tips for Using Index Visualization

- **Large datasets**: The visualization automatically samples points (max 10k) and edges (max 5k) for performance
- **Hover for details**: Move your mouse over points to see chunk previews without clicking
- **Rotate 3D plots**: Click and drag to rotate, scroll to zoom, double-click to reset
- **Compare indexes**: Build different index types on the same data to see how clustering differs

---

## Sample Data Resources

Looking for documents to test the app? Here are some free resources:

| Resource | Description | Link |
|----------|-------------|------|
| **Physics Textbook (PDF)** | Comprehensive physics book - great for testing scientific content | [Download PDF](https://dl.icdst.org/pdfs/files4/39e1817b05cf155433309dbb2f3289fe.pdf) |
| **Project Gutenberg** | Free ebooks (TXT, EPUB) - classic literature | [gutenberg.org](https://www.gutenberg.org/) |
| **arXiv** | Scientific papers (PDF) - research articles | [arxiv.org](https://arxiv.org/) |
| **Wikipedia Dumps** | Encyclopedia articles (various formats) | [dumps.wikimedia.org](https://dumps.wikimedia.org/) |

**Tip:** Start with a single PDF like the physics textbook above. It generates ~1000+ chunks,
which is perfect for experimenting with different index types (Flat, IVF, HNSW).

## Vector Store Persistence

- Chunks and embeddings are saved to `data/vector_store_*.npy/json`.
- Use "Load stored vectors" to restore a previous session.
- "Append to existing store" adds new documents to the current store.

## Dependencies for Document Processing

- PDF: PyMuPDF (fast), unstructured (OCR/complex layouts)
- DOCX: python-docx
- Chunking: langchain-text-splitters

## Troubleshooting

| Issue | Platform | Solution |
|-------|----------|----------|
| FAISS segfault | macOS ARM | Use Flat or HNSW index; IVF may crash |
| `poetry: command not found` | All | Add Poetry to PATH (see instructions above) |
| Missing `tesseract` | All | Install Tesseract for OCR support |
| Slow first run | All | Embedding model downloads (~90MB) on first use |
| Phoenix not opening | All | Check terminal for URL; try `http://localhost:6006` |

## Notes

- First run downloads the embedding model (~90MB).
- Phoenix runs locally; the app will show a link when available.
- For scanned PDFs with images, install Tesseract OCR for best results.
