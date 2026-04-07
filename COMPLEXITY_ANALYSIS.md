# FUSION-CAD: Time and Space Complexity Analysis

This document provides a detailed breakdown of the time and space complexity for the FUSION-CAD application, specifically focusing on its core federated architecture, semantic text search, and multi-modal sketch search features.

---

## 1. Space Complexity

The overall space complexity heavily depends on **`N`**, which represents the number of CAD assets stored in a single node's database.

### 1.1 Per Node Servers (`node_a.py`, `node_b.py`) - **$O(N)$**

*   **In-Memory Indices (RAM): $O(N \times D)$**
    *   The application builds three `faiss.IndexFlatIP` instances in memory (Text, Raw CLIP, Edge CLIP) plus one NumPy array for shape features.
    *   **Text Vectors**: $O(N \times 384)$ floats.
    *   **CLIP Vectors**: $O(N \times 512)$ floats $\times 2$ (raw and edge domains).
    *   **Shape Features**: $O(N \times 8)$ floats.
    *   Since the vector dimensions ($384$, $512$, $8$) are constant, the theoretical space complexity in RAM scales strictly linearly at **$O(N)$**.
*   **Model Weights (RAM/VRAM): $O(1)$**
    *   The `ai_encoder.py` singleton loads the AI models (`MiniLM` from `sentence-transformers` and `CLIP` from OpenAI) into memory once. This uses a constant, albeit large (a few gigabytes), amount of memory regardless of the database size.
*   **Disk Storage: $O(N)$**
    *   The SQLite database (`cad_a.db`, `cad_b.db`) and raw files (PDFs + PNGs) grow linearly with every ingested CAD asset.

### 1.2 Broker App (`broker_app.py`) - **$O(1)$**

*   The broker acts as a lightweight orchestrator and is effectively stateless during typical queries.
*   Memory usage for an inflight request is constant (**$O(1)$**), storing only aggregated JSON responses and temporarily holding the generated vectors before broadcasting them to the nodes.

---

## 2. Time Complexity

Let's analyze the time complexity of the core execution paths. Because the broker queries all nodes in parallel, the longest operation on a single node defines the system's bottleneck.

**Variables Definition:**
*   **$N$**: Max number of assets on a single node.
*   **$D$**: Vector dimension (e.g., $384$ or $512$).
*   **$K$**: Number of nodes queried in parallel (e.g., $2$).
*   **$L$**: Text length of the search query.
*   **$M$**: Image dimensions ($W \times H$ in pixels) of an uploaded sketch.

### 2.1 Semantic Text Search - **$O(N)$**

1.  **Query Encoding ($O(1)$)**: The text is passed through the MiniLM transformer. In practice, sequence length $L$ has a fixed strict upper bound (typically 256 or 512 tokens), making this bounded to constant time $O(1)$.
2.  **FAISS Search ($O(N \times D) \approx O(N)$)**: Because the nodes use the exact search index `faiss.IndexFlatIP` (instead of an approximate index structure like HNSW), FAISS must perform a linear, exhaustive inner product scan across all $N$ vectors.
3.  **Broker Aggregation ($O(K \log K)$)**: The broker gathers the top results from $K$ nodes, combines them, and sorts them. Since $K$ is typically very small (the number of connected nodes), this is practically negligible but theoretically logarithmic relative to the number of nodes.

*   **Total Time Complexity**: **$O(N)$** (Network bound + Node linear scan bound)

### 2.2 Multi-Modal Sketch Search - **$O(N + M)$**

1.  **Preprocessing ($O(M)$)**: Sketch preprocessing (CLAHE contrast, Adaptive Threshold, Morphological operations, computing Hu Moments) requires transforming the matrix of the image, operating in time proportional to the total number of pixels $M$.
2.  **Encoding ($O(1)$ or $O(M)$)**: Feeding the multi-augmented image patches through the CLIP ViT model takes time proportional to the image size or a fixed constant if internally resized to a fixed resolution (e.g., $224 \times 224$).
3.  **FAISS Indices Search ($O(N)$)**: Linear inner-product scans across both the raw CLIP and edge CLIP indices sum to $O(2 \times N \times 512) \approx O(N)$.
4.  **Shape Feature Matching ($O(N)$)**: The node calculates dot products with 8-dimensional arrays across the candidate subset or entire set ($O(N)$).
5.  **Gemini Vision Re-ranking ($O(1)$)**: The top candidate images (up to `TOP_K`) and the sketch are sent to the Google Gemini Vision API (`gemini-2.5-flash` or similar). The API processing time is constant relative to $N$, dependent only on the fixed number of images ($O(1)$).
6.  **Broker Aggregation**: Same as text search, $O(K \log K)$.

*   **Total Time Complexity**: **$O(N + M)$** (The linear database scan and image processing dominate the asymptotic time; the Gemini API call adds a constant latency overhead.)

### 2.3 Adding an Asset / Live Ingestion (`/add`) - **$O(M + 1)$**

1.  **Image Processing ($O(M)$)**: Converting the PDF to a PNG and subsequently extracting geometric edges and shape features takes $O(M)$ image processing time.
2.  **Encoding & Ingestion ($O(1)$)**: Text encoding, CLIP encoding, and adding the resulting vectors to the `faiss.IndexFlatIP` combined with inserting a row into SQLite takes $O(1)$ constant time (amortized tail-append for FAISS/NumPy and standard DB insert).

*   **Total Time Complexity**: **$O(M)$** for the ingestion phase.

---

## 3. Summary & Scalability Notes

The current FUSION-CAD application is extremely robust and provides exact mathematical matches, but it is heavily bounded by the `faiss.IndexFlatIP` exhaustive search implementation.

*   **Current Search Time Complexity**: **$O(N)$** linear time per node.
*   **Current Space Complexity**: **$O(N)$** linear space per node.

**Scalability Tip for the Hackathon**:
If asked about scaling to millions of parts, you can confidently state that by simply changing the single line of code that initializes `faiss.IndexFlatIP` to an approximate nearest neighbor cluster variant like `faiss.IndexIVFPQ` or `faiss.IndexHNSWFlat`, the search Time Complexity will drastically reduce to **$O(\log N)$** or sub-linear time, making it capable of handling enterprise-scale databases with negligible latency impact, while maintaining the same linear Space Complexity.
