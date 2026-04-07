# FUSION-CAD: Physical-Probe Federated Generative CAD Broker
## Comprehensive Technical Documentation

**System Version:** 3.0 (Federated Maximized Accuracy Edition)

---

## Table of Contents
1.  **System Overview Strategy & Philosophy**
2.  **Core Architecture & Infrastructure**
3.  **Module-by-Module Breakdown**
    *   3.1 The Broker (`broker_app.py`)
    *   3.2 Node Servers (`node_a.py`, `node_b.py`)
    *   3.3 Universal Multimodal AI Encoder (`ai_encoder.py`)
    *   3.4 Maximum Accuracy Re-Ranker (`geometry/local_reranker.py`)
    *   3.5 Sketch Geometry Extraction (`geometry/silhouette.py`)
    *   3.6 The Generative Fallback Agent (`generation/cad_synthesis.py`)
4.  **Algorithmic Deep Dives**
    *   4.1 The Semantic Text Search Pipeline
    *   4.2 The 10-Method Hybrid Sketch Search Pipeline
    *   4.3 The LLM to CadQuery Generation Pipeline
5.  **Database & Indexing Schema**
6.  **Data Ingestion Workflows**
7.  **Performance, Security, and Scalability Considerations**
8.  **Complete File Tree Reference**

---

## 1. System Overview Strategy & Philosophy

Traditional Computer-Aided Design (CAD) libraries are highly centralized, non-intelligent, and rely on rigid keyword searches. If an engineer searches for a "fluid containment vessel" and the file is named "tank_500L.pdf", traditional systems fail to find it. Furthermore, if the engineer has a hand-sketched design but no keywords, traditional systems are entirely useless. Finally, if the file truly does not exist, traditional systems offer no path forward.

**FUSION-CAD** is built to solve these three fundamental flaws through an advanced, distributed, and strictly AI-driven approach:

1.  **Federation over Centralization:** Data remains on sovereign nodes. The Broker simply routes queries to nodes, aggregating the results without ever fully centralizing the intellectual property.
2.  **Semantic and Geometric Perception:** The system understands meaning (via NLP embeddings) and structure (via Vision Transformers and specialized structural CV pipelines) instead of keywords.
3.  **Generative Fallback:** If a search legitimately yields no good result, the system seamlessly transitions from a *search engine* into an *AI CAD Synthesizer*, generating a parametric 3D model on the fly.

---

## 2. Core Architecture & Infrastructure

The system employs a multi-tiered Microservices Federation.

### 2.1 The Four Tiers
1.  **The Client Tier (React):** A modern, Vite-powered React UI frontend (running on Port 5173). It interacts strictly with the Broker via REST JSON/FormData payloads.
2.  **The Orchestration Tier (Broker):** The central hub (`broker_app.py` on Port 5000). It exposes unified endpoints to the client. It encodes all incoming requests into mathematical vectors and broadcasts them to the active Federation Tier.
3.  **The Federation Tier (Nodes):** Sovereign database nodes (`node_a.py` on Port 6001, `node_b.py` on Port 6002). Each node manages its own local SQLite database, its own FAISS vector indices, and its own CAD asset files.
4.  **The Generation Tier (LLM Integration):** A loosely coupled service invoked by the Broker only when confidence scores fall too low. It securely builds Python CadQuery logic through prompt engineering with Google Gemini API.

### 2.2 Network & Communication Protocol
All communication occurs over HTTP.
*   **UI to Broker:** Cross-Origin Resource Sharing (CORS) enabled HTTP POST/GET.
*   **Broker to Nodes:** Server-to-Server HTTP POST. Queries containing large vectors or files are transmitted via threaded workers to ensure non-blocking concurrent broadcasts.

---

## 3. Module-by-Module Breakdown

Every file in the FUSION-CAD ecosystem serves a specific topological function. There is no tightly coupled logic—everything operates modularly.

### 3.1 The Broker (`broker_app.py`)
The Broker is a stateless router running on Flask/Waitress.
*   **Responsibilities:**
    *   Health checks on all nodes (polls them on startup and during operations).
    *   Exposes `/api/search` and `/api/search_sketch` endpoints.
    *   Instantiates the `UniversalEncoder` singleton to encode user queries once (saving computation time) before sending the resulting dense vector to all nodes simultaneously via Python's `concurrent.futures.ThreadPoolExecutor`.
    *   Aggregates the returned `[node, score, asset_data]` arrays from all nodes, squashes them together, sorts by score descending, and slices the absolute Top K for the UI.
    *   Evaluates the maximum score. If `max_score < 0.4`, it executes the `cad_synthesis.generate_model()` to synthesize a new CAD file.
    *   Serves dynamically generated STL files via `/api/download_generated`.

### 3.2 Node Servers (`node_a.py`, `node_b.py`)
The autonomous search instances.
*   **Responsibilities:**
    *   Initializes a SQLite connection to its bounded database (`cad_a.db` / `cad_b.db`).
    *   On startup, eagerly reads all CAD PDFs, generates internal image variants (using Poppler), computes FAISS Vector indices locally, and stores them in RAM cache (`IndexFlatIP`).
    *   Maintains three specific FAISS indices:
        1.  `text_index` (384-H)
        2.  `geo_index` (512-H raw pixel CLIP)
        3.  `edge_index` (512-H edge-domain CLIP)
    *   Maintains the `shape_features` index natively in RAM (numpy matrices) for rapid L2 similarity distance operations.
    *   Exposes internal endpoints (`/search`, `/search_sketch`, `/add`, `/download`).
    *   Houses the pipeline that delegates heavy edge-matching calculations to the `local_reranker`.

### 3.3 Universal Multimodal AI Encoder (`ai_encoder.py`)
The math engine. Wrapped as a Singleton to prevent RAM exhaustion (models are heavy).
*   **Text Encoding:** Uses `sentence-transformers/all-MiniLM-L6-v2`. Chosen deliberately because it maps sentences and paragraphs to a 384-dimensional dense vector space very quickly and handles structural meaning effectively without needing a GPU.
*   **Image Encoding:** Uses `clip-ViT-B-32` from OpenAI. Projects images into a 512-dimensional joint image-text space.
*   **Multi-Augment Encoding:** Because human sketches are highly variable, `ai_encoder.py` takes a single sketch and clones it 5 times:
    1.  Base version
    2.  Scale Up (Crop)
    3.  Scale Down (Pad)
    4.  Horizontal Flip
    5.  Gaussian Blur
    It encodes all 5, averages the resulting tensors, and re-normalizes them. This creates a hyper-stable, variance-resistant embedding.

### 3.4 Maximum Accuracy Re-Ranker (`geometry/local_reranker.py`)
Because CLIP struggles profoundly with pure line-geometry (the "domain gap" between realistic photos and engineering sketches), FUSION-CAD invokes completely offline, 10-method Computer Vision structural ranking.

*   Preprocesses both the candidate CAD slice and the user sketch down to clean, binary edge networks.
*   Generates a hybrid score leveraging 10 bespoke metrics:
    1.  **Chamfer Distance:** Measures spatial alignment pixel-per-pixel.
    2.  **Distance Transform (DT) L2 Pearson Correlation:** Evaluates the structure of the empty spaces between the structural lines.
    3.  **Multi-Contour Hu-Moment Verification:** Finds disconnected geometrical parts, matching them regardless of scale or rotation.
    4.  **HOG (Histogram of Oriented Gradients):** Mathematical distribution of line angles (e.g., assessing if a drawing is mostly parallel pipes vs circular valves).
    5.  **Fourier Phase Matching:** High-level frequency shape contour tracking.
    6.  **Edge IoU:** Simple intersection over union.
    7.  **ORB Local Keypoint Extraction:** Finding sharp points and intersection nodes.
    8.  **SSIM:** Base structural similarity.
    9.  **Multi-Scale Chamfer Tracking:** Doing step 1 across different viewport zooms.
    10. **Oriented Edge Maps:** Regional angle clustering.

### 3.5 Sketch Geometry Extraction (`geometry/silhouette.py`)
The janitor of visual data. It takes messy, noisy user sketches (or high-density PDF exports) and neutralizes them into a highly controlled, mathematically clean format.
*   Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to recover faint pencil strokes.
*   Uses intelligent Gaussian Thresholding and morphological noise-closing.
*   Center-crops bounding boxes, standardizing aspect ratios.
*   Analyzes the central moments of inertia of a shape and rotates it dynamically to align its primary mass vector horizontally (Neutralizing rotation problems before encoding even starts).

### 3.6 The Generative Fallback Agent (`generation/cad_synthesis.py`)
When a request results in an empty database fetch (Score < 0.4), this LLM agent assumes control.
*   It utilizes the `genai` Google SDK, specifically targeting `gemini-2.0-flash`.
*   The Prompt structure strictly coerces the LLM to output valid Python `cadquery` code, not conversation. It feeds context via system instructions defined in `llm_config.py`.
*   **The Execution Sandbox:** The returned AI string is compiled safely in memory via an ultra-restricted `exec()` python namespace containing only basic arithmetic functions and the `cq` module. This prevents system-level injection attacks if the LLM goes rogue.
*   **The Multi-Retry Feedback Loop:** If the `eval` sandbox throws an exception (e.g., the LLM attempts to chamfer an edge that doesn't exist geometrically), the system catches the literal Python `traceback`, packages it into a *new* prompt, and returns it to the LLM saying, *"Your last code failed with this error. Fix it."* It will try 3 times before falling back to a dummy parametric container.
*   Finally, it exports the CadQuery logic directly to dual formats: SVG (for PDF preview generation) and STL (for the UI 3D viewport).

---

## 4. Algorithmic Deep Dives

### 4.1 The Semantic Text Search Pipeline
1.  **Ingestion:** UI -> Broker (`/api/search`) -> JSON extraction.
2.  **Encoding:** Broker runs text through `MiniLM`. Embeddings are normalized (L2).
3.  **Broadcast:** Thread pool issues `[POST] Node A: /search {vector}` and `[POST] Node B: /search {vector}` simultaneously.
4.  **Retrieval:** Node A and B execute `faiss.IndexFlatIP.search()`. Because vectors are normalized, inner product is functionally identical to Cosine Similarity.
5.  **Return:** Nodes return SQL rows and float scores. Broker combines, trims, and routes to UI.

### 4.2 The 10-Method Hybrid Sketch Search Pipeline
This pipeline abandons early-cutoff in favor of brute-force localized CV evaluation for 100% CAD precision.
1.  **Upload:** UI -> Broker. Broker extracts raw image bytes.
2.  **Broadcast:** Broker sends the *raw bytes* to active nodes in parallel.
3.  **Local Pre-encoding:** Node receives bytes. Runs them through `ai_encoder` to create a 512-dimensional CLIP Sketch Array. Runs a side-process to extract Hu-Moment shape data.
4.  **Total Index Recall:** Node queries FAISS indices requesting `N=len(ROWS)` (i.e., **every single candidate in the database**).
5.  **Local Re-Ranking:** The vast unordered array of every asset in the DB is passed directly to the `local_reranker`.
6.  **Scoring Loop:** `local_reranker` loads the clean CAD edge map from disk. It runs the 10-method (Chamfer, DT, HOG, Contour, etc) structural evaluations against the preprocessed sketch edge map.
7.  **Final Blend:** The Local Structurally-evaluated score (70%) is mathematically merged with the FAISS CLIP score (30%).
8.  **Pruning:** The Node trims the fully evaluated list down to `TOP_K=5` and ships it back to the Broker.

### 4.3 The LLM to CadQuery Generation Pipeline
1.  **Trigger:** `max(all_federated_scores) < 0.40`. Broker triggers `cad_synthesis.generate_model(query)`.
2.  **Model Chain Request:** Tries `gemini-2.5-flash` -> `gemini-2.0-flash` -> `gemini-2.0-flash-lite`.
3.  **Synthesis:** Prompt injects instructions: `"Build a '{query}'. Store final shape in 'result'."`
4.  **Sandbox Runtime:** AI returns code.
    ```python
    import cadquery as cq
    result = cq.Workplane("XY").box(10, 10, 10)...
    ```
5.  **Validation:** Code runs. If `result` is loaded in memory safely, proceeds.
6.  **Matrix Export Calculation:** Generates `<uuid>.svg` layout of the 3D model, runs ReportLab `svglib` to construct a 2D Mechanical Drawing `<uuid>.pdf`. Uses CQ exporters to render `generated/<uuid>.stl`.

---

## 5. Database & Indexing Schema

**Database (SQLite):**
Extremely flat. Purposefully naive to ensure federation autonomy.
*   `cad_assets`: `[id: int(PK), name: text, description: text, file_path: text]`

**Index Layout (FAISS):**
Every node maintains completely separate models. Stored purely in-memory `IndexFlatIP`.
1.  `text_index` (Idx: 384 dimensions)
2.  `geo_index` (Idx: 512 dimensions)
3.  `edge_index` (Idx: 512 dimensions)
Rows map perfectly to the FAISS arrays (FAISS Row 0 = SQLite Row 1 (Auto-increment PK offset)). When FAISS returns `index=3`, the Node pulls `row[3]` from the cached SQLite fetch.

---

## 6. Data Ingestion Workflows

FUSION-CAD nodes dynamically index assets *without server restarts*.
1.  **Add Endpoint:** A POST request containing the physical file and metadata hits `Node X: /add`.
2.  **File Processing:** The file is saved structurally to `./cad_files_x/`. If it is a PDF, Poppler generates a PNG representation.
3.  **Vector Generation:** The server synchronously runs `encode_text` on the meta-description, `encode_image` on the PNG, `encode_image_edges` on the edge-extracted form, and `compute_shape_features` on the contour lines.
4.  **Index Mutation:** SQLite is updated. FAISS indices are updated (`geo_index.add(vector)`).
5.  **Completion:** In under 1 second, the new CAD asset is instantly searchable universally by the Broker federations.

---

## 7. Performance, Security, and Scalability Considerations

### 7.1 Scalability
*   **The N+1 Advantage:** If Node A and Node B hit their memory cap (~1 million CAD assets limit of typical memory bounds for FlatIP), an administrator simply spins up Node C, D, and E on separate virtual machines. FAISS search time is `O(db_size)`. By distributing the databases, search times remain locked universally regardless of total system global volume.
*   **Lazy Loading:** Huge AI models (like UniversalEncoder) lazy-load exclusively on-first-call to prevent wait-state system blockades and RAM overkills upon container launch. (Although handled actively by the Waitress threaded startup warmups in Prod).

### 7.2 Security
*   **Stateless Routing:** Total defense against global IP theft. The Broker holds zero intellectual property. To attack the system, one must breach individual separate sovereign nodes.
*   **Sandboxed LLMs:** LLM code-execution operates in tightly guarded `exec` namespaces to prevent path manipulation or reverse shell constructions.

---

## 8. Complete File Tree Reference

```text
C:/Users/scs83/PhysicalProbe/
│
├── broker_app.py                # Main System Federation Orchestrator Router
├── node_a.py                    # Independent Search Engine Node Array A
├── node_b.py                    # Independent Search Engine Node Array B
├── ai_encoder.py                # Core mathematical CLIP and Mini-LM pipeline singleton
├── run_production.py            # Operations shell to spin up Broker+Nodes concurrently
├── check_dbs.py                 # Debug utility evaluating SQL densities
├── test_search.py               # Postman equivalent CLI testing utility
├── list_models.py               # Gemini generic debugging
├── nodes.json                   # System mappings structure 
├── verify_warmup.py             # Ops checks 
├── test_e2e.py / debug_add.py   # Development tooling 
│
├── cad_a.db                     # Physical SQLite File
├── cad_b.db                     # Physical SQLite File 
│
├── cad_files_a/                 # Asset repository (Node A local storage)
└── cad_files_b/                 # Asset repository (Node B local storage)
│
├── frontend/                    # Vite + React Client Dashboard
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx              # Application Component Tree
│       ├── App.css / index.css  # CSS Modules
│       └── main.jsx
│
├── generation/                  # Generative AI Components
│   ├── cad_synthesis.py         # Advanced LLM-based STL Pipeline
│   ├── vision_reranker.py       # (Legacy) External API Reranker logic
│   └── llm_config.py            # API Keys & Generation Rulesets
│
├── geometry/                    # Pure Computer Vision Modules
│   ├── silhouette.py            # Morphology, extraction, shape alignments
│   └── local_reranker.py        # 10-method Maximum Accuracy Offline Reranker Engine
│
└── static/                      # Generated Assets / Public Distribution
    ├── css / images
    └── generated/               # Ephemeral storage for LLM-generated STLs + PDFs
```
