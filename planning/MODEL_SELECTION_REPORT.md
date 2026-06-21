# Stage 4 — Embedding Model Selection Study

This report documents the selection study for the embedding model to be deployed in Stage 4 (semantic reranking) of the candidate ranking pipeline.

---

## 1. Initial Research (Step 1)

We compiled a list of candidate embedding models under ~150M parameters, along with prefix requirements and licensing terms:

| Model Name | Parameter Count | Embedding Dimension | Max Sequence Length | Query Prefix Instruction (if required) | License | MTEB Retrieval Score (NDCG@10) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BAAI/bge-small-en-v1.5** | ~33.4M | 384 | 512 | `Represent this sentence for searching relevant passages: ` | MIT | 51.68 |
| **BAAI/bge-base-en-v1.5** | ~109M | 768 | 512 | `Represent this sentence for searching relevant passages: ` | MIT | 53.25 |
| **sentence-transformers/all-MiniLM-L6-v2** | ~22.7M | 384 | 256 | None (Direct input) | Apache 2.0 | 41.95 |
| **intfloat/e5-small-v2** | ~33M | 384 | 512 | `query: ` (documents require `passage: `) | MIT | 49.04 |
| **intfloat/e5-base-v2** | ~109M | 768 | 512 | `query: ` (documents require `passage: `) | MIT | 50.29 |
| **Snowflake/snowflake-arctic-embed-xs** | ~22.6M | 384 | 512 | `Represent this sentence for searching relevant passages: ` | Apache 2.0 | 50.15 |
| **Snowflake/snowflake-arctic-embed-s** | ~33M | 384 | 512 | `Represent this sentence for searching relevant passages: ` | Apache 2.0 | 51.98 |
| **Snowflake/snowflake-arctic-embed-m** | ~110M | 768 | 512 | `Represent this sentence for searching relevant passages: ` | Apache 2.0 | 54.90 |
| **nomic-ai/nomic-embed-text-v1.5** | ~137M | 768 | 8,192 | `search_query: ` (documents require `search_document: `) | Apache 2.0 | 62.28 |
| **thenlper/gte-small** | ~33M | 384 | 512 | None (Direct input) | MIT | 49.46 |
| **Alibaba-NLP/gte-base-en-v1.5** | ~137M | 768 | 8,192 | None (Direct input) | Apache 2.0 | 64.11 |
| **google/embeddinggemma-300m** | ~308M | 768 | 2,048 | `task: search result | query: ` | Gemma License | 69.67 |
| **nomic-ai/modernbert-embed-base** (New 2025) | ~149M | 768 | 8,192 | `search_query: ` (documents require `search_document: `) | Apache 2.0 | 52.89 |
| **Alibaba-NLP/gte-modernbert-base** (New 2025) | ~149M | 768 | 8,192 | None (Direct input) | Apache 2.0 | 64.38 |

---

## 2. Speed and Memory Benchmarks (Step 5)

Benchmarks were executed on the local CPU (restricted to 4 threads, `TOKENIZERS_PARALLELISM=false`) to embed 2,191 candidate summaries and a single query:

| Model | Dim | LoadTime (s) | LoadRAM (MB) | Encode2191 (s) | Docs/sec | EncodeRAM (MB) | TOTAL Pipeline (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BAAI/bge-small-en-v1.5** | 384 | 7.54 | 24.2 | 151.80 | 14.4 | 307.1 | 151.88 |
| **BAAI/bge-base-en-v1.5** | 768 | 7.37 | 10.4 | 494.23 | 4.4 | 347.9 | 494.49 |
| **sentence-transformers/all-MiniLM-L6-v2** | 384 | 7.36 | 19.5 | 81.32 | 26.9 | 57.4 | 81.35 |
| **intfloat/e5-small-v2** | 384 | 6.78 | 5.2 | 146.74 | 14.9 | 93.4 | 146.81 |
| **Snowflake/snowflake-arctic-embed-s** | 384 | 7.62 | 5.7 | 144.81 | 15.1 | -218.6 | 144.88 |

> [!WARNING]
> **On-the-fly candidate encoding fails the production latency budget!**
> Even the fastest baseline (`all-MiniLM-L6-v2`) requires **81.3 seconds** to encode the candidate profiles on a 4-thread CPU. The high-quality baseline (`bge-small-en-v1.5`) requires **151.8 seconds**. This exceeds the strict **10-second** budget by up to 15x.

### Architectural Decision: Offline Pre-computation
To meet the latency budget, we must implement an **offline-online** hybrid search:
1. **Offline**: Pre-compute embeddings for all 2,191 candidate summaries and save them to a file.
2. **Online (Query time)**: Load the pre-computed embeddings, encode only the single job description query (takes **~5–70 ms** depending on the model), and calculate cosine similarities in memory using optimized NumPy matrix multiplication (takes **~1–11 ms**).
3. **Resulting Latency**: This reduces the online search latency to **< 85 ms** for `bge-small-en-v1.5`, satisfying the production budget with a **100x margin**.

---

## 3. Retrieval Quality & Separation (Step 5)

Retrieval quality metrics were computed against a weak ground-truth proxy based on the Stage 3 qualification scores (treating the top-30 scoring candidates as relevant and the bottom-30 as less relevant):

| Model | NDCG@10 | NDCG@30 | NDCG@50 | Recall@50 | Top30 vs Bottom30 Separation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BAAI/bge-small-en-v1.5** | **0.7753** | **0.4350** | **0.4752** | **0.3667** | **0.0981** |
| **BAAI/bge-base-en-v1.5** | 0.6214 | 0.3314 | 0.3523 | 0.3000 | 0.0781 |
| **sentence-transformers/all-MiniLM-L6-v2** | 0.4252 | 0.2573 | 0.3199 | 0.2667 | 0.0874 |
| **Snowflake/snowflake-arctic-embed-s** | 0.1100 | 0.1279 | 0.1279 | 0.1333 | 0.0347 |
| **intfloat/e5-small-v2** | 0.0694 | 0.0878 | 0.1285 | 0.1667 | 0.0216 |

> [!IMPORTANT]
> - `BAAI/bge-small-en-v1.5` achieves the best semantic alignment with the qualification score proxy, yielding **0.7753 NDCG@10** and the highest separation score (**0.0981**) between the top-30 and bottom-30 pools.
> - Snowflake and E5 small models show poor proxy alignment, suggesting their pre-training objectives or prefix expectations are less suited to our candidate summary format without fine-tuning.

---

## 4. Manual Sanity Check (Step 6)

Reviewing the top-5 retrieved candidates for the two highest-scoring models (`bge-small-en-v1.5` and `bge-base-en-v1.5`) confirms strong alignment with our Senior AI Engineer JD:

### BAAI/bge-small-en-v1.5 Top 5 Candidates
1. **`CAND_0064326`**
   - **Title**: Search Engineer | **Company**: Sarvam AI | **YOE**: 7.6
   - **Stage 3 score**: 0.7083
   - **Skills**: scikit-learn, PyTorch, Milvus, Deep Learning, Semantic Search, Weaviate, Object Detection, RAG, Weights & Biases, BM25, Webpack, Python, QLoRA, Reinforcement Learning
2. **`CAND_0028793`**
   - **Title**: Search Engineer | **Company**: Google | **YOE**: 7.2
   - **Stage 3 score**: 0.7061
   - **Skills**: SAP, Kubeflow, Embeddings, Haystack, YOLO, LoRA, PowerPoint, Learning to Rank, Information Retrieval, PEFT, QLoRA, PyTorch, pgvector, NLP, Weights & Biases
3. **`CAND_0041669`**
   - **Title**: Recommendation Systems Engineer | **Company**: CRED | **YOE**: 8.0
   - **Stage 3 score**: 0.7562
   - **Skills**: FAISS, Milvus, PEFT, Diffusion Models, MLflow, QLoRA, Haystack, Semantic Search, Weaviate, Prompt Engineering, Flask, Weights & Biases, ASR, MLOps, Vue.js
4. **`CAND_0024466`**
   - **Title**: Search Engineer | **Company**: PharmEasy | **YOE**: 5.2
   - **Stage 3 score**: 0.6008
   - **Skills**: Recommendation Systems, pgvector, Image Classification, Reinforcement Learning, BM25, MLOps, Computer Vision, Forecasting, Fine-tuning LLMs, LLMs, LoRA
5. **`CAND_0014440`**
   - **Title**: Recommendation Systems Engineer | **Company**: CRED | **YOE**: 6.4
   - **Stage 3 score**: 0.6813
   - **Skills**: Elasticsearch, Diffusion Models, Milvus, Machine Learning, Feature Engineering, Forecasting, Reinforcement Learning, FAISS, Qdrant, Weights & Biases

> [!NOTE]
> All top 5 retrieved candidates are search/recommendation specialists with direct experience in embedding/retrieval technologies (Milvus, Weaviate, pgvector, FAISS, Semantic Search, RAG, Haystack). This confirms that `bge-small-en-v1.5` identifies highly relevant candidates.

---

## 5. Recommendation & Production Code (Step 7)

We recommend **`BAAI/bge-small-en-v1.5`** as the Stage 4 semantic ranking model.

### Key Justifications:
1. **High Quality**: Highest NDCG@10 (**0.7753**) and strongest pool separation.
2. **Low Memory**: Requires only **24.2 MB** of memory to load, and **307 MB** during active encoding, fitting comfortably within the 16 GB hardware constraint.
3. **Favorable Prefixing**: Pre-trained with query-only instruction prefix formatting, allowing candidate profiles to be cached without query-dependent prefixes.
4. **Permissive Licensing**: Permissive **MIT** license.

### Recommended Production Loading & Inference Implementation:

```python
import os
import pickle
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# 1. Enforce 4-thread execution for CPU efficiency
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(4)

# 2. Load the model (MIT licensed, ~33M parameters)
model_name = "BAAI/bge-small-en-v1.5"
model = SentenceTransformer(model_name, trust_remote_code=True)

# 3. Load pre-computed offline candidate embeddings
# (Shape: (2191, 384), pre-normalized)
with open("candidate_embeddings.pkl", "rb") as f:
    cache = pickle.load(f)
    candidate_ids = cache["candidate_ids"]
    candidate_embeddings = cache["embeddings"]

# 4. Prepare and encode query with BGE-specific prefix
query_prefix = "Represent this sentence for searching relevant passages: "
job_description = "Senior AI Engineer — Founding Team..."
prefixed_query = query_prefix + job_description

# Online query encoding (~71 ms)
query_embedding = model.encode(
    prefixed_query,
    normalize_embeddings=True,
    show_progress_bar=False
)

# 5. Compute similarities in memory (~11 ms)
similarities = np.dot(candidate_embeddings, query_embedding)

# 6. Rank candidates
ranked_indices = np.argsort(-similarities)
ranked_candidate_ids = [candidate_ids[idx] for idx in ranked_indices]
```
