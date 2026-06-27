"""
Stage 4 configuration — every path, threshold, and constant lives here.
If a value needs to change, change it here, not in the other scripts.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all relative to the project root / current working directory)
# ---------------------------------------------------------------------------
STAGE3_CLEAN_JSONL = Path("stage3/stage3_clean.jsonl")            # input, 2,191 lines
STAGE3_SCORED_CSV  = Path("stage3/candidates_stage3_scored.csv")  # input, 100,000 x 161

STAGE4_DIR = Path("stage4")
STAGE4_DIR.mkdir(exist_ok=True)

THREAD_CONFIG_PATH  = STAGE4_DIR / "thread_config.json"
EMBEDDINGS_PATH      = STAGE4_DIR / "candidate_embeddings.npy"
CANDIDATE_IDS_PATH   = STAGE4_DIR / "candidate_ids.json"
EMBED_METADATA_PATH  = STAGE4_DIR / "embed_metadata.json"
RANKED_RESULTS_CSV   = STAGE4_DIR / "ranked_results.csv"
ONLINE_TIMING_LOG    = STAGE4_DIR / "online_timing.json"

STAGE4_SCORED_CSV  = Path("stage4/candidates_stage4_scored.csv")  # output, 100,000 rows
STAGE4_CLEAN_JSONL = Path("stage4/stage4_clean.jsonl")             # output, exactly 500 rows

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# No prefix is applied to candidate documents — standard BGE convention.
NORMALIZE_EMBEDDINGS = True   # so dot product == cosine similarity
ENCODE_BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# Thread calibration (see §1 of the prompt this was generated from)
# ---------------------------------------------------------------------------
THREAD_CANDIDATES = [1, 2, 4, 6, 8, 12]
CALIBRATION_SAMPLE_SIZE = 150   # number of stage3_clean.jsonl docs used to time each candidate

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 500
ONLINE_BUDGET_SECONDS = 10.0   # excludes model load time, see design note in §1

# Non-blocking HITL sanity zone around the cutoff. Does NOT change which
# candidates land in RETRIEVED vs UNRETRIEVED.
BOUNDARY_ZONE_WIDTH = 20   # flags ranks [TOP_K - 20, TOP_K + 20] = [481, 520]

# ---------------------------------------------------------------------------
# Profile-summary construction
# ---------------------------------------------------------------------------
MAX_DESCRIPTION_CHARS = 600   # cap on concatenated career-history description text
MAX_TITLES = 6                # cap on number of past titles included
MAX_SKILLS = 25                # cap on number of skills included (highest proficiency first)

PROFICIENCY_RANK = {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}

PRIORITY_KEYWORDS = [
    "embedding", "embeddings", "dense retrieval", "retrieval", "vector database",
    "vector db", "vector search", "faiss", "milvus", "pinecone", "weaviate",
    "qdrant", "pgvector", "hybrid search", "semantic search", "rag",
    "retrieval augmented generation", "ndcg", "mrr", "map", "a/b test",
    "ab test", "learning to rank", "ltr", "fine-tun", "lora", "peft",
    "transformer", "bert", "llm", "large language model", "nlp",
    "information retrieval", "ranking", "reranking", "cross-encoder",
    "bi-encoder", "sentence-transformers", "huggingface", "python",
    "pytorch", "tensorflow",
]

# ---------------------------------------------------------------------------
# Job description (Senior AI Engineer — Founding Team)
# ---------------------------------------------------------------------------
JD_ROLE_TEXT = "Senior AI Engineer, Founding Team, Redrob AI"
JD_EXPERIENCE_TEXT = "4-9 years experience, hybrid Pune or Noida India"

JD_MUST_HAVE = [
    "Building and deploying dense retrieval and embedding-based search systems",
    "Hands-on experience with vector databases or hybrid search such as FAISS "
    "Milvus Pinecone Weaviate Qdrant pgvector or OpenSearch hybrid BM25 plus vector",
    "Strong production Python engineering",
    "Ranking evaluation methodology including NDCG MRR MAP and A/B testing "
    "of ranking or recommendation systems",
]
JD_NICE_TO_HAVE = [
    "Fine-tuning or parameter-efficient tuning of language models such as LoRA or PEFT",
    "Learning-to-rank approaches",
]
