import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
STAGE5_SCORED_CSV  = Path("stage5/stage5_scored.csv")   # input, 500 rows
STAGE4_CLEAN_JSONL = Path("stage4/stage4_clean.jsonl")                        # input, 500 lines

STAGE6_DIR = Path("stage6")
STAGE6_DIR.mkdir(exist_ok=True)
STAGE6_REASONED_CSV = STAGE6_DIR / "stage6_reasoned.csv"   # output, 500 rows

# ---------------------------------------------------------------------------
# Job description constants (text only -- used in concern/strength phrasing)
# ---------------------------------------------------------------------------
JD_SALARY_MIN_LPA = 20
JD_SALARY_MAX_LPA = 45

# ---------------------------------------------------------------------------
# Strength-phrasing thresholds. Deliberately independent of Stage 5's own
# scoring-grace thresholds (even where the values match) so Stage 6 has no
# Python dependency on Stage 5's config -- see design decision 3.
# ---------------------------------------------------------------------------
NOTICE_GRACE_DAYS = 30
GITHUB_BOOST_THRESHOLD = 70

# ---------------------------------------------------------------------------
# Concern-detection thresholds. Deliberately looser than the scoring-grace
# thresholds above, so the written reasoning doesn't nitpick minor,
# already-priced-in imperfections.
# ---------------------------------------------------------------------------
CONCERN_NOTICE_DAYS = 60
CONCERN_INACTIVITY_DAYS = 90
CONCERN_LOW_RESPONSE_RATE = 0.20

# ---------------------------------------------------------------------------
# Skill matching
# ---------------------------------------------------------------------------
JD_SKILL_KEYWORDS = [
    "embedding", "embeddings", "dense retrieval", "retrieval", "vector database",
    "vector db", "vector search", "faiss", "milvus", "pinecone", "weaviate",
    "qdrant", "pgvector", "hybrid search", "semantic search", "rag",
    "retrieval augmented generation", "ndcg", "mrr", "map", "learning to rank",
    "ltr", "fine-tuning", "fine tuning", "lora", "peft", "nlp",
    "information retrieval", "ranking", "reranking", "cross-encoder",
    "bi-encoder", "python", "pytorch", "tensorflow", "transformer", "bert", "llm",
]
MAX_MATCHING_SKILLS_IN_REASONING = 3
