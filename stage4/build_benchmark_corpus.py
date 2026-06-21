"""
build_benchmark_corpus.py
Builds the real query + real candidate texts used for benchmarking,
using the SAME summarization logic Stage 4 will use in production.
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Ensure working directory is correct
os.chdir(Path(__file__).resolve().parent)

# Load the real Stage 3 output CSV (which has flat columns)
df = pd.read_csv('../stage3/candidates_stage3_scored.csv')
# Filter to qualified candidates only
df_qual = df[df['QUALIFICATION_ZONE'] == 'QUALIFIED'].copy()
print(f"Loaded {len(df_qual)} qualified candidates from stage3/candidates_stage3_scored.csv")

def safe_str(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip()

def summarize_candidate(row) -> str:
    """
    Structured summary - same field set Stage 4 will use.
    """
    title = safe_str(row.get('profile_current_title'))
    skills = safe_str(row.get('skills_all_names')).replace('|', ', ')[:300]
    yoe = safe_str(row.get('profile_years_of_experience'))
    work = safe_str(row.get('career_all_descriptions_concat'))[:500]
    summary = safe_str(row.get('profile_summary'))[:200]

    parts = []
    if title:
        parts.append(f"Role: {title}")
    if skills:
        parts.append(f"Skills: {skills}")
    if yoe:
        parts.append(f"Experience: {yoe} years")
    if work:
        parts.append(f"Work: {work}")
    if summary:
        parts.append(f"Summary: {summary}")
    return ' | '.join(parts) if parts else "No data"

# Build the real corpus
candidate_texts = [summarize_candidate(row) for _, row in df_qual.iterrows()]
candidate_ids = [safe_str(row.get('candidate_id')) for _, row in df_qual.iterrows()]

print(f"Sample candidate text (first one):")
print(candidate_texts[0][:300])
print(f"\nAvg text length: {np.mean([len(t) for t in candidate_texts]):.0f} chars")
print(f"Max text length: {max(len(t) for t in candidate_texts)} chars")

# The real JD query text
JD_QUERY = (
    "Senior AI Engineer, Founding Team, applied machine learning engineer "
    "shipping ranking, retrieval and search systems to production users at "
    "a product company. Required skills: sentence embeddings, dense "
    "retrieval, sentence-transformers, BGE, E5, OpenAI embeddings, Cohere "
    "embeddings, vector databases, hybrid search, Pinecone, Weaviate, "
    "Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS, pgvector, strong "
    "Python engineering, ranking evaluation metrics NDCG, MRR, MAP, A/B "
    "testing, offline and online evaluation. Nice to have: LoRA, QLoRA "
    "fine-tuning, learning-to-rank models. 5 to 9 years of experience."
)

# Convert to records format matching Stage 3 clean profiles list for pickle compatibility
# We can load the clean records from stage3_clean.jsonl and map them by candidate_id to be safe
import json
candidates_map = {}
with open('../stage3/stage3_clean.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            c = json.loads(line)
            candidates_map[c['candidate_id']] = c

candidates = [candidates_map[cid] for cid in candidate_ids if cid in candidates_map]
print(f"Matched {len(candidates)} raw candidates from JSONL")

# Save for reuse across model benchmarks
import pickle
with open('benchmark_corpus.pkl', 'wb') as f:
    pickle.dump({
        'candidate_texts': candidate_texts,
        'candidate_ids': [c['candidate_id'] for c in candidates],
        'jd_query': JD_QUERY,
        'raw_candidates': candidates,
    }, f)

print(f"\nSaved benchmark corpus: {len(candidate_texts)} candidates + 1 JD query")
