"""
benchmark_models.py
Benchmarks N candidate embedding models on:
  1. SPEED   — model load time, encode time for 2,191 docs + 1 query
  2. MEMORY  — peak RSS during encoding
  3. QUALITY — proxy NDCG@10/30, agreement with Stage 3 ranking,
               and a manual top-10 inspection printout

Run: python benchmark_models.py
Expected total runtime: 5-15 minutes (this is a ONE-TIME research script,
NOT subject to the 10-second production budget).
"""
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import pickle
import gc
import json
import numpy as np
import psutil
import torch
torch.set_num_threads(4)

# Safe import for tabulate, with a manual fallback
try:
    from tabulate import tabulate
except ImportError:
    def tabulate(rows, headers=None):
        if not rows:
            return ""
        col_widths = [max(len(str(val)) for val in col) for col in zip(*(rows + ([headers] if headers else [])))]
        line = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
        result = []
        if headers:
            result.append(line)
            result.append("| " + " | ".join(str(val).ljust(w) for val, w in zip(headers, col_widths)) + " |")
            result.append(line.replace("+", "|")) # separator line
        for row in rows:
            result.append("| " + " | ".join(str(val).ljust(w) for val, w in zip(row, col_widths)) + " |")
        result.append(line)
        return "\n".join(result)

# Load corpus and proxy ground truth
script_dir = os.path.dirname(os.path.abspath(__file__))
corpus_path = os.path.join(script_dir, 'benchmark_corpus.pkl')
gt_path = os.path.join(script_dir, 'ground_truth_proxy.pkl')
results_path = os.path.join(script_dir, 'benchmark_results.json')

with open(corpus_path, 'rb') as f:
    data = pickle.load(f)
with open(gt_path, 'rb') as f:
    gt = pickle.load(f)


candidate_texts = data['candidate_texts']
candidate_ids = data['candidate_ids']
jd_query = data['jd_query']
top_30_ids = gt['top_30_ids']
bottom_30_ids = gt['bottom_30_ids']

# ── MODELS TO BENCHMARK ──────────────────────────────────────────────────────
MODELS_TO_TEST = [
    {
        'name': 'BAAI/bge-small-en-v1.5',
        'query_prefix': 'Represent this sentence for searching relevant passages: ',
        'doc_prefix': '',
    },
    {
        'name': 'BAAI/bge-base-en-v1.5',
        'query_prefix': 'Represent this sentence for searching relevant passages: ',
        'doc_prefix': '',
    },
    {
        'name': 'sentence-transformers/all-MiniLM-L6-v2',
        'query_prefix': '',
        'doc_prefix': '',
    },
    {
        'name': 'intfloat/e5-small-v2',
        'query_prefix': 'query: ',
        'doc_prefix': 'passage: ',
    },
    {
        'name': 'Snowflake/snowflake-arctic-embed-s',
        'query_prefix': 'Represent this sentence for searching relevant passages: ',
        'doc_prefix': '',
    },]


def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def cosine_sim_matrix(query_vec, doc_vecs):
    """query_vec: (d,), doc_vecs: (n, d). Both should be pre-normalized."""
    return doc_vecs @ query_vec


def compute_ndcg_at_k(ranked_ids, relevant_set, k):
    """Simple binary-relevance NDCG@k."""
    dcg = 0.0
    for i, cid in enumerate(ranked_ids[:k]):
        rel = 1.0 if cid in relevant_set else 0.0
        dcg += rel / np.log2(i + 2)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def benchmark_one_model(model_config: dict) -> dict:
    from sentence_transformers import SentenceTransformer

    name = model_config['name']
    q_prefix = model_config['query_prefix']
    d_prefix = model_config['doc_prefix']

    print(f"\n{'='*70}\nBenchmarking: {name}\n{'='*70}")

    gc.collect()
    baseline_ram = get_rss_mb()

    # ── Load ──────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        # Use trust_remote_code=True for newer or custom architectures if needed
        model = SentenceTransformer(name, trust_remote_code=True)
    except Exception as e:
        print(f"  FAILED TO LOAD: {e}")
        return {'name': name, 'status': 'LOAD_FAILED', 'error': str(e)}
    load_time = time.perf_counter() - t0
    load_ram = get_rss_mb() - baseline_ram

    try:
        dim = model.get_sentence_embedding_dimension()
        max_seq = model.max_seq_length
    except Exception as e:
        dim = 0
        max_seq = 0

    # ── Encode candidates ─────────────────────────────────────────────────────
    prefixed_docs = [d_prefix + t for t in candidate_texts]

    t0 = time.perf_counter()
    try:
        doc_embeddings = model.encode(
            prefixed_docs,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
    except Exception as e:
        print(f"  FAILED TO ENCODE DOCUMENTS: {e}")
        return {'name': name, 'status': 'ENCODE_FAILED', 'error': str(e)}
    encode_time = time.perf_counter() - t0
    encode_ram = get_rss_mb() - baseline_ram - load_ram

    # ── Encode query ──────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        query_embedding = model.encode(
            q_prefix + jd_query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as e:
        print(f"  FAILED TO ENCODE QUERY: {e}")
        return {'name': name, 'status': 'QUERY_ENCODE_FAILED', 'error': str(e)}
    query_encode_time = time.perf_counter() - t0

    # ── Similarity search ─────────────────────────────────────────────────────
    t0 = time.perf_counter()
    sims = cosine_sim_matrix(query_embedding, doc_embeddings)
    ranked_indices = np.argsort(-sims)
    ranked_ids = [candidate_ids[i] for i in ranked_indices]
    search_time = time.perf_counter() - t0

    # ── Quality metrics (proxy ground truth) ──────────────────────────────────
    ndcg10 = compute_ndcg_at_k(ranked_ids, top_30_ids, 10)
    ndcg30 = compute_ndcg_at_k(ranked_ids, top_30_ids, 30)
    ndcg50 = compute_ndcg_at_k(ranked_ids, top_30_ids, 50)

    top_50_retrieved = set(ranked_ids[:50])
    recall_at_50 = len(top_50_retrieved & top_30_ids) / len(top_30_ids)

    # Check separation: do top-30 QUALIFICATION_SCORE candidates get
    # meaningfully higher similarity than bottom-30?
    top30_sims = [sims[candidate_ids.index(cid)] for cid in top_30_ids if cid in candidate_ids]
    bottom30_sims = [sims[candidate_ids.index(cid)] for cid in bottom_30_ids if cid in candidate_ids]
    separation = np.mean(top30_sims) - np.mean(bottom30_sims) if top30_sims and bottom30_sims else 0.0

    total_pipeline_time = encode_time + query_encode_time + search_time

    result = {
        'name': name,
        'status': 'OK',
        'dim': dim,
        'max_seq_length': max_seq,
        'load_time_sec': round(load_time, 3),
        'load_ram_mb': round(load_ram, 1),
        'encode_2191_docs_sec': round(encode_time, 3),
        'encode_ram_mb': round(encode_ram, 1),
        'query_encode_sec': round(query_encode_time, 4),
        'search_sec': round(search_time, 4),
        'total_production_pipeline_sec': round(total_pipeline_time, 3),
        'docs_per_sec': round(len(candidate_texts) / encode_time, 1),
        'ndcg_at_10_proxy': round(ndcg10, 4),
        'ndcg_at_30_proxy': round(ndcg30, 4),
        'ndcg_at_50_proxy': round(ndcg50, 4),
        'recall_at_50_proxy': round(recall_at_50, 4),
        'score_separation_proxy': round(float(separation), 4),
        'top_10_candidate_ids': ranked_ids[:10],
    }

    # Free memory before next model
    del model, doc_embeddings, query_embedding
    gc.collect()

    return result


# ── RUN ALL BENCHMARKS ──────────────────────────────────────────────────────
all_results = []
for config in MODELS_TO_TEST:
    result = benchmark_one_model(config)
    all_results.append(result)

# ── REPORT ───────────────────────────────────────────────────────────────────
print("\n\n" + "="*100)
print("FINAL BENCHMARK REPORT")
print("="*100)

successful = [r for r in all_results if r.get('status') == 'OK']
failed = [r for r in all_results if r.get('status') != 'OK']

if failed:
    print("\nFAILED TO LOAD:")
    for r in failed:
        print(f"  {r['name']}: {r.get('error', 'unknown error')}")

print("\nSPEED & MEMORY:")
speed_table = [[
    r['name'], r['dim'], f"{r['load_time_sec']}s", f"{r['load_ram_mb']}MB",
    f"{r['encode_2191_docs_sec']}s", f"{r['docs_per_sec']}/s",
    f"{r['encode_ram_mb']}MB", f"{r['total_production_pipeline_sec']}s"
] for r in successful]
print(tabulate(speed_table, headers=[
    'Model', 'Dim', 'LoadTime', 'LoadRAM', 'Encode2191', 'Docs/sec',
    'EncodeRAM', 'TOTAL pipeline'
]))

print("\nQUALITY (proxy metrics vs Stage 3 QUALIFICATION_SCORE ranking):")
quality_table = [[
    r['name'], r['ndcg_at_10_proxy'], r['ndcg_at_30_proxy'],
    r['ndcg_at_50_proxy'], r['recall_at_50_proxy'], r['score_separation_proxy']
] for r in successful]
print(tabulate(quality_table, headers=[
    'Model', 'NDCG@10', 'NDCG@30', 'NDCG@50', 'Recall@50', 'Top30vsBottom30 Sep'
]))

# Save full results first to prevent print crashes from losing data
with open(results_path, 'w') as f:
    json.dump(all_results, f, indent=2)
print("\nFull results saved to benchmark_results.json")

print("\nBUDGET CHECK (must be < 10 seconds for Stage 4 production run):")
for r in successful:
    status = "[PASS]" if r['total_production_pipeline_sec'] < 10.0 else "[FAIL]"
    print(f"  {status}  {r['name']}: {r['total_production_pipeline_sec']}s")

# ── RECOMMENDATION LOGIC ─────────────────────────────────────────────────────
print("\n" + "="*100)
print("RECOMMENDATION")
print("="*100)

within_budget = [r for r in successful if r['total_production_pipeline_sec'] < 10.0]
if not within_budget:
    print("WARNING: NO MODEL FITS THE 10-SECOND BUDGET. Consider faiss-cpu for the")
    print("   search step, batch_size tuning, or a smaller model not yet tested.")
else:
    # Rank by NDCG@10 among those within budget, with a comfortable margin
    comfortable = [r for r in within_budget if r['total_production_pipeline_sec'] < 7.0]
    pool = comfortable if comfortable else within_budget
    best = max(pool, key=lambda r: r['ndcg_at_10_proxy'])
    print(f"Best model within time budget (prioritizing NDCG@10, then speed margin):")
    print(f"  -> {best['name']}")
    print(f"    NDCG@10: {best['ndcg_at_10_proxy']}, "
          f"Pipeline time: {best['total_production_pipeline_sec']}s, "
          f"Separation: {best['score_separation_proxy']}")
    print(f"\nTop 10 candidates this model retrieved for the JD query:")
    for cid in best['top_10_candidate_ids']:
        print(f"    {cid}")
