import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json

# Must read thread_config.json and set env vars BEFORE importing torch.
import config as _config_for_threads

if not _config_for_threads.THREAD_CONFIG_PATH.exists():
    print("FAIL: thread_config.json not found. Run stage4/calibrate_threads.py first.")
    sys.exit(1)

with open(_config_for_threads.THREAD_CONFIG_PATH, "r", encoding="utf-8") as f:
    _thread_cfg = json.load(f)
_num_threads = str(_thread_cfg["num_threads"])

os.environ["OMP_NUM_THREADS"] = _num_threads
os.environ["MKL_NUM_THREADS"] = _num_threads
os.environ["OPENBLAS_NUM_THREADS"] = _num_threads
os.environ["NUMEXPR_NUM_THREADS"] = _num_threads
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import numpy as np
import pandas as pd
import torch
import config
from summarize import build_jd_query

torch.set_num_threads(int(_num_threads))

from sentence_transformers import SentenceTransformer


def main():
    print("=" * 70)
    print("STAGE 4 — ONLINE RANKING")
    print("=" * 70)

    if not config.EMBEDDINGS_PATH.exists() or not config.CANDIDATE_IDS_PATH.exists():
        print("FAIL: cached embeddings not found. Run stage4/embed_offline.py first.")
        sys.exit(1)

    # --- Model load: measured, but explicitly NOT counted against the 10s
    # online budget (production assumes a warm/already-loaded model process). ---
    print(f"Loading model {config.MODEL_NAME} (load time logged, not budget-counted) ...")
    load_start = time.time()
    model = SentenceTransformer(config.MODEL_NAME)
    load_elapsed = time.time() - load_start
    print(f"Model loaded in {load_elapsed:.2f}s.")

    # --- Budgeted portion starts here ---
    budget_start = time.time()

    jd_text = build_jd_query()
    jd_text_prefixed = config.QUERY_PREFIX + jd_text

    query_embedding = model.encode(
        [jd_text_prefixed],
        normalize_embeddings=config.NORMALIZE_EMBEDDINGS,
        show_progress_bar=False,
        convert_to_numpy=True,
    )[0]

    candidate_embeddings = np.load(config.EMBEDDINGS_PATH)
    with open(config.CANDIDATE_IDS_PATH, "r", encoding="utf-8") as f:
        candidate_ids = json.load(f)

    # Both sides are L2-normalized (NORMALIZE_EMBEDDINGS=True), so the dot
    # product is exactly the cosine similarity.
    similarities = candidate_embeddings @ query_embedding

    order = np.argsort(-similarities)  # descending
    ranked_ids = [candidate_ids[i] for i in order]
    ranked_scores = [float(similarities[i]) for i in order]

    budget_elapsed = time.time() - budget_start
    within_budget = budget_elapsed < config.ONLINE_BUDGET_SECONDS

    # --- Write results (this write is also inside the measured window since
    # it's a normal part of returning a ranking response) ---
    results_df = pd.DataFrame({
        "candidate_id": ranked_ids,
        "semantic_score": ranked_scores,
        "semantic_rank": list(range(1, len(ranked_ids) + 1)),
    })
    results_df.to_csv(config.RANKED_RESULTS_CSV, index=False)

    budget_elapsed_with_write = time.time() - budget_start
    within_budget = budget_elapsed_with_write < config.ONLINE_BUDGET_SECONDS

    timing_log = {
        "model_load_seconds": load_elapsed,
        "ranking_seconds_budgeted_portion": budget_elapsed_with_write,
        "budget_seconds": config.ONLINE_BUDGET_SECONDS,
        "within_budget": within_budget,
        "n_candidates_ranked": len(ranked_ids),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(config.ONLINE_TIMING_LOG, "w", encoding="utf-8") as f:
        json.dump(timing_log, f, indent=2)

    print("-" * 70)
    if within_budget:
        print(f"PASS: budgeted online ranking took {budget_elapsed_with_write:.3f}s "
              f"(budget: {config.ONLINE_BUDGET_SECONDS}s)")
    else:
        print(f"** FAIL/WARNING **: budgeted online ranking took {budget_elapsed_with_write:.3f}s, "
              f"exceeding the {config.ONLINE_BUDGET_SECONDS}s budget. "
              f"Results were still written for debugging — investigate before treating Stage 4 as done.")
    print("-" * 70)

    print(f"Semantic score stats over {len(ranked_scores)} candidates:")
    scores_arr = np.array(ranked_scores)
    print(f"  min={scores_arr.min():.4f}  max={scores_arr.max():.4f}  "
          f"mean={scores_arr.mean():.4f}  median={np.median(scores_arr):.4f}")

    print(f"\nTop 20 candidates by semantic similarity to the JD:")
    for i in range(min(20, len(ranked_ids))):
        print(f"  rank={i+1:>3}  candidate_id={ranked_ids[i]}  score={ranked_scores[i]:.4f}")

    print(f"\nSaved ranked results -> {config.RANKED_RESULTS_CSV}")
    print(f"Saved timing log -> {config.ONLINE_TIMING_LOG}")
    print("STAGE 4 ONLINE RANKING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
