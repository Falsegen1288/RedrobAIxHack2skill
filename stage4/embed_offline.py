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
import torch
import config
from summarize import build_candidate_summary

torch.set_num_threads(int(_num_threads))  # redundant safety alongside env vars

from sentence_transformers import SentenceTransformer


def main():
    print("=" * 70)
    print("STAGE 4 — OFFLINE EMBEDDING (untimed cache-build step)")
    print(f"Using num_threads={_num_threads} (from calibration: {_thread_cfg['calibrated_at']})")
    print("=" * 70)

    profiles = []
    with open(config.STAGE3_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            profiles.append(json.loads(line))

    print(f"Loaded {len(profiles)} candidate profiles from {config.STAGE3_CLEAN_JSONL}")
    if len(profiles) != 2191:
        print(f"WARNING: expected 2,191 profiles, found {len(profiles)}. Continuing anyway.")

    candidate_ids = []
    summaries = []
    skipped = 0
    for p in profiles:
        cid = p.get("candidate_id")
        if not cid:
            skipped += 1
            continue
        try:
            summary = build_candidate_summary(p)
        except Exception as e:
            print(f"WARNING: failed to build summary for {cid}: {e}. Skipping this candidate.")
            skipped += 1
            continue
        candidate_ids.append(cid)
        summaries.append(summary)

    if skipped:
        print(f"WARNING: {skipped} candidates were skipped due to missing id or summary build errors.")
    print(f"Built {len(summaries)} structured summaries. Example summary (first candidate):")
    print("-" * 70)
    print(summaries[0])
    print("-" * 70)

    print(f"Loading model {config.MODEL_NAME} ...")
    load_start = time.time()
    model = SentenceTransformer(config.MODEL_NAME)
    load_elapsed = time.time() - load_start
    print(f"Model loaded in {load_elapsed:.2f}s. max_seq_length={model.max_seq_length}")

    print(f"Encoding {len(summaries)} candidate summaries "
          f"(batch_size={config.ENCODE_BATCH_SIZE}, normalize_embeddings={config.NORMALIZE_EMBEDDINGS}) ...")
    encode_start = time.time()
    embeddings = model.encode(
        summaries,
        batch_size=config.ENCODE_BATCH_SIZE,
        normalize_embeddings=config.NORMALIZE_EMBEDDINGS,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    encode_elapsed = time.time() - encode_start
    docs_per_sec = len(summaries) / encode_elapsed if encode_elapsed > 0 else float("inf")

    print(f"Encoding done in {encode_elapsed:.2f}s ({docs_per_sec:.2f} docs/sec). "
          f"[This step is UNTIMED/uncapped per spec — logged for reference only.]")
    print(f"Embeddings shape: {embeddings.shape}")

    assert embeddings.shape[0] == len(candidate_ids), "embedding count must match candidate_id count"
    assert embeddings.shape[1] == 384, f"expected 384-dim embeddings, got {embeddings.shape[1]}"

    np.save(config.EMBEDDINGS_PATH, embeddings)
    with open(config.CANDIDATE_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(candidate_ids, f)

    metadata = {
        "model_name": config.MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "n_candidates": int(embeddings.shape[0]),
        "model_load_seconds": load_elapsed,
        "encode_seconds": encode_elapsed,
        "docs_per_sec": docs_per_sec,
        "num_threads_used": int(_num_threads),
        "offline_untimed": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(config.EMBED_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 70)
    print(f"Saved embeddings -> {config.EMBEDDINGS_PATH}")
    print(f"Saved candidate_ids -> {config.CANDIDATE_IDS_PATH}")
    print(f"Saved metadata -> {config.EMBED_METADATA_PATH}")
    print("STAGE 4 OFFLINE EMBEDDING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
