"""
Worker for thread calibration. Run as:
    python stage4/_thread_worker.py <num_threads> <sample_size>
Prints exactly one line at the end: RESULT:<elapsed_seconds>
"""
import sys
import os

num_threads = sys.argv[1]
sample_size = int(sys.argv[2])

# Must happen before importing torch / sentence_transformers / numpy.
os.environ["OMP_NUM_THREADS"] = num_threads
os.environ["MKL_NUM_THREADS"] = num_threads
os.environ["OPENBLAS_NUM_THREADS"] = num_threads
os.environ["NUMEXPR_NUM_THREADS"] = num_threads
os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
import config
from summarize import build_candidate_summary

import torch
torch.set_num_threads(int(num_threads))

from sentence_transformers import SentenceTransformer

profiles = []
with open(config.STAGE3_CLEAN_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        profiles.append(json.loads(line))
        if len(profiles) >= sample_size:
            break

summaries = [build_candidate_summary(p) for p in profiles]

model = SentenceTransformer(config.MODEL_NAME)

start = time.time()
_ = model.encode(
    summaries,
    batch_size=config.ENCODE_BATCH_SIZE,
    normalize_embeddings=config.NORMALIZE_EMBEDDINGS,
    show_progress_bar=False,
    convert_to_numpy=True,
)
elapsed = time.time() - start

print(f"RESULT:{elapsed:.4f}")
