"""
build_ground_truth_proxy.py
Creates a proxy relevance ranking using the Stage 3 qualification_score
(already computed via rule-based keyword signals) as a WEAK ground truth.
"""
import os
import pickle
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
corpus_path = os.path.join(script_dir, 'benchmark_corpus.pkl')
gt_path = os.path.join(script_dir, 'ground_truth_proxy.pkl')

print(f"Loading corpus from: {corpus_path}")
with open(corpus_path, 'rb') as f:
    data = pickle.load(f)

raw = data['raw_candidates']
scores = [(c.get('candidate_id'), float(c.get('qualification_score', 0) or 0))
          for c in raw]
scores.sort(key=lambda x: -x[1])

top_30_ids = set(cid for cid, _ in scores[:30])
bottom_30_ids = set(cid for cid, _ in scores[-30:])

print(f"Top 30 qualification_score range: "
      f"{scores[29][1]:.3f} to {scores[0][1]:.3f}")
print(f"Bottom 30 qualification_score range: "
      f"{scores[-1][1]:.3f} to {scores[-30][1]:.3f}")

with open(gt_path, 'wb') as f:
    pickle.dump({'top_30_ids': top_30_ids, 'bottom_30_ids': bottom_30_ids}, f)
print(f"Successfully generated {gt_path}")
