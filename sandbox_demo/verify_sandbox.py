import sys
import os
import orjson
from pathlib import Path

# Ensure the sandbox_demo directory is in the path
DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

from sandbox_runner import run_in_memory_pipeline

def main():
    print("=" * 60)
    print("RUNNING AUTOMATED SANDBOX VERIFICATION")
    print("=" * 60)

    # 1. Load sample candidates
    sample_path = DEMO_DIR / "sample_candidates.json"
    if not sample_path.exists():
        print(f"FAIL: Sample candidates file not found at {sample_path}")
        sys.exit(1)
        
    with open(sample_path, "rb") as f:
        candidates = orjson.loads(f.read())
        
    print(f"Loaded {len(candidates)} candidates from {sample_path.name}")
    
    # 2. Run the pipeline with K=10
    k = 10
    print(f"Running pipeline with K = {k}...")
    submission_df, logs, invalid_count, filtered_count = run_in_memory_pipeline(candidates, k)
    
    # 3. Assertions
    if submission_df is None:
        print("FAIL: Pipeline returned None submission DataFrame.")
        sys.exit(1)
        
    print("\nLogs generated during execution:")
    for line in logs:
        print(f"  [LOG] {line}")
        
    print("\nVerifying DataFrame structure:")
    print(submission_df)
    
    assert len(submission_df) > 0, "No candidates returned"
    assert len(submission_df) <= k, f"Expected at most {k} candidates, got {len(submission_df)}"
    
    expected_cols = {"candidate_id", "rank", "score", "reasoning"}
    actual_cols = set(submission_df.columns)
    assert expected_cols == actual_cols, f"Expected columns {expected_cols}, got {actual_cols}"
    
    assert list(submission_df["rank"]) == list(range(1, len(submission_df) + 1)), "Ranks are not sequential 1 to K"
    
    # Check that score is sorted descending
    scores = list(submission_df["score"])
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), "Scores are not sorted descending"
    
    print("\n" + "=" * 60)
    print("SUCCESS: Sandbox verification passed all checks!")
    print("=" * 60)

if __name__ == "__main__":
    main()
