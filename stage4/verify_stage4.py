import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import pandas as pd
import config


def main():
    print("=" * 70)
    print("STAGE 4 — FINAL VERIFICATION")
    print("=" * 70)

    failures = []

    # --- candidates_stage4_scored.csv checks ---
    df = pd.read_csv(config.STAGE4_SCORED_CSV)
    print(f"candidates_stage4_scored.csv: {len(df)} rows, {len(df.columns)} columns")
    if len(df) != 100_000:
        failures.append(f"expected 100,000 rows in {config.STAGE4_SCORED_CSV}, got {len(df)}")

    if df["candidate_id"].duplicated().any():
        failures.append("duplicate candidate_id values found in candidates_stage4_scored.csv")

    zone_counts = df["SEMANTIC_ZONE"].value_counts()
    print("SEMANTIC_ZONE counts:")
    print(zone_counts.to_string())
    n_retrieved = int((df["SEMANTIC_ZONE"] == "RETRIEVED").sum())
    n_unretrieved = int((df["SEMANTIC_ZONE"] == "UNRETRIEVED").sum())
    if n_retrieved != config.TOP_K:
        failures.append(f"expected {config.TOP_K} RETRIEVED rows, got {n_retrieved}")

    retrieved_scores = df.loc[df["SEMANTIC_ZONE"] == "RETRIEVED", "SEMANTIC_SCORE"]
    if retrieved_scores.isna().any():
        failures.append("found NaN SEMANTIC_SCORE among RETRIEVED rows")
    print(f"SEMANTIC_SCORE stats (RETRIEVED only): min={retrieved_scores.min():.4f} "
          f"max={retrieved_scores.max():.4f} mean={retrieved_scores.mean():.4f} "
          f"median={retrieved_scores.median():.4f}")

    not_eligible_scores = df.loc[df["SEMANTIC_ZONE"] == "NOT_ELIGIBLE", "SEMANTIC_SCORE"]
    if not_eligible_scores.notna().any():
        failures.append("found non-NaN SEMANTIC_SCORE among NOT_ELIGIBLE rows (should all be NaN)")

    # --- monotonicity check: ranks 1..500 should have non-increasing scores ---
    retrieved_df = df[df["SEMANTIC_ZONE"] == "RETRIEVED"].sort_values("SEMANTIC_RANK")
    scores_sorted = retrieved_df["SEMANTIC_SCORE"].to_numpy()
    if not np.all(np.diff(scores_sorted) <= 1e-9):
        failures.append("SEMANTIC_SCORE is not monotonically non-increasing across SEMANTIC_RANK 1..500")
    else:
        print("OK: SEMANTIC_SCORE is monotonically non-increasing across ranks 1-500.")

    # --- stage4_clean.jsonl checks ---
    profiles = []
    with open(config.STAGE4_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                profiles.append(json.loads(line))
    print(f"stage4_clean.jsonl: {len(profiles)} profiles")
    if len(profiles) != config.TOP_K:
        failures.append(f"expected {config.TOP_K} profiles in stage4_clean.jsonl, got {len(profiles)}")

    jsonl_ids = set(p["candidate_id"] for p in profiles)
    csv_retrieved_ids = set(df.loc[df["SEMANTIC_ZONE"] == "RETRIEVED", "candidate_id"])
    if jsonl_ids != csv_retrieved_ids:
        only_in_jsonl = jsonl_ids - csv_retrieved_ids
        only_in_csv = csv_retrieved_ids - jsonl_ids
        failures.append(f"stage4_clean.jsonl and CSV RETRIEVED set mismatch: "
                         f"{len(only_in_jsonl)} only in jsonl, {len(only_in_csv)} only in csv")
    else:
        print("OK: stage4_clean.jsonl candidate_id set exactly matches CSV RETRIEVED set.")

    if len(jsonl_ids) != len(profiles):
        failures.append("duplicate candidate_id values found in stage4_clean.jsonl")

    # --- spot check: top 20 ---
    print("\nSpot check — top 20 candidates in stage4_clean.jsonl:")
    for p in profiles[:20]:
        prof = p.get("profile", {})
        print(f"  {p['candidate_id']}  |  {prof.get('current_title','?')}  |  "
              f"{prof.get('years_of_experience','?')} YOE  |  {prof.get('current_company','?')}")

    # --- timing check ---
    if config.ONLINE_TIMING_LOG.exists():
        with open(config.ONLINE_TIMING_LOG, "r", encoding="utf-8") as f:
            timing = json.load(f)
        status = "PASS" if timing.get("within_budget") else "FAIL"
        print(f"\nOnline timing: {timing.get('ranking_seconds_budgeted_portion'):.3f}s "
              f"(budget {timing.get('budget_seconds')}s) -> {status}")
        if not timing.get("within_budget"):
            failures.append("online ranking step exceeded the 10-second budget (see online_timing.json)")
    else:
        failures.append("online_timing.json not found — rank_online.py may not have run")

    print("=" * 70)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} issue(s)):")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)
    else:
        print("ALL STAGE 4 VERIFICATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
