import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import pandas as pd
import config


def main():
    print("=" * 70)
    print("STAGE 4 — OUTPUT ASSEMBLY")
    print("=" * 70)

    if not config.RANKED_RESULTS_CSV.exists():
        print("FAIL: ranked_results.csv not found. Run stage4/rank_online.py first.")
        sys.exit(1)

    full_df = pd.read_csv(config.STAGE3_SCORED_CSV)
    n_total = len(full_df)
    print(f"Loaded candidates_stage3_scored.csv: {n_total} rows")

    ranked_df = pd.read_csv(config.RANKED_RESULTS_CSV)
    print(f"Loaded ranked_results.csv: {len(ranked_df)} ranked candidates")

    if len(ranked_df) < config.TOP_K:
        print(f"FAIL: ranked pool ({len(ranked_df)}) is smaller than TOP_K ({config.TOP_K}).")
        sys.exit(1)

    # --- consistency cross-check against Stage 2/3 zone columns ---
    n_qualified_in_csv = ((full_df["HONEYPOT_ZONE"] == "CLEAN") & (full_df["QUALIFICATION_ZONE"] == "QUALIFIED")).sum()
    if n_qualified_in_csv != len(ranked_df):
        print(f"WARNING: CLEAN+QUALIFIED row count in the CSV ({n_qualified_in_csv}) does not match "
              f"the ranked pool size ({len(ranked_df)}). Proceeding, but investigate this gap.")

    merged = full_df.merge(ranked_df, on="candidate_id", how="left")
    assert len(merged) == n_total, "merge must not change row count"

    def assign_zone(row):
        if pd.isna(row["semantic_rank"]):
            return "NOT_ELIGIBLE"
        return "RETRIEVED" if row["semantic_rank"] <= config.TOP_K else "UNRETRIEVED"

    merged["SEMANTIC_ZONE"] = merged.apply(assign_zone, axis=1)
    merged = merged.rename(columns={"semantic_score": "SEMANTIC_SCORE", "semantic_rank": "SEMANTIC_RANK"})

    lo = config.TOP_K - config.BOUNDARY_ZONE_WIDTH
    hi = config.TOP_K + config.BOUNDARY_ZONE_WIDTH
    merged["SEMANTIC_BOUNDARY_FLAG"] = merged["SEMANTIC_RANK"].apply(
        lambda r: bool(lo <= r <= hi) if pd.notna(r) else False
    )

    zone_counts = merged["SEMANTIC_ZONE"].value_counts()
    print("SEMANTIC_ZONE distribution:")
    print(zone_counts.to_string())

    n_retrieved = (merged["SEMANTIC_ZONE"] == "RETRIEVED").sum()
    if n_retrieved != config.TOP_K:
        print(f"FAIL: expected exactly {config.TOP_K} RETRIEVED rows, got {n_retrieved}.")
        sys.exit(1)

    merged.to_csv(config.STAGE4_SCORED_CSV, index=False)
    print(f"Saved {config.STAGE4_SCORED_CSV} ({len(merged)} rows, {len(merged.columns)} columns)")

    # --- build stage4_clean.jsonl: full original JSON for the top 500 ---
    retrieved_ids = set(merged.loc[merged["SEMANTIC_ZONE"] == "RETRIEVED", "candidate_id"])
    rank_lookup = dict(zip(merged["candidate_id"], merged["SEMANTIC_RANK"]))

    retrieved_profiles = []
    with open(config.STAGE3_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj.get("candidate_id")
            if cid in retrieved_ids:
                retrieved_profiles.append((rank_lookup[cid], obj))

    retrieved_profiles.sort(key=lambda pair: pair[0])  # rank 1 first

    if len(retrieved_profiles) != config.TOP_K:
        print(f"FAIL: expected exactly {config.TOP_K} profiles for stage4_clean.jsonl, "
              f"found {len(retrieved_profiles)}. Some RETRIEVED candidate_ids may be "
              f"missing from stage3_clean.jsonl — investigate before proceeding.")
        sys.exit(1)

    with open(config.STAGE4_CLEAN_JSONL, "w", encoding="utf-8") as f:
        for _, profile in retrieved_profiles:
            f.write(json.dumps(profile) + "\n")

    print(f"Saved {config.STAGE4_CLEAN_JSONL} ({len(retrieved_profiles)} profiles, rank 1 first)")
    print("=" * 70)
    print("STAGE 4 OUTPUT ASSEMBLY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
