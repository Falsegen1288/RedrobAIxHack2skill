import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

import json
import time
import pandas as pd
import config


def main():
    start = time.time()
    print("=" * 70)
    print("STAGE 7 -- FINAL TOP-100 SELECTION AND SUBMISSION ASSEMBLY")
    print("=" * 70)

    if not config.STAGE6_REASONED_CSV.exists():
        print(f"FAIL: {config.STAGE6_REASONED_CSV} not found. Run stage6/run_stage6.py first.")
        sys.exit(1)

    reasoned = pd.read_csv(config.STAGE6_REASONED_CSV)
    print(f"Loaded {len(reasoned)} reasoned candidates.")

    reasoned = reasoned.sort_values(
        by=["COMPOSITE_SCORE", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)

    top = reasoned.head(config.TOP_N_FINAL).copy()
    top["rank"] = range(1, len(top) + 1)

    if len(top) != config.TOP_N_FINAL:
        print(f"FAIL: expected {config.TOP_N_FINAL} rows after selection, got {len(top)}.")
        sys.exit(1)

    submission = top[["candidate_id", "rank", "COMPOSITE_SCORE", "reasoning"]].rename(
        columns={"COMPOSITE_SCORE": "score"}
    )
    submission.to_csv(config.SUBMISSION_CSV, index=False)
    print(f"Saved {config.SUBMISSION_CSV} ({len(submission)} rows)")

    profiles_by_id = {}
    with open(config.STAGE4_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                profiles_by_id[obj["candidate_id"]] = obj

    with open(config.STAGE7_CLEAN_JSONL, "w", encoding="utf-8") as f:
        for _, row in top.iterrows():
            cid = row["candidate_id"]
            profile = profiles_by_id.get(cid)
            if profile is None:
                print(f"FAIL: candidate_id {cid} not found in stage4_clean.jsonl.")
                sys.exit(1)
            f.write(json.dumps(profile) + "\n")
    print(f"Saved {config.STAGE7_CLEAN_JSONL} ({len(top)} profiles, rank 1 first)")

    elapsed = time.time() - start
    print(f"Total Stage 7 build time: {elapsed:.2f}s (budget: well under 5 minutes / 300s)")
    if elapsed >= 300:
        print("WARNING: Stage 7 build exceeded 5 minutes -- investigate, should never happen at this scale.")

    print("=" * 70)
    print("STAGE 7 SUBMISSION ASSEMBLY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
