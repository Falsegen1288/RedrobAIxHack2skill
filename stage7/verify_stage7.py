import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

import json
import pandas as pd
import config

EXPECTED_COLUMNS = ["candidate_id", "rank", "score", "reasoning"]
BANNED_SUBSTRINGS = ["None", "nan", "{", "}", "NaN"]


def main():
    print("=" * 70)
    print("STAGE 7 -- FINAL VERIFICATION")
    print("=" * 70)

    failures = []

    df = pd.read_csv(config.SUBMISSION_CSV)
    print(f"submission.csv: {len(df)} rows, columns: {list(df.columns)}")

    if list(df.columns) != EXPECTED_COLUMNS:
        failures.append(f"expected columns exactly {EXPECTED_COLUMNS}, got {list(df.columns)}")

    if len(df) != config.TOP_N_FINAL:
        failures.append(f"expected exactly {config.TOP_N_FINAL} rows, got {len(df)}")

    if df["candidate_id"].duplicated().any():
        failures.append("duplicate candidate_id values found in submission.csv")

    if list(df["rank"]) != list(range(1, len(df) + 1)):
        failures.append("rank column is not a clean 1..N sequence")

    scores = df["score"].to_numpy()
    if not all(scores[i] >= scores[i + 1] - 1e-9 for i in range(len(scores) - 1)):
        failures.append("score column is not monotonically non-increasing")
    else:
        print("OK: score is monotonically non-increasing.")

    if df["reasoning"].isna().any() or (df["reasoning"].astype(str).str.strip() == "").any():
        failures.append("found empty or missing reasoning text for at least one row")

    bad_rows = df[df["reasoning"].apply(lambda t: any(b in str(t) for b in BANNED_SUBSTRINGS))]
    if len(bad_rows) > 0:
        failures.append(f"found {len(bad_rows)} reasoning strings containing template-leftover "
                         f"artifacts (e.g. 'None', 'nan', stray braces) -- likely a formatting bug")

    n_unique = df["reasoning"].nunique()
    print(f"Reasoning text uniqueness: {n_unique} / {len(df)} distinct strings.")
    if n_unique < len(df) * 0.9:
        print(f"WARNING: uniqueness is below 90% -- review template variety in stage6/reasoning_engine.py.")

    lengths = df["reasoning"].str.len()
    print(f"Reasoning length (chars): min={lengths.min()} max={lengths.max()} "
          f"mean={lengths.mean():.0f} median={lengths.median():.0f}")

    jsonl_ids = set()
    with open(config.STAGE4_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jsonl_ids.add(json.loads(line)["candidate_id"])
    not_in_pool = set(df["candidate_id"]) - jsonl_ids
    if not_in_pool:
        failures.append(f"{len(not_in_pool)} submission candidate_ids are not in the "
                         f"stage4_clean.jsonl pool of 500 -- this should be impossible")
    else:
        print("OK: all 100 submitted candidate_ids are within the Stage 4 pool of 500.")

    stage7_ids = []
    with open(config.STAGE7_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                stage7_ids.append(json.loads(line)["candidate_id"])
    if set(stage7_ids) != set(df["candidate_id"]):
        failures.append("stage7_clean.jsonl candidate_id set does not match submission.csv")
    elif len(stage7_ids) != len(df):
        failures.append(f"stage7_clean.jsonl has {len(stage7_ids)} profiles, expected {len(df)}")
    else:
        print("OK: stage7_clean.jsonl matches submission.csv exactly (same 100 candidates).")

    print("\nSpot check -- first 15 reasoning texts:")
    for _, row in df.head(15).iterrows():
        print(f"  rank={row['rank']:>3}  score={row['score']:.4f}  {row['candidate_id']}")
        print(f"    {row['reasoning']}")

    print("\nSpot check -- last 10 reasoning texts (lowest-ranked of the top 100):")
    for _, row in df.tail(10).iterrows():
        print(f"  rank={row['rank']:>3}  score={row['score']:.4f}  {row['candidate_id']}")
        print(f"    {row['reasoning']}")

    print("=" * 70)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} issue(s)):")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)
    else:
        print("ALL STAGE 7 VERIFICATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
