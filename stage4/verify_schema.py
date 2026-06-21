import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import pandas as pd
import config

REQUIRED_CSV_COLUMNS = ["candidate_id", "HONEYPOT_ZONE", "QUALIFICATION_ZONE", "QUALIFICATION_SCORE"]
REQUIRED_JSON_TOP_KEYS = ["candidate_id", "profile", "career_history", "education", "skills"]


def main():
    print("=" * 70)
    print("STAGE 4 — SCHEMA VERIFICATION")
    print("=" * 70)

    if not config.STAGE3_CLEAN_JSONL.exists():
        print(f"FAIL: {config.STAGE3_CLEAN_JSONL} not found in project root.")
        sys.exit(1)
    if not config.STAGE3_SCORED_CSV.exists():
        print(f"FAIL: {config.STAGE3_SCORED_CSV} not found in project root.")
        sys.exit(1)

    # --- CSV column check ---
    df = pd.read_csv(config.STAGE3_SCORED_CSV, nrows=5)
    actual_columns = set(df.columns)
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in actual_columns]
    if missing:
        print(f"FAIL: candidates_stage3_scored.csv is missing required columns: {missing}")
        print(f"Actual columns found ({len(actual_columns)} total):")
        print(sorted(actual_columns))
        sys.exit(1)
    print(f"OK: candidates_stage3_scored.csv has all required columns: {REQUIRED_CSV_COLUMNS}")

    # --- full row count check ---
    full_df = pd.read_csv(config.STAGE3_SCORED_CSV)
    n_rows = len(full_df)
    if n_rows != 100_000:
        print(f"WARNING: expected 100,000 rows in candidates_stage3_scored.csv, found {n_rows}. Continuing anyway.")
    else:
        print(f"OK: candidates_stage3_scored.csv has 100,000 rows as expected.")

    n_qualified_in_csv = ((full_df["HONEYPOT_ZONE"] == "CLEAN") & (full_df["QUALIFICATION_ZONE"] == "QUALIFIED")).sum()
    print(f"INFO: rows with HONEYPOT_ZONE=='CLEAN' and QUALIFICATION_ZONE=='QUALIFIED' in the CSV: {n_qualified_in_csv}")

    # --- JSONL schema + count check ---
    n_lines = 0
    bad_lines = 0
    with open(config.STAGE3_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            missing_keys = [k for k in REQUIRED_JSON_TOP_KEYS if k not in obj]
            if missing_keys:
                print(f"FAIL: a record in stage3_clean.jsonl is missing keys: {missing_keys}")
                print(f"Actual top-level keys found: {sorted(obj.keys())}")
                sys.exit(1)

    if bad_lines:
        print(f"FAIL: {bad_lines} lines in stage3_clean.jsonl failed to parse as JSON.")
        sys.exit(1)

    print(f"OK: stage3_clean.jsonl has {n_lines} valid, well-formed records.")
    if n_lines != 2191:
        print(f"WARNING: expected exactly 2,191 records per the Stage 3 handoff, found {n_lines}. Continuing anyway — this is informational, not a hard failure.")

    if n_lines != n_qualified_in_csv:
        print(f"WARNING: stage3_clean.jsonl record count ({n_lines}) does not match the "
              f"count of CLEAN+QUALIFIED rows in the CSV ({n_qualified_in_csv}). "
              f"These should match exactly — investigate before proceeding if this gap is large.")

    print("=" * 70)
    print("SCHEMA VERIFICATION PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
