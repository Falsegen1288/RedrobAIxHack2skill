import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

import json
import pandas as pd
import config
from reasoning_engine import generate_reasoning


def build_reasoning_row(profile, scored_row):
    """Merges raw signals (source of truth: the JSON profile) with derived/
    scored signals (source of truth: stage5_scored.csv) into one plain dict
    for the reasoning engine. See design decision 1 in the prompt this was
    generated from for why this split exists."""
    sig = profile.get("redrob_signals", {}) or {}
    salary_range = sig.get("expected_salary_range_inr_lpa") or {}
    row = {
        "notice_period_days": sig.get("notice_period_days"),
        "recruiter_response_rate": sig.get("recruiter_response_rate"),
        "preferred_work_mode": sig.get("preferred_work_mode"),
        "willing_to_relocate": sig.get("willing_to_relocate"),
        "open_to_work_flag": sig.get("open_to_work_flag"),
        "github_activity_score": sig.get("github_activity_score"),
        "interview_completion_rate": sig.get("interview_completion_rate"),
        "expected_min_salary_lpa": salary_range.get("min"),
    }
    for col in ["days_inactive", "recruiter_interest_score", "salary_score",
                "verification_score", "completeness_score", "assessment_score",
                "FAMILY_A_SCORE", "FAMILY_B_SCORE", "FAMILY_C_SCORE", "FAMILY_D_SCORE"]:
        row[col] = scored_row.get(col)
    return row


def main():
    print("=" * 70)
    print("STAGE 6 -- RULE-BASED REASONING GENERATION")
    print("=" * 70)

    if not config.STAGE5_SCORED_CSV.exists():
        print(f"FAIL: {config.STAGE5_SCORED_CSV} not found. Run stage5/behavioral_scorer.py first.")
        sys.exit(1)
    if not config.STAGE4_CLEAN_JSONL.exists():
        print(f"FAIL: {config.STAGE4_CLEAN_JSONL} not found.")
        sys.exit(1)

    scored = pd.read_csv(config.STAGE5_SCORED_CSV)
    print(f"Loaded {len(scored)} scored candidates from {config.STAGE5_SCORED_CSV}")

    profiles_by_id = {}
    with open(config.STAGE4_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                profiles_by_id[obj["candidate_id"]] = obj

    scored_ids = set(scored["candidate_id"])
    jsonl_ids = set(profiles_by_id.keys())
    if scored_ids != jsonl_ids:
        only_scored = scored_ids - jsonl_ids
        only_jsonl = jsonl_ids - scored_ids
        print(f"FAIL: candidate_id mismatch between stage5_scored.csv and stage4_clean.jsonl "
              f"({len(only_scored)} only in scored csv, {len(only_jsonl)} only in jsonl).")
        sys.exit(1)
    print(f"OK: all {len(scored_ids)} candidate_ids match between inputs.")

    reasoning_texts = []
    for _, scored_row in scored.iterrows():
        cid = scored_row["candidate_id"]
        profile = profiles_by_id[cid]
        combined_row = build_reasoning_row(profile, scored_row)
        reasoning_texts.append(generate_reasoning(profile, combined_row))

    scored["reasoning"] = reasoning_texts
    scored.to_csv(config.STAGE6_REASONED_CSV, index=False)

    print(f"Generated reasoning for {len(scored)} candidates.")
    print(f"Saved -> {config.STAGE6_REASONED_CSV}")

    n_unique = scored["reasoning"].nunique()
    print(f"Reasoning uniqueness: {n_unique} / {len(scored)} distinct strings.")

    print("\nSample reasoning (first 5 rows, candidate_id order -- NOT rank-sorted, "
          "ranking happens in Stage 7):")
    for _, row in scored.head(5).iterrows():
        print(f"  {row['candidate_id']}  (COMPOSITE_SCORE={row['COMPOSITE_SCORE']:.4f})")
        print(f"    {row['reasoning']}")

    print("=" * 70)
    print("STAGE 6 REASONING GENERATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
