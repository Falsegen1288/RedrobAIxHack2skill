import os, sys
from pathlib import Path

# Set working directory to project root and add stage2 and root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_PROJECT_ROOT))

import orjson
import json
import csv
from tqdm import tqdm
from data_loader import load_all_to_memory, load_sample
from honeypot_rules import evaluate_candidate

def run_scan(
    input_path: str = "stage1/stage1_clean.jsonl",
    output_path: str = "stage2/honeypot_scan_results.json",
    csv_path: str = "stage2/honeypot_flagged.csv",
    use_sample: bool = False,
) -> dict:
    """
    Run the full honeypot scan across all candidates.
    
    Outputs:
      1. stage2/honeypot_scan_results.json — full results for all candidates
      2. stage2/honeypot_flagged.csv       — only flagged candidates (for HITL review)
    
    Returns summary statistics dict.
    """
    if use_sample:
        print("Running on sample_candidates.json (50 candidates)...")
        candidates = load_sample("sample_candidates.json")
    else:
        print(f"Running on dataset: {input_path}")
        candidates = load_all_to_memory(input_path)
    
    results = []
    stats = {
        "total": 0,
        "auto_discard": 0,
        "needs_review": 0,
        "clean": 0,
        "rule_trigger_counts": {}
    }
    
    print(f"\nScanning {len(candidates):,} candidates for honeypot signals...")
    
    for candidate in tqdm(candidates, desc="Honeypot scan"):
        result = evaluate_candidate(candidate)
        results.append(result)
        stats["total"] += 1
        
        if result["review_flag"] == "AUTO_DISCARD":
            stats["auto_discard"] += 1
        elif result["review_flag"] == "NEEDS_HUMAN_REVIEW":
            stats["needs_review"] += 1
        else:
            stats["clean"] += 1
        
        for rule_result in result["triggered_rules"]:
            rid = rule_result["rule_id"]
            stats["rule_trigger_counts"][rid] = stats["rule_trigger_counts"].get(rid, 0) + 1
    
    # Save full JSON results
    print(f"\nSaving full results to {output_path}...")
    with open(output_path, "wb") as f:
        f.write(orjson.dumps(results, option=orjson.OPT_INDENT_2))
    
    # Save CSV for HITL review (only flagged candidates)
    flagged = [r for r in results if r["review_flag"] != "CLEAN"]
    print(f"Saving {len(flagged):,} flagged candidates to {csv_path}...")
    
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "candidate_id", "name", "review_flag", "composite_score",
            "triggered_rule_ids", "triggered_rule_details"
        ])
        writer.writeheader()
        for r in sorted(flagged, key=lambda x: -x["composite_score"]):
            writer.writerow({
                "candidate_id": r["candidate_id"],
                "name": r["name"],
                "review_flag": r["review_flag"],
                "composite_score": r["composite_score"],
                "triggered_rule_ids": "|".join(t["rule_id"] for t in r["triggered_rules"]),
                "triggered_rule_details": " | ".join(t["detail"][:100] for t in r["triggered_rules"]),
            })
    
    # Print summary
    print("\n" + "="*50)
    print("HONEYPOT SCAN COMPLETE")
    print("="*50)
    print(f"Total candidates scanned : {stats['total']:>8,}")
    print(f"AUTO_DISCARD (honeypots) : {stats['auto_discard']:>8,}  ({stats['auto_discard']/stats['total']*100:.1f}%)")
    print(f"NEEDS_HUMAN_REVIEW       : {stats['needs_review']:>8,}  ({stats['needs_review']/stats['total']*100:.1f}%)")
    print(f"CLEAN                    : {stats['clean']:>8,}  ({stats['clean']/stats['total']*100:.1f}%)")
    print("\nRule trigger counts:")
    for rule_id, count in sorted(stats["rule_trigger_counts"].items(), key=lambda x: -x[1]):
        print(f"  {rule_id:40s}: {count:>6,}")
    
    return stats


if __name__ == "__main__":
    import sys
    use_sample = "--sample" in sys.argv
    input_file = "stage1/stage1_clean.jsonl" if Path("stage1/stage1_clean.jsonl").exists() else "candidates.jsonl"
    
    stats = run_scan(input_path=input_file, use_sample=use_sample)
    
    # Save stats
    with open("stage2/honeypot_scan_stats.json", "wb") as f:
        f.write(orjson.dumps(stats, option=orjson.OPT_INDENT_2))
    print("\nStats saved to stage2/honeypot_scan_stats.json")
