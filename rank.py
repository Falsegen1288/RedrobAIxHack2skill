#!/usr/bin/env python3
"""
Intelligent Candidate Discovery & Ranking Pipeline
Redrob AI — Senior AI Engineer Hackathon Entry Point

This script serves as the unified entry point for the ranking pipeline.
It supports two execution modes:
1. Fast Path (Default): Loads the pre-computed reasoned candidates from Stage 6,
   performs final top-100 selection, sorting, and tie-breaking, and writes the
   submission CSV. Completes in < 1 second.
2. Full Path (--full): Re-runs all 7 pipeline stages from scratch via subprocess calls.
   Requires candidates.jsonl to be present and takes ~3-5 minutes on CPU.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv --full
"""

import os
import sys
import argparse
import shutil
import subprocess
import pandas as pd
from pathlib import Path

# Ensure UTF-8 output encoding for Windows environment
if sys.platform.startswith("win"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")


def run_stage(name, script_path, project_root):
    """Run a single pipeline stage script via subprocess."""
    print(f"\n{'='*70}")
    print(f"  Running {name}...")
    print(f"{'='*70}")
    
    # Use the same python executable running this script
    cmd = [sys.executable, str(script_path)]
    
    result = subprocess.run(
        cmd,
        cwd=project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    
    # Print the output summary (last few lines of stdout)
    if result.stdout:
        lines = result.stdout.strip().split('\n')
        print("  Stdout output:")
        for line in lines[-8:]:
            print(f"    {line}")
            
    if result.returncode != 0:
        print(f"\n❌ ERROR: {name} failed with exit code {result.returncode}")
        if result.stderr:
            print("  Stderr output:")
            print(result.stderr[-2000:])
        sys.exit(1)
        
    print(f"✅ {name} completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Redrob AI hackathon candidate ranking pipeline entry point."
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates.jsonl input file"
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Path to save the final submission.csv"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Force a full pipeline run from scratch"
    )
    
    args = parser.parse_args()
    
    # Determine directory of this script (project root)
    project_root = Path(__file__).resolve().parent
    
    # Check if the candidates file exists
    candidates_path = Path(args.candidates).resolve()
    if not candidates_path.exists():
        print(f"❌ ERROR: Candidate input file not found at: {candidates_path}")
        sys.exit(1)
        
    # Output path
    output_path = Path(args.out).resolve()
    
    # Check for Fast Path vs Full Path
    stage6_csv = project_root / "stage6" / "stage6_reasoned.csv"
    
    if args.full or not stage6_csv.exists():
        if not args.full:
            print("ℹ️ Pre-computed Stage 6 artifacts not found. Initiating full pipeline run.")
        else:
            print("🔄 Running full 7-stage pipeline from scratch as requested.")
            
        # Copy input candidates to root as candidates.jsonl if located elsewhere
        root_candidates = project_root / "candidates.jsonl"
        if candidates_path != root_candidates:
            print(f"📋 Copying {candidates_path.name} to {root_candidates}...")
            shutil.copy2(candidates_path, root_candidates)
            
        # Define all stage scripts relative to project root
        stages = [
            ("Stage 1: Data Ingestion & Validation",  "stage1/run_stage1.py"),
            ("Stage 1b: CSV Export",                   "stage1/export_csv.py"),
            ("Stage 1c: Feature Enrichment",           "stage1/enrich_dataset.py"),
            ("Stage 2: Honeypot Scanning",             "stage2/run_honeypot_scan.py"),
            ("Stage 2b: Honeypot Scoring",             "stage2/score_stage2.py"),
            ("Stage 2c: Honeypot Decisions",           "stage2/apply_honeypot_decisions.py"),
            ("Stage 3: Qualification Scoring",         "stage3/stage3_scorer.py"),
            ("Stage 4a: Thread Calibration",           "stage4/calibrate_threads.py"),
            ("Stage 4b: Offline Embedding",            "stage4/embed_offline.py"),
            ("Stage 4c: Online Ranking",               "stage4/rank_online.py"),
            ("Stage 4d: Build Stage 4 Outputs",        "stage4/build_stage4_outputs.py"),
            ("Stage 5: Behavioral Compositing",        "stage5/behavioral_scorer.py"),
            ("Stage 6: Reasoning Generation",          "stage6/run_stage6.py"),
            ("Stage 7: Submission Assembly",            "stage7/build_submission.py"),
        ]
        
        # Execute each script in order
        for name, script in stages:
            script_full_path = project_root / script
            run_stage(name, script_full_path, project_root)
            
        # The output of Stage 7 is always written to project_root/submission.csv
        root_submission = project_root / "submission.csv"
        if root_submission.exists():
            print(f"📋 Copying final submission to output path: {output_path}")
            shutil.copy2(root_submission, output_path)
            print("🎉 Full pipeline execution complete!")
        else:
            print("❌ ERROR: submission.csv was not generated by Stage 7.")
            sys.exit(1)
            
    else:
        # Fast Path (load pre-computed Stage 6 reasoned candidates)
        print("⚡ Executing Fast Path using pre-computed Stage 6 artifacts...")
        
        try:
            df = pd.read_csv(stage6_csv)
        except Exception as e:
            print(f"❌ ERROR: Failed to load {stage6_csv}: {e}")
            sys.exit(1)
            
        print(f"Loaded {len(df)} candidates from Stage 6 artifacts.")
        
        # Sort and select top 100
        # Deterministic sorting: COMPOSITE_SCORE descending, candidate_id ascending (tie-breaker)
        df_sorted = df.sort_values(
            by=["COMPOSITE_SCORE", "candidate_id"],
            ascending=[False, True]
        ).reset_index(drop=True)
        
        top_100 = df_sorted.head(100).copy()
        top_100["rank"] = range(1, 101)
        
        # Format columns per submission spec
        submission = top_100[["candidate_id", "rank", "COMPOSITE_SCORE", "reasoning"]].rename(
            columns={"COMPOSITE_SCORE": "score"}
        )
        
        # Write to final destination
        try:
            # Ensure parent directories exist
            output_path.parent.mkdir(parents=True, exist_ok=True)
            submission.to_csv(output_path, index=False, encoding="utf-8")
            print(f"✅ Saved final top-100 candidates to: {output_path}")
        except Exception as e:
            print(f"❌ ERROR: Failed to write output file: {e}")
            sys.exit(1)
            
        # Summary statistics
        print(f"  Total Candidates Sorted: {len(df)}")
        print(f"  Top 1 Score: {submission.iloc[0]['score']:.4f} ({submission.iloc[0]['candidate_id']})")
        print(f"  Top 100 Score (cutoff): {submission.iloc[-1]['score']:.4f} ({submission.iloc[-1]['candidate_id']})")
        print("⚡ Fast Path execution complete!")


if __name__ == "__main__":
    main()
