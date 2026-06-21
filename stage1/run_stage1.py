"""
Stage 1 Master Runner — Data Ingestion, Validation, and Profiling.
Run with:
  python run_stage1.py --sample      # Fast dev run on 50 candidates
  python run_stage1.py               # Full run on 100k candidates

Outputs:
  stage1_profile.json        — Complete field profiling data
  stage1_validation.json     — Schema validation results
  stage1_summary.yaml        — Human-readable summary for decision making
  stage1_clean.jsonl         — Candidates with only structurally valid records
  stage1_malformed.jsonl     — Candidates that failed JSON parse or schema
"""

import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)

import sys
import time
import orjson
import yaml
import json
import psutil
import os
from pathlib import Path
from tqdm import tqdm

from schema_validator import load_schema, validate_all, print_validation_report
from field_profiler import profile_all, safe_float, safe_int


CURRENT_YEAR = 2025


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def load_candidates(path: str, use_sample: bool = False):
    """
    Load all candidates from JSONL or sample JSON.
    Returns list of candidate dicts and list of parse error records.
    """
    candidates = []
    parse_errors = []

    if use_sample:
        print(f"Loading sample from samples/sample_candidates.json...")
        with open("../samples/sample_candidates.json", "rb") as f:
            candidates = orjson.loads(f.read())
        print(f"Loaded {len(candidates)} sample candidates.")
        return candidates, parse_errors

    print(f"Loading full dataset from {path}...")
    with open(path, "rb") as f:
        for line_num, line in enumerate(tqdm(f, desc="Parsing JSONL"), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                candidates.append(orjson.loads(line))
            except Exception as e:
                parse_errors.append({
                    "line_number": line_num,
                    "error": str(e),
                    "raw_preview": line[:200].decode("utf-8", errors="replace"),
                })

    print(f"Loaded {len(candidates):,} candidates. Parse errors: {len(parse_errors)}.")
    return candidates, parse_errors


def run_stage1(
    jsonl_path: str = "../candidates.jsonl",
    use_sample: bool = False,
):
    stage_start = time.perf_counter()
    baseline_ram = get_rss_mb()

    print("\n" + "="*60)
    print("STAGE 1 — DATA INGESTION, VALIDATION & PROFILING")
    print("="*60)

    # ── STEP A: Load candidates ───────────────────────────────────────────────
    t0 = time.perf_counter()
    candidates, parse_errors = load_candidates(jsonl_path, use_sample=use_sample)
    load_time = time.perf_counter() - t0
    ram_after_load = get_rss_mb() - baseline_ram
    print(f"Load time: {load_time:.2f}s | RAM delta: {ram_after_load:.0f}MB")

    # ── STEP B: Schema validation ─────────────────────────────────────────────
    print("\nRunning schema validation...")
    t0 = time.perf_counter()
    schema, validator = load_schema("candidate_schema.json")
    validation_stats = validate_all(candidates, validator)
    validation_time = time.perf_counter() - t0
    print_validation_report(validation_stats)
    print(f"Validation time: {validation_time:.2f}s")

    # ── STEP C: Field profiling ───────────────────────────────────────────────
    print("\nRunning field profiling...")
    t0 = time.perf_counter()
    profile = profile_all(candidates)
    profile_time = time.perf_counter() - t0
    print(f"Profiling time: {profile_time:.2f}s")

    # ── STEP D: Separate clean vs malformed candidates ────────────────────────
    print("\nSeparating clean vs malformed candidates...")
    clean_candidates = []
    malformed_candidates = []

    for candidate in tqdm(candidates, desc="Filtering by schema validity"):
        errors = []
        for error in validator.iter_errors(candidate):
            path = " -> ".join(str(p) for p in error.absolute_path) or "root"
            errors.append(f"[{path}] {error.message}")
        
        if not errors:
            clean_candidates.append(candidate)
        else:
            malformed_candidates.append({
                "candidate": candidate,
                "schema_errors": errors[:3],
            })

    print(f"  Clean candidates    : {len(clean_candidates):,}")
    print(f"  Malformed candidates: {len(malformed_candidates):,}")

    # ── STEP E: Save all outputs ──────────────────────────────────────────────
    print("\nSaving outputs...")

    # 1. Full profile JSON
    with open("stage1_profile.json", "wb") as f:
        f.write(orjson.dumps(profile, option=orjson.OPT_INDENT_2))
    print("  Saved stage1_profile.json")

    # 2. Validation results JSON
    val_output = {
        "parse_errors": parse_errors,
        "schema_validation": {
            k: v for k, v in validation_stats.items()
            if k != "invalid_candidates"  # Exclude verbose list from main file
        },
        "invalid_candidate_examples": validation_stats["invalid_candidates"][:50],
    }
    with open("stage1_validation.json", "wb") as f:
        f.write(orjson.dumps(val_output, option=orjson.OPT_INDENT_2))
    print("  Saved stage1_validation.json")

    # 3. Clean candidates JSONL (input to Stage 2)
    with open("stage1_clean.jsonl", "wb") as f:
        for c in clean_candidates:
            f.write(orjson.dumps(c) + b"\n")
    print("  Saved stage1_clean.jsonl")

    # 4. Malformed candidates JSONL (for inspection)
    with open("stage1_malformed.jsonl", "wb") as f:
        for entry in malformed_candidates:
            f.write(orjson.dumps(entry) + b"\n")
    print("  Saved stage1_malformed.jsonl")

    # ── STEP F: Build human-readable summary YAML ─────────────────────────────
    total_time = time.perf_counter() - stage_start
    peak_ram = get_rss_mb() - baseline_ram

    sp = profile["scalar_field_profiles"]
    
    summary = {
        "stage": 1,
        "status": "COMPLETE",
        "timing": {
            "total_seconds": round(total_time, 2),
            "load_seconds": round(load_time, 2),
            "validation_seconds": round(validation_time, 2),
            "profiling_seconds": round(profile_time, 2),
        },
        "memory": {
            "peak_ram_delta_mb": round(peak_ram, 1),
        },
        "dataset": {
            "total_candidates": len(candidates),
            "clean_candidates": len(clean_candidates),
            "malformed_candidates": len(malformed_candidates),
            "parse_errors": len(parse_errors),
            "schema_error_rate_pct": round(validation_stats["error_rate"] * 100, 2),
        },
        "key_field_null_rates": {
            field: round(sp[field]["null_rate"] * 100, 1)
            for field in sp
        },
        "years_of_experience": {
            "min": sp["years_of_experience"].get("min"),
            "max": sp["years_of_experience"].get("max"),
            "mean": sp["years_of_experience"].get("mean"),
            "median": sp["years_of_experience"].get("median"),
            "zero_count": sp["years_of_experience"].get("zeros"),
        },
        "graduation_year": {
            "min": sp["graduation_year"].get("min"),
            "max": sp["graduation_year"].get("max"),
            "mean": sp["graduation_year"].get("mean"),
        },
        "skills_summary": {
            "candidates_missing_skills_pct": round(
                profile["skills_profile"]["missing_skills_rate"] * 100, 1
            ),
            "avg_skills_per_candidate": profile["skills_profile"]["skills_per_candidate"]["mean"],
            "max_skills_per_candidate": profile["skills_profile"]["skills_per_candidate"]["max"],
            "proficiency_distribution": profile["skills_profile"]["proficiency_distribution"],
            "top_10_skills": [
                s["skill"] for s in profile["skills_profile"]["top_30_skill_names"][:10]
            ],
        },
        "work_experience_summary": {
            "candidates_missing_work_exp_pct": round(
                profile["work_experience_profile"]["missing_work_experience_rate"] * 100, 1
            ),
            "avg_jobs_per_candidate": profile["work_experience_profile"]["jobs_per_candidate"]["mean"],
            "max_jobs_per_candidate": profile["work_experience_profile"]["jobs_per_candidate"]["max"],
            "company_type_distribution": profile["work_experience_profile"]["company_type_distribution"],
            "top_10_titles": [
                t["title"] for t in profile["work_experience_profile"]["top_30_job_titles"][:10]
            ],
            "top_10_companies": [
                c["company"] for c in profile["work_experience_profile"]["top_20_companies"][:10]
            ],
        },
        "behavioral_signals_summary": {
            "candidates_missing_signals_pct": round(
                profile["signals_profile"]["missing_signals_rate"] * 100, 1
            ),
            "signal_null_rates": {
                field: round(prof["null_rate"] * 100, 1)
                for field, prof in profile["signals_profile"]["per_signal_profiles"].items()
                if not field.startswith("__unexpected__")
            },
        },
        "cross_field_consistency": {
            "yoe_exceeds_graduation_year_count": profile["cross_field_checks"]["yoe_exceeds_graduation_year_count"],
            "yoe_exceeds_graduation_year_rate_pct": round(
                profile["cross_field_checks"]["yoe_exceeds_graduation_year_rate"] * 100, 2
            ),
            "note": "These are early honeypot signal candidates — Stage 2 will investigate.",
        },
        "next_stage_input": "stage1_clean.jsonl",
        "decisions_required": [],
    }

    # Flag any concerning findings that need human attention
    if summary["dataset"]["schema_error_rate_pct"] > 5.0:
        summary["decisions_required"].append(
            f"HIGH SCHEMA ERROR RATE ({summary['dataset']['schema_error_rate_pct']}%) — "
            f"Review stage1_malformed.jsonl before proceeding. "
            f"Decide: include malformed candidates with best-effort parsing, or exclude entirely?"
        )

    if summary["key_field_null_rates"].get("years_of_experience", 0) > 20:
        summary["decisions_required"].append(
            f"HIGH NULL RATE for years_of_experience "
            f"({summary['key_field_null_rates']['years_of_experience']}%) — "
            f"Decide: impute missing YOE from work_experience tenure sum, or treat as unknown?"
        )

    if summary["key_field_null_rates"].get("graduation_year", 0) > 30:
        summary["decisions_required"].append(
            f"HIGH NULL RATE for graduation_year "
            f"({summary['key_field_null_rates']['graduation_year']}%) — "
            f"Honeypot rules R04 and R02 cannot run on these candidates. "
            f"Decide: skip those rules for null-grad candidates, or treat null as disqualifying?"
        )

    if summary["cross_field_consistency"]["yoe_exceeds_graduation_year_rate_pct"] > 1.0:
        summary["decisions_required"].append(
            f"FOUND {summary['cross_field_consistency']['yoe_exceeds_graduation_year_count']} candidates "
            f"where YOE exceeds time since graduation — early honeypot signal. Stage 2 will investigate."
        )

    with open("stage1_summary.yaml", "w") as f:
        yaml.dump(summary, f, default_flow_style=False, sort_keys=False)
    print("  Saved stage1_summary.yaml")

    # ── STEP G: Print final summary ───────────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 1 COMPLETE")
    print("="*60)
    print(f"Total time      : {total_time:.2f}s (budget: 60s)")
    print(f"Peak RAM delta  : {peak_ram:.0f}MB")
    print(f"Clean output    : stage1_clean.jsonl ({len(clean_candidates):,} candidates)")
    print(f"Summary report  : stage1_summary.yaml")

    if summary["decisions_required"]:
        print(f"\n[WARNING] {len(summary['decisions_required'])} DECISIONS REQUIRED FROM YOU:")
        for i, decision in enumerate(summary["decisions_required"], 1):
            print(f"  [{i}] {decision}")
    else:
        print("\n[SUCCESS] No blocking decisions required. Proceed to Stage 2.")

    return summary


if __name__ == "__main__":
    use_sample = "--sample" in sys.argv
    summary = run_stage1(use_sample=use_sample)
