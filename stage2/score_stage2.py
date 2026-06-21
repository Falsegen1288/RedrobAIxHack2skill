import os, sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Set working directory to project root and add stage2 and root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_PROJECT_ROOT))

import signals

print("Loading stage1/candidates_eda_enriched.csv...")
df = pd.read_csv("stage1/candidates_eda_enriched.csv")
print(f"Loaded {len(df):,} candidates.")

# List of signal functions from signals module (S01 to S35)
signal_funcs = [
    signals.S01_skill_duration_exceeds_career,
    signals.S02_total_skill_years_implausible,
    signals.S03_yoe_exceeds_graduation_gap,
    signals.S04_graduation_year_impossible,
    signals.S05_salary_range_inverted,
    signals.S06_signup_vs_activity_contradiction,
    signals.S07_assessment_vs_proficiency_mismatch,
    signals.S08_assessment_score_vs_claim_ratio,
    signals.S09_expert_skill_implausibility,
    signals.S10_ai_skills_absent_from_work_descriptions,
    signals.S11_skill_count_inflation,
    signals.S12_endorsement_to_advanced_skill_inconsistency,
    signals.S13_tier4_with_weak_compensating_signals,
    signals.S14_tier3_missing_portfolio_signals,
    signals.S15_cgpa_vs_tier_impossibility,
    signals.S16_non_circuital_branch_with_ai_expert_claims,
    signals.S17_it_service_only_with_ai_claims,
    signals.S18_career_description_vs_title_mismatch,
    signals.S19_job_hopper_extreme,
    signals.S20_single_company_entire_career_with_many_skills,
    signals.S21_career_months_vs_yoe_discrepancy,
    signals.S22_open_to_work_but_long_inactive,
    signals.S23_verification_failure_combo,
    signals.S24_profile_completeness_vs_skill_count,
    signals.S25_response_rate_vs_open_to_work_contradiction,
    signals.S26_connection_count_vs_experience_mismatch,
    signals.S27_salary_vs_experience_mismatch,
    signals.S28_notice_period_vs_current_job_duration,
    signals.S29_saved_by_recruiters_vs_profile_views_ratio,
    signals.S30_multi_signal_compound_red_flag,
    signals.S31_fictional_company_presence,
    signals.S32_overlapping_jobs_impossibility,
    signals.S33_future_job_dates,
    signals.S34_zero_tenure_with_high_skills,
    signals.S35_profile_views_mismatch
]

# We will apply signal calculations row-by-row
print("Calculating individual signals S01-S35...")

# Initialize columns in dataframe
for idx in range(1, 36):
    col_name = f"S{idx:02d}"
    df[col_name] = 0.0

# Populate row-by-row
rows_dict = df.to_dict(orient="records")
scored_rows = []

# Weights and families mapping
family_weights = {
    'A': 0.30,  # Temporal Impossibility (S01-S06, S33)
    'B': 0.25,  # Skill Fabrication (S07-S12)
    'C': 0.15,  # Education Integrity (S13-S16)
    'D': 0.15,  # Career Consistency (S17-S21, S31, S32, S34)
    'E': 0.10,  # Platform Integrity (S22-S26, S35)
    'F': 0.05   # Cross-Field Coherence (S27-S30)
}

for row in tqdm(rows_dict, desc="Scoring candidates"):
    # 1. Compute 35 individual signal scores
    sig_scores = {}
    for idx, func in enumerate(signal_funcs, 1):
        col_name = f"S{idx:02d}"
        score = func(row)
        row[col_name] = score
        sig_scores[col_name] = score
    
    # 2. Compute Family scores
    family_A = max(max(sig_scores[f"S{i:02d}"] for i in range(1, 7)), sig_scores["S33"])
    family_B = max(sig_scores[f"S{i:02d}"] for i in range(7, 13))
    family_C = max(sig_scores[f"S{i:02d}"] for i in range(13, 17))
    family_D = max(max(sig_scores[f"S{i:02d}"] for i in range(17, 22)), sig_scores["S31"], sig_scores["S32"], sig_scores["S34"])
    family_E = max(max(sig_scores[f"S{i:02d}"] for i in range(22, 27)), sig_scores["S35"])
    family_F = max(sig_scores[f"S{i:02d}"] for i in range(27, 31))
    
    # Weighted average of family scores
    weighted_sum = (
        family_weights['A'] * family_A +
        family_weights['B'] * family_B +
        family_weights['C'] * family_C +
        family_weights['D'] * family_D +
        family_weights['E'] * family_E +
        family_weights['F'] * family_F
    )
    
    # Base score is scaled weighted sum
    score = weighted_sum * 1.2
    
    # Apply hard logical overrides and compound rules
    if sig_scores["S06"] == 1.0:  # Signup vs activity contradiction
        score = max(score, 0.75)
    if sig_scores["S03"] == 1.0 and sig_scores["S30"] >= 0.40:  # YOE gap + co-occurring soft flags
        score = max(score, 0.70)
    if sig_scores["S04"] == 1.0:  # Graduation year in the future
        score = max(score, 0.90)
    if sig_scores["S15"] == 0.80:  # CGPA outside bounds [6.5, 9.5]
        score = max(score, 0.80)
    if sig_scores["S32"] == 0.85:  # Overlapping jobs > 12 months
        score = max(score, 0.85)
    if sig_scores["S33"] == 1.0:  # Future job date
        score = max(score, 0.90)
    
    # Clamp score
    composite_score = float(max(0.0, min(1.0, score)))
    row["HONEYPOT_SCORE"] = round(composite_score, 4)
    
    # 3. Zone definition: Fully automated, no DILEMMA.
    # If score >= 0.35, discard. Otherwise, clean.
    if composite_score >= 0.35:
        row["HONEYPOT_ZONE"] = "DISCARD"
    else:
        row["HONEYPOT_ZONE"] = "CLEAN"
        
    # 4. Top reasons (top 3 triggered signal names, sorted descending by score)
    triggered = []
    for col_name, score_val in sig_scores.items():
        if score_val > 0.0:
            triggered.append((col_name, score_val))
            
    # Sort by score descending, then by name ascending
    triggered.sort(key=lambda x: (-x[1], x[0]))
    top_reasons = [item[0] for item in triggered[:3]]
    row["HONEYPOT_TOP_REASONS"] = "|".join(top_reasons)
    
    scored_rows.append(row)

# Re-create DataFrame
print("Saving results...")
df_scored = pd.DataFrame(scored_rows)

# Print distribution stats
print("\n" + "="*50)
print("STAGE 2 AUTOMATED SCORING SUMMARY")
print("="*50)
zone_counts = df_scored["HONEYPOT_ZONE"].value_counts()
print(f"Total candidates processed : {len(df_scored):,}")
for zone in ["CLEAN", "DISCARD"]:
    count = zone_counts.get(zone, 0)
    pct = count / len(df_scored) * 100
    print(f"  {zone:<10s} : {count:>8,}  ({pct:.2f}%)")

print("Saving to stage2/candidates_stage2_scored.csv...")
df_scored.to_csv("stage2/candidates_stage2_scored.csv", index=False)
print("Done!")
