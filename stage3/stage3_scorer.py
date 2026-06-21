"""
stage3_scorer.py
Candidate Qualification & Fit Scorer for Stage 3.
Processes CLEAN candidates from Stage 2, scores them against the JD,
applies hard disqualifiers and soft penalties, and exports clean pool.
"""

import os, sys
import pandas as pd
import numpy as np
import orjson
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set working directory to project root and add stage3 and root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_PROJECT_ROOT))

import qualification_signals
from qualification_signals import ALL_Q_SIGNALS, HARD_DISQUALIFIER_SIGNALS, n

# 1. Load stage2/candidates_stage2_scored.csv
print("Loading stage2/candidates_stage2_scored.csv...")
df_full = pd.read_csv('stage2/candidates_stage2_scored.csv')
print(f"Loaded {len(df_full):,} candidates from Stage 2.")

# Filter to CLEAN candidates only
df = df_full[df_full['HONEYPOT_ZONE'] == 'CLEAN'].copy()
df = df.reset_index(drop=True)
print(f"Stage 3 input: {len(df):,} CLEAN candidates for fit scoring.")

# Fix sentinel values
df['sig_github_activity_score'] = pd.to_numeric(
    df['sig_github_activity_score'], errors='coerce'
).replace(-1, np.nan)
df['sig_offer_acceptance_rate'] = pd.to_numeric(
    df['sig_offer_acceptance_rate'], errors='coerce'
).replace(-1, np.nan)

BOOL_COLS = [
    'skills_has_llm','skills_has_rag','skills_has_vector_db',
    'skills_has_python','skills_has_mlops','career_has_product_company',
    'career_has_service_company','career_has_startup','sig_open_to_work',
    'sig_willing_to_relocate','sig_verified_email','sig_verified_phone',
    'sig_linkedin_connected',
]
for col in BOOL_COLS:
    if col in df.columns:
        df[col] = df[col].map(
            {'TRUE':True,'FALSE':False,'True':True,'False':False,
             True:True,False:False}
        )

NUMERIC_COLS = [
    'profile_years_of_experience','career_avg_tenure_months',
    'career_total_months','career_it_service_company_count',
    'career_total_companies','job_hop_rate','sig_days_since_last_active',
    'sig_recruiter_response_rate','sig_salary_midpoint_inr_lpa',
    'sig_notice_period_days','sig_github_activity_score',
    'sig_skill_assessment_avg_score','cgpa_numeric',
    'sig_profile_completeness','sig_connection_count',
    'skills_total_count','skills_advanced_count','skills_expert_count',
    'career_current_duration_months','sig_interview_completion_rate',
    'sig_offer_acceptance_rate','sig_salary_min_inr_lpa',
    'sig_salary_max_inr_lpa',
]
for col in NUMERIC_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Initialize score columns in the subset
for qid, _, _, _ in ALL_Q_SIGNALS:
    df[qid] = 0.0
df['QUALIFICATION_SCORE'] = 0.0
df['QUALIFICATION_ZONE'] = "UNQUALIFIED"
df['QUALIFICATION_TOP_REASONS'] = ""

rows_dict = df.to_dict(orient="records")
scored_rows = []

print("\nCalculating 15 qualification signals Q01-Q15...")
for row in tqdm(rows_dict, desc="Scoring candidates"):
    sig_scores = {}
    is_disqualified = False
    disqualifiers = []
    
    # STEP 1 & 2: Run all 15 signals and check for hard disqualifier sentinels (-1.0)
    for qid, func, _, _ in ALL_Q_SIGNALS:
        score = func(row)
        row[qid] = score
        sig_scores[qid] = score
        if qid in HARD_DISQUALIFIER_SIGNALS and score == -1.0:
            is_disqualified = True
            disqualifiers.append(qid)
            
    if is_disqualified:
        row['QUALIFICATION_SCORE'] = 0.0
        row['QUALIFICATION_ZONE'] = "DISQUALIFIED"
        # Sort disqualifiers to make it deterministic
        disqualifiers.sort()
        row['QUALIFICATION_TOP_REASONS'] = "|".join(disqualifiers)
    else:
        # STEP 3: Compute weighted sum
        weighted_sum = sum(sig_scores[qid] * weight for qid, _, _, weight in ALL_Q_SIGNALS)
        
        # STEP 4: Apply soft penalty adjustments
        score = weighted_sum
        
        tenure = n(row, 'career_avg_tenure_months', default=np.nan)
        if not np.isnan(tenure) and tenure <= 18:
            score *= 0.85
            
        inactive = n(row, 'sig_days_since_last_active', default=np.nan)
        if not np.isnan(inactive) and inactive > 180:
            score *= 0.90
            
        salary = n(row, 'sig_salary_midpoint_inr_lpa', default=np.nan)
        if not np.isnan(salary) and salary > 50:
            score *= 0.90
            
        notice = n(row, 'sig_notice_period_days', default=np.nan)
        if not np.isnan(notice) and notice > 90:
            score *= 0.90
            
        final_score = float(max(0.0, min(1.0, score)))
        row['QUALIFICATION_SCORE'] = round(final_score, 4)
        
        # STEP 5: Classify into zones: QUALIFIED (>= 0.45) or UNQUALIFIED (< 0.45)
        if final_score >= 0.45:
            row['QUALIFICATION_ZONE'] = "QUALIFIED"
        else:
            row['QUALIFICATION_ZONE'] = "UNQUALIFIED"
            
        # Top reasons: top 3 triggered signals sorted descending by score, then ascending by name
        triggered = []
        for qid, _, _, _ in ALL_Q_SIGNALS:
            if sig_scores[qid] > 0.0:
                triggered.append((qid, sig_scores[qid]))
        triggered.sort(key=lambda x: (-x[1], x[0]))
        top_reasons = [item[0] for item in triggered[:3]]
        row['QUALIFICATION_TOP_REASONS'] = "|".join(top_reasons)
        
    scored_rows.append(row)

# Re-create DataFrame of scored CLEAN candidates
df_scored = pd.DataFrame(scored_rows)

# Merge back to df_full to preserve the 100,000 rows shape and output candidates_stage3_scored.csv
print("\nMerging scored data back to the full 100k pool...")
stage3_cols = [qid for qid, _, _, _ in ALL_Q_SIGNALS] + ['QUALIFICATION_SCORE', 'QUALIFICATION_ZONE', 'QUALIFICATION_TOP_REASONS']

# Perform merge using dictionary mapping to avoid pyarrow dtype/update errors
mapping_dicts = {}
for col in stage3_cols:
    mapping_dicts[col] = dict(zip(df_scored['candidate_id'], df_scored[col]))

for col in tqdm(stage3_cols, desc="Updating columns"):
    if col == 'QUALIFICATION_SCORE':
        default_val = 0.0
    elif col == 'QUALIFICATION_ZONE':
        default_val = 'DISCARD'
    elif col.startswith('Q'):
        default_val = np.nan
    else:
        default_val = ""
    
    m_dict = mapping_dicts[col]
    df_full[col] = df_full['candidate_id'].map(m_dict).fillna(default_val)

df_final = df_full

# Print distribution stats
print("\n" + "="*50)
print("STAGE 3 FIT SCORING SUMMARY")
print("="*50)
zone_counts = df_final["QUALIFICATION_ZONE"].value_counts()
print(f"Total candidates in pool         : {len(df_final):,}")
for zone in ["QUALIFIED", "UNQUALIFIED", "DISQUALIFIED", "DISCARD"]:
    count = zone_counts.get(zone, 0)
    pct = count / len(df_final) * 100
    print(f"  {zone:<15s} : {count:>8,}  ({pct:.2f}%)")

print("\nSaving stage3/candidates_stage3_scored.csv...")
df_final.to_csv("stage3/candidates_stage3_scored.csv", index=False)
print(f"Saved. Final shape: {df_final.shape}")

# Define index for jsonl generation
df_scored_indexed = df_scored.set_index('candidate_id')

# 5. Write stage3/stage3_clean.jsonl (only qualified candidates, with score metadata appended)
qualified_ids = set(df_scored[df_scored['QUALIFICATION_ZONE'] == 'QUALIFIED']['candidate_id'])
print(f"\nWriting {len(qualified_ids):,} qualified candidates to stage3/stage3_clean.jsonl...")

in_file = "candidates.jsonl" if Path("candidates.jsonl").exists() else "stage2/stage2_clean.jsonl"
print(f"Streaming from input: {in_file}")

kept_count = 0
with open(in_file, "rb") as f_in, open("stage3/stage3_clean.jsonl", "wb") as f_out:
    for line in tqdm(f_in, desc="Generating clean JSONL pool"):
        line = line.strip()
        if not line:
            continue
        candidate = orjson.loads(line)
        cid = candidate.get("candidate_id")
        if cid in qualified_ids:
            score_row = df_scored_indexed.loc[cid]
            candidate["qualification_score"] = float(score_row["QUALIFICATION_SCORE"])
            candidate["qualification_zone"] = str(score_row["QUALIFICATION_ZONE"])
            f_out.write(orjson.dumps(candidate) + b"\n")
            kept_count += 1

print(f"Successfully wrote {kept_count:,} records to stage3/stage3_clean.jsonl.")
print("Done!")
