import os
import pandas as pd
import numpy as np
import re
from pathlib import Path

# Change working directory to resolve paths
os.chdir(Path(__file__).resolve().parent)

print("Loading candidates_flat.csv...")
df = pd.read_csv("candidates_flat.csv")
print(f"Loaded {len(df):,} candidates with {df.shape[1]} columns.")

# 1. Extract numeric CGPA
print("Calculating cgpa_numeric...")
def extract_cgpa(grade_str):
    if pd.isna(grade_str) or grade_str == '':
        return np.nan
    grade_str = str(grade_str).strip()
    # Match patterns like "8.24 CGPA", "8.24", "82%", "8.24/10"
    match = re.search(r'(\d+\.?\d*)\s*(CGPA|cgpa|GPA|/10|/4)?', grade_str)
    if not match:
        return np.nan
    try:
        val = float(match.group(1))
        # Convert percentage to CGPA approximation
        if val > 10:
            val = val / 10
        return val if val <= 10 else np.nan
    except:
        return np.nan

df['cgpa_numeric'] = df['edu_primary_grade'].apply(extract_cgpa)

# 2. expert_yoe_ratio
print("Calculating expert_yoe_ratio...")
df['expert_yoe_ratio'] = df['skills_expert_count'] / (df['profile_years_of_experience'] + 0.1)

# 3. job_hop_rate
print("Calculating job_hop_rate...")
df['job_hop_rate'] = df['career_total_companies'] / (df['profile_years_of_experience'] + 0.1)

# 4. salary_range_width
print("Calculating salary_range_width...")
df['salary_range_width'] = df['sig_salary_max_inr_lpa'] - df['sig_salary_min_inr_lpa']

# 5. advanced_low_score_count
print("Calculating advanced_low_score_count...")
def count_advanced_low_score(row):
    try:
        assessment_str = str(row.get('sig_skill_assessment_all', '') or '')
        profs_str = str(row.get('skills_all_proficiencies', '') or '')
        names_str = str(row.get('skills_all_names', '') or '')

        if not assessment_str or not profs_str or not names_str:
            return 0

        assessments = {}
        for part in assessment_str.split('|'):
            part = part.strip()
            if ':' in part:
                skill, score = part.rsplit(':', 1)
                try:
                    assessments[skill.strip().lower()] = float(score.strip())
                except ValueError:
                    pass

        names = [n.strip().lower() for n in names_str.split('|')]
        profs = [p.strip().lower() for p in profs_str.split('|')]

        count = 0
        for name, prof in zip(names, profs):
            if prof in ('advanced', 'expert') and name in assessments:
                if assessments[name] < 50:
                    count += 1
        return count
    except:
        return 0

df['advanced_low_score_count'] = df.apply(count_advanced_low_score, axis=1)

print(f"Checking enriched dataframe shape: {df.shape}")
print("Saving to candidates_eda_enriched.csv...")
df.to_csv("candidates_eda_enriched.csv", index=False)
print("Enrichment complete!")
