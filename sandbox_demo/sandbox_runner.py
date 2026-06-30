import sys
import os
import re
import json
import orjson
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from jsonschema import Draft7Validator

# Ensure the sandbox_demo directory is at the front of sys.path
DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

# Dynamic config loader helper
import importlib.util

def load_module_with_config(module_name: str, file_path: Path, config_path: Path):
    orig_config = sys.modules.get("config")
    orig_cwd = os.getcwd()
    try:
        # Load the config.py
        spec_cfg = importlib.util.spec_from_file_location("config", str(config_path))
        cfg_mod = importlib.util.module_from_spec(spec_cfg)
        sys.modules["config"] = cfg_mod
        spec_cfg.loader.exec_module(cfg_mod)
        
        # Load the module
        spec_mod = importlib.util.spec_from_file_location(module_name, str(file_path))
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        return mod, cfg_mod
    finally:
        os.chdir(orig_cwd)
        if orig_config is not None:
            sys.modules["config"] = orig_config
        elif "config" in sys.modules:
            del sys.modules["config"]

# Import static modules
import export_csv
import signals
import qualification_signals
from qualification_signals import n

# Load dynamic modules
sum_mod, stage4_config = load_module_with_config(
    "stage4_summarize", DEMO_DIR / "stage4" / "summarize.py", DEMO_DIR / "stage4" / "config.py"
)
bs_mod, stage5_config = load_module_with_config(
    "stage5_scorer", DEMO_DIR / "stage5" / "behavioral_scorer.py", DEMO_DIR / "stage5" / "config.py"
)
re_mod, stage6_config = load_module_with_config(
    "stage6_reasoning", DEMO_DIR / "stage6" / "reasoning_engine.py", DEMO_DIR / "stage6" / "config.py"
)

# -----------------------------------------------------------------------------
# SentenceTransformer Cache
# -----------------------------------------------------------------------------
_model_cache = None

def get_sentence_transformer():
    global _model_cache
    if _model_cache is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading {stage4_config.MODEL_NAME} model on CPU...")
        _model_cache = SentenceTransformer(stage4_config.MODEL_NAME, device="cpu")
    return _model_cache


# -----------------------------------------------------------------------------
# In-Memory Enrichment
# -----------------------------------------------------------------------------
def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Extract numeric CGPA
    def extract_cgpa(grade_str):
        if pd.isna(grade_str) or grade_str == '':
            return np.nan
        grade_str = str(grade_str).strip()
        match = re.search(r'(\d+\.?\d*)\s*(CGPA|cgpa|GPA|/10|/4)?', grade_str)
        if not match:
            return np.nan
        try:
            val = float(match.group(1))
            if val > 10:
                val = val / 10
            return val if val <= 10 else np.nan
        except:
            return np.nan

    df['cgpa_numeric'] = df['edu_primary_grade'].apply(extract_cgpa)

    # 2. expert_yoe_ratio
    df['profile_years_of_experience'] = pd.to_numeric(df['profile_years_of_experience'], errors='coerce')
    df['skills_expert_count'] = pd.to_numeric(df['skills_expert_count'], errors='coerce').fillna(0)
    df['expert_yoe_ratio'] = df['skills_expert_count'] / (df['profile_years_of_experience'] + 0.1)

    # 3. job_hop_rate
    df['career_total_companies'] = pd.to_numeric(df['career_total_companies'], errors='coerce').fillna(0)
    df['job_hop_rate'] = df['career_total_companies'] / (df['profile_years_of_experience'] + 0.1)

    # 4. salary_range_width
    df['sig_salary_max_inr_lpa'] = pd.to_numeric(df['sig_salary_max_inr_lpa'], errors='coerce')
    df['sig_salary_min_inr_lpa'] = pd.to_numeric(df['sig_salary_min_inr_lpa'], errors='coerce')
    df['salary_range_width'] = df['sig_salary_max_inr_lpa'] - df['sig_salary_min_inr_lpa']

    # 5. advanced_low_score_count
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
    return df


# -----------------------------------------------------------------------------
# Main Orchestrator
# -----------------------------------------------------------------------------
def run_in_memory_pipeline(candidates: list, k: int, progress=None):
    """
    Run all 7 stages in-memory.
    candidates: list of raw candidate dictionaries.
    k: target number of top candidates to output.
    """
    logs = []
    def log(msg):
        print(msg)
        logs.append(msg)

    log(f"Starting in-memory pipeline for {len(candidates)} candidates, target K={k}...")

    # ---------------------------------------------------------
    # STAGE 1 & 1b: Validation & Flattening
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.1, desc="Stage 1: Validating and flattening candidate profiles...")
    
    schema_path = DEMO_DIR / "candidate_schema.json"
    with open(schema_path, "rb") as f:
        schema = orjson.loads(f.read())
    validator = Draft7Validator(schema)
    
    clean_candidates = []
    invalid_count = 0
    
    for c in candidates:
        errors = list(validator.iter_errors(c))
        if not errors:
            clean_candidates.append(c)
        else:
            invalid_count += 1
            
    log(f"Stage 1 Ingestion: {len(clean_candidates)} clean records, {invalid_count} records failed schema validation.")
    
    if not clean_candidates:
        log("Error: No candidate profiles passed schema validation!")
        return None, logs, 0, 0

    # Flatten
    flat_rows = [export_csv.flatten_candidate(c) for c in clean_candidates]
    df = pd.DataFrame(flat_rows)
    
    # ---------------------------------------------------------
    # STAGE 1c: Enrichment
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.2, desc="Stage 1c: Enriching candidate features...")
    df = enrich_dataframe(df)
    
    # Convert Boolean and Numeric Columns to expected dtypes
    bool_cols = [
        'skills_has_llm','skills_has_rag','skills_has_vector_db',
        'skills_has_python','skills_has_mlops','career_has_product_company',
        'career_has_service_company','career_has_startup','sig_open_to_work',
        'sig_willing_to_relocate','sig_verified_email','sig_verified_phone',
        'sig_linkedin_connected',
    ]
    numeric_cols = [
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
    
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map(
                {'TRUE': True, 'FALSE': False, 'True': True, 'False': False,
                 True: True, False: False}
            ).fillna(False)
            
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    log(f"Stage 1c Enrichment Complete: DataFrame shape is {df.shape}")

    # ---------------------------------------------------------
    # STAGE 2: Honeypot Scan
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.4, desc="Stage 2: Executing 35 honeypot rules...")
        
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
    
    family_weights = {
        'A': 0.30, 'B': 0.25, 'C': 0.15, 'D': 0.15, 'E': 0.10, 'F': 0.05
    }
    
    # Initialize S columns
    for idx in range(1, 36):
        df[f"S{idx:02d}"] = 0.0
        
    rows_dict = df.to_dict(orient="records")
    scored_rows = []
    
    for row in rows_dict:
        sig_scores = {}
        for idx, func in enumerate(signal_funcs, 1):
            col_name = f"S{idx:02d}"
            score = func(row)
            row[col_name] = score
            sig_scores[col_name] = score
        
        family_A = max(max(sig_scores[f"S{i:02d}"] for i in range(1, 7)), sig_scores["S33"])
        family_B = max(sig_scores[f"S{i:02d}"] for i in range(7, 13))
        family_C = max(sig_scores[f"S{i:02d}"] for i in range(13, 17))
        family_D = max(max(sig_scores[f"S{i:02d}"] for i in range(17, 22)), sig_scores["S31"], sig_scores["S32"], sig_scores["S34"])
        family_E = max(max(sig_scores[f"S{i:02d}"] for i in range(22, 27)), sig_scores["S35"])
        family_F = max(sig_scores[f"S{i:02d}"] for i in range(27, 31))
        
        weighted_sum = (
            family_weights['A'] * family_A +
            family_weights['B'] * family_B +
            family_weights['C'] * family_C +
            family_weights['D'] * family_D +
            family_weights['E'] * family_E +
            family_weights['F'] * family_F
        )
        
        score = weighted_sum * 1.2
        
        if sig_scores["S06"] == 1.0:
            score = max(score, 0.75)
        if sig_scores["S03"] == 1.0 and sig_scores["S30"] >= 0.40:
            score = max(score, 0.70)
        if sig_scores["S04"] == 1.0:
            score = max(score, 0.90)
        if sig_scores["S15"] == 0.80:
            score = max(score, 0.80)
        if sig_scores["S32"] == 0.85:
            score = max(score, 0.85)
        if sig_scores["S33"] == 1.0:
            score = max(score, 0.90)
            
        composite_score = float(max(0.0, min(1.0, score)))
        row["HONEYPOT_SCORE"] = round(composite_score, 4)
        
        if composite_score >= 0.35:
            row["HONEYPOT_ZONE"] = "DISCARD"
        else:
            row["HONEYPOT_ZONE"] = "CLEAN"
            
        scored_rows.append(row)
        
    df = pd.DataFrame(scored_rows)
    df_clean = df[df["HONEYPOT_ZONE"] == "CLEAN"].copy().reset_index(drop=True)
    discard_count = len(df) - len(df_clean)
    log(f"Stage 2 Honeypot Scan: {len(df_clean)} clean profiles, {discard_count} honeypots filtered.")
    
    if df_clean.empty:
        log("Error: No candidate profiles passed the honeypot filtering stage!")
        return None, logs, 0, 0

    # ---------------------------------------------------------
    # STAGE 3: Qualification fit
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.6, desc="Stage 3: Running 15 qualification checks...")
        
    # Initialize Q columns
    for qid, _, _, _ in qualification_signals.ALL_Q_SIGNALS:
        df_clean[qid] = 0.0
    df_clean['QUALIFICATION_SCORE'] = 0.0
    df_clean['QUALIFICATION_ZONE'] = "UNQUALIFIED"
    df_clean['QUALIFICATION_TOP_REASONS'] = ""
    
    rows_dict = df_clean.to_dict(orient="records")
    scored_rows = []
    
    for row in rows_dict:
        sig_scores = {}
        is_disqualified = False
        disqualifiers = []
        
        for qid, func, _, _ in qualification_signals.ALL_Q_SIGNALS:
            score = func(row)
            row[qid] = score
            sig_scores[qid] = score
            if qid in qualification_signals.HARD_DISQUALIFIER_SIGNALS and score == -1.0:
                is_disqualified = True
                disqualifiers.append(qid)
                
        if is_disqualified:
            row['QUALIFICATION_SCORE'] = 0.0
            row['QUALIFICATION_ZONE'] = "DISQUALIFIED"
            disqualifiers.sort()
            row['QUALIFICATION_TOP_REASONS'] = "|".join(disqualifiers)
        else:
            weighted_sum = sum(sig_scores[qid] * weight for qid, _, _, weight in qualification_signals.ALL_Q_SIGNALS)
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
            
            if final_score >= 0.45:
                row['QUALIFICATION_ZONE'] = "QUALIFIED"
            else:
                row['QUALIFICATION_ZONE'] = "UNQUALIFIED"
                
            triggered = []
            for qid, _, _, _ in qualification_signals.ALL_Q_SIGNALS:
                if sig_scores[qid] > 0.0:
                    triggered.append((qid, sig_scores[qid]))
            triggered.sort(key=lambda x: (-x[1], x[0]))
            top_reasons = [item[0] for item in triggered[:3]]
            row['QUALIFICATION_TOP_REASONS'] = "|".join(top_reasons)
            
        scored_rows.append(row)
        
    df_clean = pd.DataFrame(scored_rows)
    df_qualified = df_clean[df_clean["QUALIFICATION_ZONE"] == "QUALIFIED"].copy().reset_index(drop=True)
    unqualified_count = len(df_clean) - len(df_qualified)
    log(f"Stage 3 Qualification Fit: {len(df_qualified)} qualified profiles, {unqualified_count} profiles unqualified/disqualified.")
    
    if df_qualified.empty:
        log("Error: No candidate profiles passed the qualification fit checks!")
        return None, logs, 0, 0

    # ---------------------------------------------------------
    # STAGE 4: Semantic Retrieval (on CPU)
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.75, desc="Stage 4: Performing semantic retrieval on CPU...")
        
    profiles_by_id = {c["candidate_id"]: c for c in clean_candidates}
    
    model = get_sentence_transformer()
    
    summaries = []
    cids = []
    for _, row in df_qualified.iterrows():
        cid = row["candidate_id"]
        profile = profiles_by_id[cid]
        summary = sum_mod.build_candidate_summary(profile)
        summaries.append(summary)
        cids.append(cid)
        
    # Encode summaries
    log("Encoding candidate summaries...")
    candidate_embeddings = model.encode(
        summaries,
        batch_size=32,
        normalize_embeddings=stage4_config.NORMALIZE_EMBEDDINGS,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    
    # Encode JD Query
    log("Encoding Job Description...")
    jd_text = sum_mod.build_jd_query()
    jd_text_prefixed = stage4_config.QUERY_PREFIX + jd_text
    query_embedding = model.encode(
        [jd_text_prefixed],
        normalize_embeddings=stage4_config.NORMALIZE_EMBEDDINGS,
        show_progress_bar=False,
        convert_to_numpy=True
    )[0]
    
    # Calculate similarities
    similarities = candidate_embeddings @ query_embedding
    
    df_scores = pd.DataFrame({
        "candidate_id": cids,
        "SEMANTIC_SCORE": similarities
    })
    
    # Rank them
    df_scores = df_scores.sort_values(by="SEMANTIC_SCORE", ascending=False).reset_index(drop=True)
    df_scores["SEMANTIC_RANK"] = range(1, len(df_scores) + 1)
    
    df_qualified = df_qualified.merge(df_scores, on="candidate_id", how="left")
    log("Stage 4 Semantic Retrieval Complete.")

    # ---------------------------------------------------------
    # STAGE 5: Behavioral Scoring
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.85, desc="Stage 5: Computing behavioral & composite scores...")
        
    candidate_ids = list(df_qualified["candidate_id"])
    
    # Extract behavioral signals from profiles
    rows = []
    for cid in candidate_ids:
        p = profiles_by_id[cid]
        sig = p.get("redrob_signals", {}) or {}
        salary_range = sig.get("expected_salary_range_inr_lpa") or {}
        rows.append({
            "candidate_id": cid,
            "notice_period_days": sig.get("notice_period_days"),
            "recruiter_response_rate": sig.get("recruiter_response_rate"),
            "avg_response_time_hours": sig.get("avg_response_time_hours"),
            "open_to_work_flag": sig.get("open_to_work_flag"),
            "last_active_date": sig.get("last_active_date"),
            "github_activity_score": sig.get("github_activity_score"),
            "saved_by_recruiters_30d": sig.get("saved_by_recruiters_30d"),
            "profile_views_received_30d": sig.get("profile_views_received_30d"),
            "interview_completion_rate": sig.get("interview_completion_rate"),
            "expected_min_salary_lpa": salary_range.get("min"),
            "expected_max_salary_lpa": salary_range.get("max"),
            "preferred_work_mode": sig.get("preferred_work_mode"),
            "willing_to_relocate": sig.get("willing_to_relocate"),
            "verified_email": sig.get("verified_email"),
            "verified_phone": sig.get("verified_phone"),
            "linkedin_connected": sig.get("linkedin_connected"),
            "profile_completeness_score": sig.get("profile_completeness_score"),
            "offer_acceptance_rate": sig.get("offer_acceptance_rate"),
            "skill_assessment_scores": sig.get("skill_assessment_scores") or {},
        })
    signals_df = pd.DataFrame(rows)
    
    # Compute family scores using Stage 5 module
    family_a, detail_a = bs_mod.compute_family_a(signals_df)
    family_b, detail_b = bs_mod.compute_family_b(signals_df)
    family_c, detail_c = bs_mod.compute_family_c(signals_df)
    family_d, detail_d = bs_mod.compute_family_d(signals_df)
    
    fw = stage5_config.FAMILY_WEIGHTS
    behavioral_raw = (
        fw["A"] * family_a + fw["B"] * family_b + fw["C"] * family_c + fw["D"] * family_d
    )
    
    # Add details and raw score
    signals_df["FAMILY_A_SCORE"] = family_a
    signals_df["FAMILY_B_SCORE"] = family_b
    signals_df["FAMILY_C_SCORE"] = family_c
    signals_df["FAMILY_D_SCORE"] = family_d
    signals_df["BEHAVIORAL_SCORE_RAW"] = behavioral_raw
    
    for d in (detail_a, detail_b, detail_c, detail_d):
        for col_name, v in d.items():
            signals_df[col_name] = v
            
    # Merge with semantic DataFrame
    df_qualified = df_qualified.merge(signals_df, on="candidate_id", how="left")
    
    # Normalize Semantic and Behavioral scores via min-max
    def minmax(series):
        lo, hi = series.min(), series.max()
        if hi - lo < 1e-12:
            return pd.Series(0.5, index=series.index)
        return (series - lo) / (hi - lo)
        
    df_qualified["NORM_SEMANTIC_SCORE"] = minmax(df_qualified["SEMANTIC_SCORE"])
    df_qualified["NORM_BEHAVIORAL_SCORE"] = minmax(df_qualified["BEHAVIORAL_SCORE_RAW"])
    
    # Calculate composite score
    cw = stage5_config.COMPOSITE_WEIGHTS
    df_qualified["COMPOSITE_SCORE"] = (
        cw["semantic"] * df_qualified["NORM_SEMANTIC_SCORE"] +
        cw["behavioral"] * df_qualified["NORM_BEHAVIORAL_SCORE"]
    )
    
    log("Stage 5 Behavioral & Composite Scoring Complete.")

    # ---------------------------------------------------------
    # STAGE 6: Reasoning Generation
    # ---------------------------------------------------------
    if progress is not None:
        progress(0.95, desc="Stage 6: Generating factual reasoning justifications...")
        
    reasoning_texts = []
    for _, scored_row in df_qualified.iterrows():
        cid = scored_row["candidate_id"]
        profile = profiles_by_id[cid]
        
        # Build combined row mapping expected min salary and other metrics
        sig = profile.get("redrob_signals", {}) or {}
        salary_range = sig.get("expected_salary_range_inr_lpa") or {}
        
        combined_row = {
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
            combined_row[col] = scored_row.get(col)
            
        reasoning = re_mod.generate_reasoning(profile, combined_row)
        reasoning_texts.append(reasoning)
        
    df_qualified["reasoning"] = reasoning_texts
    log("Stage 6 Reasoning Generation Complete.")

    # ---------------------------------------------------------
    # STAGE 7: Final Selection & Assembly
    # ---------------------------------------------------------
    # Sort and rank
    df_sorted = df_qualified.sort_values(
        by=["COMPOSITE_SCORE", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    
    # Limit to top K
    df_top_k = df_sorted.head(k).copy()
    df_top_k["rank"] = range(1, len(df_top_k) + 1)
    
    # Save the submission format
    submission_df = df_top_k[["candidate_id", "rank", "COMPOSITE_SCORE", "reasoning"]].rename(
        columns={"COMPOSITE_SCORE": "score"}
    )
    
    # Add formatting details for visualization
    df_top_k["score"] = df_top_k["COMPOSITE_SCORE"]
    visualization_df = df_top_k[["rank", "candidate_id", "score", "reasoning", "SEMANTIC_SCORE", "BEHAVIORAL_SCORE_RAW"]]
    
    log(f"Stage 7 complete: Finalized top {len(df_top_k)} candidates.")
    
    return submission_df, logs, invalid_count, discard_count + unqualified_count
