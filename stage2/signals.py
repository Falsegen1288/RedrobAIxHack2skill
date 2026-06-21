"""
signals.py
Stage 2 Honeypot Signal Library — 35 signals grounded in real EDA distributions.

All thresholds sourced from executed EDA notebook outputs on 100,000 candidates.
"""

import numpy as np
import re
from datetime import datetime

CURRENT_YEAR = 2026

# ─────────────────────────────────────────────────────────────────────────────
# SAFE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def n(row, col, default=0.0):
    """Safe numeric get. Returns default if None/NaN."""
    val = row.get(col)
    if val is None:
        return default
    try:
        v = float(val)
        return default if (np.isnan(v) or np.isinf(v)) else v
    except:
        return default

def s(row, col):
    """Safe string get."""
    val = row.get(col)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip()

def b(row, col):
    """Safe bool get. Returns None if missing."""
    val = row.get(col)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, bool):
        return val
    sv = str(val).lower()
    if sv in ('true', '1'):
        return True
    if sv in ('false', '0'):
        return False
    return None

def clamp(val):
    return float(max(0.0, min(1.0, val)))

# ─────────────────────────────────────────────────────────────────────────────
# FAMILY A: TEMPORAL IMPOSSIBILITY SIGNALS (S01–S06)
# Hard logical violations — something is physically impossible.
# These are the strongest honeypot signals.
# ─────────────────────────────────────────────────────────────────────────────

def S01_skill_duration_exceeds_career(row):
    """
    skills_max_duration_months > career_total_months + 6 month buffer.

    EDA finding: 18,068 candidates (18.1%) trigger this.
    This is the single most common honeypot signal in the dataset.

    Buffer of 6 months: allows for self-learning before first job.
    Anything beyond that = claimed to use a skill longer than career exists.

    Scoring:
      excess 1-6 months   → 0.45 (borderline, could be pre-job learning)
      excess 6-18 months  → 0.70
      excess 18-36 months → 0.85
      excess 36+ months   → 1.0  (hard impossibility)
    """
    max_skill = n(row, 'skills_max_duration_months')
    career = n(row, 'career_total_months')
    if max_skill <= 0 or career <= 0:
        return 0.0
    excess = max_skill - career - 6
    if excess <= 0:
        return 0.0
    if excess > 36:
        return 1.0
    elif excess > 18:
        return 0.85
    elif excess > 6:
        return 0.70
    else:
        return 0.45


def S02_total_skill_years_implausible(row):
    """
    (skills_avg_duration_months × skills_total_count) / career_total_months.

    Even with maximum parallelism (working on 5 skills simultaneously every month),
    ratio > 5.0 is implausible. > 8.0 is impossible.

    EDA context: skills mean=9.6 skills, avg_duration=36mo, career_total varies.
    A typical candidate: 9.6 × 36 = 346 skill-months / ~85 career months = ratio ~4.0
    So this signal fires on a significant portion — calibrate conservatively.

    Scoring:
      ratio 5-7   → 0.30
      ratio 7-10  → 0.55
      ratio 10+   → 0.80
    """
    avg_dur = n(row, 'skills_avg_duration_months')
    count = n(row, 'skills_total_count')
    career = n(row, 'career_total_months')
    if avg_dur <= 0 or count <= 0 or career <= 0:
        return 0.0
    ratio = (avg_dur * count) / career
    if ratio >= 10.0:
        return 0.80
    elif ratio >= 7.0:
        return 0.55
    elif ratio >= 5.0:
        return 0.30
    return 0.0


def S03_yoe_exceeds_graduation_gap(row):
    """
    Claimed YOE > (CURRENT_YEAR - graduation_year + 2 year buffer).

    EDA finding: grad year range is 2005-2022, YOE range is 1-16.9.
    No hard impossibilities found in EDA (YOE > 20: 0 candidates).
    But soft violations exist where claimed YOE > time since graduation.

    Example: grad_year=2018, YOE=10 → max_possible=2025-2018+2=9. Excess=1.

    Scoring:
      excess 1-2 years → 0.50 (borderline, counting from internship)
      excess 2-4 years → 0.75
      excess 4+ years  → 1.0
    """
    yoe = n(row, 'profile_years_of_experience')
    grad = n(row, 'edu_primary_end_year')
    if yoe <= 0 or grad <= 0:
        return 0.0
    max_possible = (CURRENT_YEAR - grad) + 2
    excess = yoe - max_possible
    if excess <= 0:
        return 0.0
    if excess >= 4:
        return 1.0
    elif excess >= 2:
        return 0.75
    else:
        return 0.50


def S04_graduation_year_impossible(row):
    """
    EDA shows grad years are 2005-2022. No future grads, no pre-1990 grads.
    However these checks are still needed as guard rails for honeypots
    that might exist in the full dataset beyond the sample.

    - grad > CURRENT_YEAR → 1.0 (hasn't graduated yet)
    - grad < 1975 → 0.9 (would be 70+ years old, still possible but suspicious)
    - grad < 1985 → 0.5 (65+ years old in tech)
    """
    grad = n(row, 'edu_primary_end_year')
    if grad <= 0:
        return 0.0
    if grad > CURRENT_YEAR:
        return 1.0
    if grad < 1975:
        return 0.90
    if grad < 1985:
        return 0.50
    return 0.0


def S05_salary_range_inverted(row):
    """
    salary_min > salary_max → inverted salary range.
    This is a data integrity error or fabrication.
    EDA found salary_range_width min = -12.0 LPA (some have this error).

    We already set negative salary_range_width to NaN in preprocessing.
    So check salary_min > salary_max directly.

    Score: 0.70 (data error, not necessarily fabricated intentionally)
    """
    sal_min = n(row, 'sig_salary_min_inr_lpa', default=np.nan)
    sal_max = n(row, 'sig_salary_max_inr_lpa', default=np.nan)
    if np.isnan(sal_min) or np.isnan(sal_max):
        return 0.0
    if sal_min > sal_max and (sal_max > 0):
        return 0.70
    return 0.0


def S06_signup_vs_activity_contradiction(row):
    """
    sig_days_since_last_active > sig_days_since_signup means
    candidate was active on the platform BEFORE they signed up.
    Hard temporal impossibility.

    EDA: both fields have real values for all candidates.
    Allow 15-day buffer for timezone/system clock differences.

    Score: 1.0 (hard impossibility)
    """
    since_signup = n(row, 'sig_days_since_signup')
    since_active = n(row, 'sig_days_since_last_active')
    if since_signup <= 0 or since_active <= 0:
        return 0.0
    if since_active > since_signup + 15:
        return 1.0
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY B: SKILL FABRICATION SIGNALS (S07–S12)
# ─────────────────────────────────────────────────────────────────────────────

def S07_assessment_vs_proficiency_mismatch(row):
    """
    advanced_low_score_count: number of skills claimed advanced/expert
    but scored < 50 on standardized assessment.

    EDA: 13,644 candidates have >= 1 mismatch.
         1,781 have >= 2 mismatches.
         266 have >= 3 mismatches.

    Assessment scores are the MOST trustworthy signal (cannot be faked).
    p25=40, p50=52, p75=62.6

    Scoring:
      1 mismatch  → 0.25 (one bad day)
      2 mismatches → 0.50
      3 mismatches → 0.75
      4+ mismatches → 0.90
    """
    count = n(row, 'advanced_low_score_count')
    if count >= 4:
        return 0.90
    elif count >= 3:
        return 0.75
    elif count >= 2:
        return 0.50
    elif count >= 1:
        return 0.25
    return 0.0


def S08_assessment_score_vs_claim_ratio(row):
    """
    When assessment data exists, compare avg_score vs proportion of advanced skills.
    If > 50% of skills claimed advanced/expert but avg assessment < 40:
    candidate is systematically overclaiming.

    EDA: mean assessment = 51.2, p25=40. Score < 40 = bottom quartile.
    advanced_count mean = 1.1, so > 3 advanced with low score is a red flag.

    Scoring:
      avg_score < 30 AND advanced_count >= 2 → 0.80
      avg_score < 40 AND advanced_count >= 3 → 0.65
      avg_score < 40 AND advanced_count >= 5 → 0.75
    """
    avg_score = n(row, 'sig_skill_assessment_avg_score', default=np.nan)
    if np.isnan(avg_score):
        return 0.0  # No assessment data — cannot evaluate
    advanced = n(row, 'skills_advanced_count')
    if avg_score < 30 and advanced >= 2:
        return 0.80
    if avg_score < 40 and advanced >= 5:
        return 0.75
    if avg_score < 40 and advanced >= 3:
        return 0.65
    return 0.0


def S09_expert_skill_implausibility(row):
    """
    expert-based signals will be low coverage but high precision.
    expert_count >= 3 → suspicious (very few real candidates have this)
    expert_count >= 6 → very suspicious
    expert_count >= 10 → near-certain fabrication

    Cross with YOE:
      expert_count >= 1 AND yoe < 2  → 0.80 (expert in < 2 years career? impossible)
      expert_count >= 3 AND yoe < 5  → 0.65
      expert_count >= 5 AND yoe < 8  → 0.55
      expert_count >= 8 (regardless)  → 0.70 (absolute count too high for any career)
    """
    expert = n(row, 'skills_expert_count')
    yoe = n(row, 'profile_years_of_experience')
    if expert == 0:
        return 0.0
    if expert >= 1 and yoe < 2:
        return 0.80
    if expert >= 8:
        return 0.70
    if expert >= 3 and yoe < 5:
        return 0.65
    if expert >= 5 and yoe < 8:
        return 0.55
    return 0.0


def S10_ai_skills_absent_from_work_descriptions(row):
    """
    Candidate lists AI/ML skills (LLM, RAG, Vector DB) but these keywords
    are completely absent from their career description text.

    Real AI practitioners always describe their work using these terms.
    If skills say "RAG" but no work description ever mentions retrieval,
    embeddings, vectors, or language models = keyword stuffing.
    """
    has_llm = b(row, 'skills_has_llm') == True
    has_rag = b(row, 'skills_has_rag') == True
    has_vec = b(row, 'skills_has_vector_db') == True
    ai_count = sum([has_llm, has_rag, has_vec])

    if ai_count == 0:
        return 0.0

    desc = s(row, 'career_all_descriptions_concat').lower()

    if not desc or len(desc) < 20:
        return 0.50 if ai_count >= 2 else 0.30

    AI_KWS = [
        'llm', 'large language', 'rag', 'retrieval', 'vector', 'embedding',
        'langchain', 'llamaindex', 'transformer', 'fine-tun', 'lora', 'qlora',
        'diffusion', 'bert', 'gpt', 'inference', 'semantic search', 'generative',
        'huggingface', 'openai', 'anthropic', 'pytorch', 'tensorflow',
        'model serv', 'mlops', 'pinecone', 'weaviate', 'milvus', 'faiss',
        'chroma', 'qdrant', 'pgvector', 'neural', 'foundation model',
    ]
    found = sum(1 for kw in AI_KWS if kw in desc)

    if found == 0:
        if ai_count >= 3:
            return 0.80
        elif ai_count >= 2:
            return 0.60
        else:
            return 0.30
    return 0.0


def S11_skill_count_inflation(row):
    """
    EDA: skills_total_count max is 23, p99=20, mean=9.6.
    Dataset is already fairly clean — nobody has 50 skills.

    But within the realistic range, skill count vs YOE matters.
    A 1-year professional with 20 skills is suspicious.

    Real rate of meaningful skill acquisition: ~2-3 skills/year.

    Scoring:
      > 20 skills AND yoe < 3 → 0.70
      > 15 skills AND yoe < 2 → 0.75
      > 18 skills AND yoe < 4 → 0.55
      skill_per_year > 5 (any yoe) → 0.40
    """
    skills = n(row, 'skills_total_count')
    yoe = n(row, 'profile_years_of_experience')
    if yoe <= 0:
        yoe = 0.1
    per_year = skills / yoe
    if skills > 15 and yoe < 2:
        return 0.75
    if skills > 20 and yoe < 3:
        return 0.70
    if skills > 18 and yoe < 4:
        return 0.55
    if per_year > 5:
        return 0.40
    return 0.0


def S12_endorsement_to_advanced_skill_inconsistency(row):
    """
    EDA: endorsements min=4, mean=86, median=74, p25=54.
    Nobody has 0 endorsements in this dataset (min is 4).

    If a candidate has many advanced/expert skills but endorsements < p10 (41):
    their claimed expertise is not being recognised by colleagues.

    Scoring:
      endorsements < 41 AND advanced+expert >= 5 → 0.50
      endorsements < 20 AND advanced+expert >= 3 → 0.60
      endorsements < 41 AND advanced+expert >= 8 → 0.65
    """
    end = n(row, 'skills_total_endorsements')
    adv = n(row, 'skills_advanced_count')
    exp = n(row, 'skills_expert_count')
    high = adv + exp
    if end < 20 and high >= 3:
        return 0.60
    if end < 41 and high >= 8:
        return 0.65
    if end < 41 and high >= 5:
        return 0.50
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY C: EDUCATION INTEGRITY SIGNALS (S13–S16)
# ─────────────────────────────────────────────────────────────────────────────

def S13_tier4_with_weak_compensating_signals(row):
    """
    Tier 4 colleges are the weakest in the dataset (37.2% of candidates).
    A tier_4 candidate without compensating signals (github, assessment, cgpa)
    is very unlikely to be a genuine Senior AI Engineer hire.
    """
    tier = s(row, 'edu_primary_tier').lower()
    if tier != 'tier_4':
        return 0.0

    cgpa = n(row, 'cgpa_numeric', default=np.nan)
    github = n(row, 'sig_github_activity_score', default=np.nan)
    expert = n(row, 'skills_expert_count')

    score = 0.0
    if not np.isnan(cgpa):
        if cgpa < 6.8:
            score = max(score, 0.50)
        if not np.isnan(github) and cgpa < 7.0:
            pass
        if np.isnan(github) and cgpa < 7.0:
            score = max(score, 0.60)
    if expert >= 2 and (np.isnan(cgpa) or cgpa < 7.5):
        score = max(score, 0.55)

    return clamp(score)


def S14_tier3_missing_portfolio_signals(row):
    """
    Tier 3 candidates (38.1% of dataset) must compensate for college brand
    with strong portfolio signals: github, assessment scores, certifications.
    """
    tier = s(row, 'edu_primary_tier').lower()
    if tier != 'tier_3':
        return 0.0

    cgpa = n(row, 'cgpa_numeric', default=np.nan)
    github = n(row, 'sig_github_activity_score', default=np.nan)
    assessment = n(row, 'sig_skill_assessment_avg_score', default=np.nan)
    advanced = n(row, 'skills_advanced_count')

    no_github = np.isnan(github)
    no_assessment = np.isnan(assessment)
    low_assessment = (not no_assessment) and assessment < 40.0
    low_cgpa_t3 = (not np.isnan(cgpa)) and cgpa < 8.0

    if no_github and low_assessment and low_cgpa_t3:
        return 0.55
    if no_github and no_assessment and (not np.isnan(cgpa)) and cgpa < 7.5:
        return 0.45
    if no_github and advanced >= 3 and no_assessment:
        return 0.50
    return 0.0


def S15_cgpa_vs_tier_impossibility(row):
    """
    CGPA distribution from EDA is nearly identical across tiers (synthetic data).
    Real world: tier_1 often has lower CGPAs (grade deflation at IITs).
    But extreme low CGPA claims at any tier are suspicious:
    - CGPA < 6.5 is the dataset minimum — anything below should not exist
    - CGPA > 9.5 is the dataset maximum
    """
    cgpa = n(row, 'cgpa_numeric', default=np.nan)
    if np.isnan(cgpa):
        return 0.0
    if cgpa < 6.5 or cgpa > 9.5:
        return 0.80
    if cgpa == 10.0:
        return 0.40
    return 0.0


def S16_non_circuital_branch_with_ai_expert_claims(row):
    """
    Non-circuital branches (Commerce, MBA, Civil, Mechanical, Chemical, Physics)
    claiming expert-level AI/ML skills is a red flag.
    """
    field = s(row, 'edu_primary_field').lower()
    tier = s(row, 'edu_primary_tier').lower()
    expert = n(row, 'skills_expert_count')
    advanced = n(row, 'skills_advanced_count')
    has_llm = b(row, 'skills_has_llm') == True
    no_assessment = np.isnan(n(row, 'sig_skill_assessment_avg_score', default=np.nan))

    NON_CIRCUITAL = ['commerce', 'mba', 'civil', 'mechanical', 'chemical',
                     'biology', 'pharmacy', 'arts', 'law', 'management']

    is_non_circuital = any(nc in field for nc in NON_CIRCUITAL)
    is_weak_tier = tier in ('tier_3', 'tier_4')

    if not is_non_circuital:
        return 0.0

    if expert >= 2 and is_weak_tier:
        return 0.65
    if (advanced + expert) >= 5:
        return 0.55
    if has_llm and no_assessment:
        return 0.50
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY D: CAREER CONSISTENCY SIGNALS (S17–S21)
# ─────────────────────────────────────────────────────────────────────────────

def S17_it_service_only_with_ai_claims(row):
    """
    Entire career in IT services companies + claiming AI/ML skills
    = strongly suggests keyword stuffing.
    """
    it_count = n(row, 'career_it_service_company_count')
    total = n(row, 'career_total_companies')
    has_product = b(row, 'career_has_product_company')

    if total <= 0:
        return 0.0

    all_it_services = (it_count >= total) and (has_product != True)
    if not all_it_services:
        return 0.0

    has_llm = b(row, 'skills_has_llm') == True
    has_rag = b(row, 'skills_has_rag') == True
    has_vec = b(row, 'skills_has_vector_db') == True
    advanced = n(row, 'skills_advanced_count')

    ai_flags = sum([has_llm, has_rag, has_vec])

    if ai_flags >= 3:
        return 0.70
    if ai_flags >= 1 and advanced >= 3:
        return 0.60
    if ai_flags >= 1:
        return 0.55
    return 0.0


def S18_career_description_vs_title_mismatch(row):
    """
    Current title is non-technical but career descriptions claim deep AI work.
    """
    title = s(row, 'profile_current_title').lower()
    career_titles = s(row, 'career_all_titles').lower()
    combined_titles = title + ' ' + career_titles

    NON_TECH_KEYWORDS = [
        'operations manager', 'marketing manager', 'sales manager',
        'accountant', 'hr manager', 'human resources', 'finance manager',
        'customer support', 'supply chain', 'procurement', 'logistics',
        'operations', 'marketing', 'accounts', 'admin', 'customer success',
        'brand manager', 'content writer', 'copywriter',
    ]

    is_non_tech = any(kw in combined_titles for kw in NON_TECH_KEYWORDS)
    if not is_non_tech:
        return 0.0

    has_llm = b(row, 'skills_has_llm') == True
    has_rag = b(row, 'skills_has_rag') == True
    has_vec = b(row, 'skills_has_vector_db') == True
    advanced = n(row, 'skills_advanced_count')

    if any([has_llm, has_rag, has_vec]):
        return 0.75
    if advanced >= 3:
        return 0.65
    return 0.30


def S19_job_hopper_extreme(row):
    """
    Job hop rate > 1.0 companies/year with low average tenure.
    """
    hop_rate = n(row, 'job_hop_rate', default=np.nan)
    avg_tenure = n(row, 'career_avg_tenure_months', default=np.nan)

    if np.isnan(hop_rate):
        return 0.0

    if not np.isnan(avg_tenure) and hop_rate > 1.0 and avg_tenure < 6:
        return 0.70
    if hop_rate > 2.0:
        return 0.60
    if not np.isnan(avg_tenure) and hop_rate > 1.5 and avg_tenure < 9:
        return 0.55
    return 0.0


def S20_single_company_entire_career_with_many_skills(row):
    """
    Candidate spent entire career at 1 company but claims a very diverse
    skill portfolio (15+ skills).
    """
    total_co = n(row, 'career_total_companies')
    skills = n(row, 'skills_total_count')
    if total_co != 1:
        return 0.0
    if skills > 20:
        return 0.70
    if skills > 18:
        return 0.60
    if skills > 15:
        return 0.45
    return 0.0


def S21_career_months_vs_yoe_discrepancy(row):
    """
    career_total_months should ≈ profile_years_of_experience × 12.
    """
    yoe = n(row, 'profile_years_of_experience')
    career_months = n(row, 'career_total_months')
    if yoe <= 0 or career_months <= 0:
        return 0.0
    expected_months = yoe * 12
    if career_months > expected_months * 1.3:
        excess_ratio = career_months / expected_months
        if excess_ratio > 1.8:
            return 0.85
        elif excess_ratio > 1.5:
            return 0.75
        else:
            return 0.65
    if career_months < expected_months * 0.4:
        return 0.40
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY E: PLATFORM INTEGRITY SIGNALS (S22–S26)
# ─────────────────────────────────────────────────────────────────────────────

def S22_open_to_work_but_long_inactive(row):
    """
    open_to_work=TRUE but inactive 180+ days.
    """
    open_work = b(row, 'sig_open_to_work')
    inactive = n(row, 'sig_days_since_last_active')
    if open_work != True or inactive <= 0:
        return 0.0
    if inactive > 240:
        return 0.80
    if inactive > 200:
        return 0.60
    if inactive > 180:
        return 0.40
    return 0.0


def S23_verification_failure_combo(row):
    """
    Email + Phone verification both fail.
    """
    email = b(row, 'sig_verified_email')
    phone = b(row, 'sig_verified_phone')
    linkedin = b(row, 'sig_linkedin_connected')

    email_fail = email == False
    phone_fail = phone == False
    linkedin_fail = linkedin == False

    if email_fail and phone_fail and linkedin_fail:
        return 0.75
    if email_fail and phone_fail:
        return 0.60
    if email_fail:
        return 0.20
    return 0.0


def S24_profile_completeness_vs_skill_count(row):
    """
    Low profile completeness + high skill count = classic keyword stuffer pattern.
    """
    completeness = n(row, 'sig_profile_completeness')
    skills = n(row, 'skills_total_count')
    if completeness <= 0:
        return 0.0
    if completeness < 42 and skills > 18:
        return 0.70
    if completeness < 42 and skills > 14:
        return 0.60
    if completeness < 33 and skills > 12:
        return 0.55
    return 0.0


def S25_response_rate_vs_open_to_work_contradiction(row):
    """
    Candidate says open_to_work=TRUE but recruiter_response_rate < 10%.
    """
    open_work = b(row, 'sig_open_to_work')
    rrr = n(row, 'sig_recruiter_response_rate', default=np.nan)
    if open_work != True or np.isnan(rrr):
        return 0.0
    if rrr < 0.05:
        return 0.70
    if rrr < 0.10:
        return 0.55
    return 0.0


def S26_connection_count_vs_experience_mismatch(row):
    """
    Senior professional (7+ YOE) with very low connections (<100).
    """
    yoe = n(row, 'profile_years_of_experience')
    connections = n(row, 'sig_connection_count')
    tier = s(row, 'edu_primary_tier').lower()
    if connections <= 0:
        return 0.0
    is_tier1 = tier == 'tier_1'
    if is_tier1:
        return 0.0

    if yoe >= 5 and connections < 50:
        return 0.55
    if yoe >= 7 and connections < 77 and not is_tier1:
        return 0.50
    if yoe >= 10 and connections < 100:
        return 0.45
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY F: CROSS-FIELD COHERENCE SIGNALS (S27–S30)
# ─────────────────────────────────────────────────────────────────────────────

def S27_salary_vs_experience_mismatch(row):
    """
    Claiming very high salary for low YOE or very low salary for high YOE.
    """
    yoe = n(row, 'profile_years_of_experience')
    salary = n(row, 'sig_salary_midpoint_inr_lpa', default=np.nan)
    if np.isnan(salary) or salary <= 0:
        return 0.0
    if yoe < 2 and salary > 25:
        return 0.55
    if yoe < 3 and salary > 30:
        return 0.65
    if yoe > 10 and salary < 10:
        return 0.45
    if yoe > 7 and salary < 8:
        return 0.55
    return 0.0


def S28_notice_period_vs_current_job_duration(row):
    """
    Notice period at current job is longer than they've been at the job.
    """
    notice = n(row, 'sig_notice_period_days')
    current_dur_months = n(row, 'career_current_duration_months')
    if notice <= 0 or current_dur_months <= 0:
        return 0.0
    current_dur_days = current_dur_months * 30

    if notice > 90 and current_dur_months < 2:
        return 0.55
    if current_dur_days > 0 and notice > current_dur_days * 2:
        return 0.50
    return 0.0


def S29_saved_by_recruiters_vs_profile_views_ratio(row):
    """
    More saves than views, or save rate > 70% (suspicious bot activity).
    """
    saved = n(row, 'sig_saved_by_recruiters_30d')
    views = n(row, 'sig_profile_views_30d')
    if views <= 0 or saved <= 0:
        return 0.0
    if saved > views:
        return 0.80
    if saved > views * 0.7:
        return 0.50
    return 0.0


def S30_multi_signal_compound_red_flag(row):
    """
    Fires when 3+ soft signals align.
    """
    soft = 0

    # a
    tier = s(row, 'edu_primary_tier').lower()
    if tier in ('tier_3', 'tier_4'):
        soft += 1

    # b
    github = n(row, 'sig_github_activity_score', default=np.nan)
    if np.isnan(github):
        soft += 1

    # c
    it_count = n(row, 'career_it_service_company_count')
    total = n(row, 'career_total_companies')
    has_product = b(row, 'career_has_product_company')
    if total > 0 and it_count >= total and has_product != True:
        soft += 1

    # d
    has_llm = b(row, 'skills_has_llm') == True
    has_rag = b(row, 'skills_has_rag') == True
    has_vec = b(row, 'skills_has_vector_db') == True
    if has_llm or has_rag or has_vec:
        soft += 1

    # e
    if n(row, 'advanced_low_score_count') >= 1:
        soft += 1

    # f
    completeness = n(row, 'sig_profile_completeness')
    if completeness > 0 and completeness < 50:
        soft += 1

    # g
    open_work = b(row, 'sig_open_to_work') == True
    inactive = n(row, 'sig_days_since_last_active')
    if open_work and inactive > 150:
        soft += 1

    # h
    connections = n(row, 'sig_connection_count')
    if connections > 0 and connections < 150:
        soft += 1

    # Scoring logic
    if soft >= 6:
        return 0.85
    elif soft >= 5:
        return 0.75
    elif soft >= 4:
        return 0.60
    elif soft >= 3:
        return 0.40
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# NEW SIGNALS (S31–S35) FOR AUTOMATED LOOP FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def S31_fictional_company_presence(row):
    """
    DISABLED: Mentions of fictional companies (Pied Piper, Hooli, etc.) are extremely
    common (81.5% of all candidates) in this synthetic dataset due to generator design,
    and do not represent a valid honeypot indicator on their own.
    Always returns 0.0.
    """
    return 0.0


def S32_overlapping_jobs_impossibility(row):
    """
    Candidate claims full-time jobs at different companies that overlap.
    Score:
      overlap > 12 months -> 0.85
      overlap 6-12 months -> 0.60
      overlap 1-6 months  -> 0.30
    """
    starts = [x.strip() for x in s(row, 'career_all_start_dates').split('|') if x.strip()]
    ends = [x.strip() for x in s(row, 'career_all_end_dates').split('|') if x.strip()]
    companies = [x.strip() for x in s(row, 'career_all_companies').split('|') if x.strip()]
    
    if len(starts) < 2 or len(ends) != len(starts) or len(companies) != len(starts):
        return 0.0
        
    parsed = []
    for st, en, co in zip(starts, ends, companies):
        try:
            s_date = datetime.strptime(st[:10], "%Y-%m-%d").date()
            if en == 'current':
                e_date = datetime(2026, 6, 19).date()
            else:
                e_date = datetime.strptime(en[:10], "%Y-%m-%d").date()
            parsed.append((s_date, e_date, co))
        except:
            continue
            
    max_overlap_months = 0.0
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            s1, e1, c1 = parsed[i]
            s2, e2, c2 = parsed[j]
            if c1.lower() == c2.lower():
                continue
            overlap_start = max(s1, s2)
            overlap_end = min(e1, e2)
            if overlap_end > overlap_start:
                overlap_days = (overlap_end - overlap_start).days
                overlap_months = overlap_days / 30.4
                max_overlap_months = max(max_overlap_months, overlap_months)
                
    if max_overlap_months > 12.0:
        return 0.85
    elif max_overlap_months > 6.0:
        return 0.60
    elif max_overlap_months > 1.0:
        return 0.30
    return 0.0


def S33_future_job_dates(row):
    """
    Candidate claims a job start or end date in the future (after 2026-06-19).
    Score: 1.0 (logical impossibility).
    """
    starts = [x.strip() for x in s(row, 'career_all_start_dates').split('|') if x.strip()]
    ends = [x.strip() for x in s(row, 'career_all_end_dates').split('|') if x.strip()]
    
    ref_date = datetime(2026, 6, 19).date()
    
    for st in starts:
        try:
            s_date = datetime.strptime(st[:10], "%Y-%m-%d").date()
            if s_date > ref_date:
                return 1.0
        except:
            pass
            
    for en in ends:
        if en == 'current':
            continue
        try:
            e_date = datetime.strptime(en[:10], "%Y-%m-%d").date()
            if e_date > ref_date:
                return 1.0
        except:
            pass
            
    return 0.0


def S34_zero_tenure_with_high_skills(row):
    """
    Claimed experience is very low but they claim a large number of skills.
    Score:
      career_total_months < 12 and skills > 15 -> 0.70
      career_total_months < 6 and skills > 10 -> 0.60
    """
    months = n(row, 'career_total_months')
    skills = n(row, 'skills_total_count')
    if months < 6 and skills > 10:
        return 0.60
    if months < 12 and skills > 15:
        return 0.70
    return 0.0


def S35_profile_views_mismatch(row):
    """
    Candidate has 0 profile views in 30 days but claims high applications or saves.
    Score: 0.75 (platform integrity check).
    """
    views = n(row, 'sig_profile_views_30d')
    saves = n(row, 'sig_saved_by_recruiters_30d')
    apps = n(row, 'sig_applications_30d')
    if views == 0 and (saves > 0 or apps > 2):
        return 0.75
    return 0.0
