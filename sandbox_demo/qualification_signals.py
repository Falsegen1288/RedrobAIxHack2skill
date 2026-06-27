"""
qualification_signals.py
Stage 3 fit and qualification signals for Senior AI Engineer role.

Signal taxonomy:
  Q01–Q04 : TECHNICAL DEPTH signals (weight 0.40)
  Q05–Q07 : CAREER QUALITY signals (weight 0.25)
  Q08–Q10 : HARD DISQUALIFIER checks (weight 0.20, override to 0.0)
  Q11–Q13 : ROLE FIT signals (weight 0.10)
  Q14–Q15 : AVAILABILITY signals (weight 0.05)

Returns:
  float 0.0–1.0 for regular signals
  float -1.0    for hard disqualifiers (triggers instant elimination)
"""

import numpy as np
import re
from keyword_lists import (
    EMBEDDING_KEYWORDS, VECTOR_DB_KEYWORDS, RANKING_EVAL_KEYWORDS,
    FINETUNING_KEYWORDS, LLM_KEYWORDS, RAG_KEYWORDS, MLOPS_KEYWORDS,
    PYTHON_ENGINEERING_KEYWORDS, IT_SERVICE_FIRMS, PRODUCT_AI_COMPANIES,
    RESEARCH_INSTITUTIONS, ENGINEERING_TITLES, NON_CODING_TITLES,
    CV_SPEECH_KEYWORDS, NLP_IR_KEYWORDS, WRAPPER_ONLY_KEYWORDS,
    ACCEPTABLE_INDIA_CITIES,
)

CURRENT_YEAR = 2025


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def n(row, col, default=0.0):
    val = row.get(col)
    if val is None:
        return default
    try:
        v = float(val)
        return default if (np.isnan(v) or np.isinf(v)) else v
    except:
        return default

def s(row, col):
    val = row.get(col)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip().lower()

def b(row, col):
    val = row.get(col)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, bool):
        return val
    sv = str(val).lower()
    if sv in ('true','1'):
        return True
    if sv in ('false','0'):
        return False
    return None

def keyword_count(text: str, keywords: list) -> int:
    """Count how many keywords from list appear in text."""
    if not text:
        return 0
    return sum(1 for kw in keywords if kw in text)

def keyword_hit(text: str, keywords: list) -> bool:
    """Return True if ANY keyword from list appears in text."""
    if not text:
        return False
    return any(kw in text for kw in keywords)

def get_all_text(row) -> str:
    """
    Concatenate all text fields into one searchable string.
    Lowercase. Used for comprehensive keyword matching.
    """
    fields = [
        s(row, 'skills_all_names'),
        s(row, 'career_all_titles'),
        s(row, 'career_all_descriptions_concat'),
        s(row, 'profile_headline'),
        s(row, 'profile_summary'),
        s(row, 'profile_current_title'),
    ]
    return ' '.join(f for f in fields if f)

def get_description_text(row) -> str:
    """Just work descriptions — used for evidence of actual work done."""
    return ' '.join([
        s(row, 'career_all_descriptions_concat'),
        s(row, 'profile_summary'),
    ])

def clamp(val):
    return float(max(0.0, min(1.0, val)))


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY 1: TECHNICAL DEPTH SIGNALS (Q01–Q04)
# Weight 0.40 — these are the core qualification signals
# ─────────────────────────────────────────────────────────────────────────────

def Q01_embedding_retrieval_depth(row) -> float:
    """
    Does the candidate have real experience with embedding models
    and dense retrieval? This is must-have skill #1 for the role.

    Scoring strategy: keyword count in ALL text fields,
    weighted by where keywords appear.
    Appearing in work descriptions >> appearing only in skills.

    Scoring:
      0 keyword hits anywhere              → 0.0
      1-2 hits in skills only              → 0.15
      1-2 hits in skills + descriptions    → 0.40
      3-5 hits in descriptions             → 0.65
      5+ hits in descriptions              → 0.85
      8+ hits across all text              → 1.0
    """
    all_text = get_all_text(row)
    desc_text = get_description_text(row)
    skills_text = s(row, 'skills_all_names')

    desc_hits = keyword_count(desc_text, EMBEDDING_KEYWORDS)
    skills_hits = keyword_count(skills_text, EMBEDDING_KEYWORDS)
    total_hits = keyword_count(all_text, EMBEDDING_KEYWORDS)

    if total_hits == 0:
        return 0.0
    if total_hits >= 8:
        return 1.0
    if desc_hits >= 5:
        return 0.85
    if desc_hits >= 3:
        return 0.65
    if desc_hits >= 1 and skills_hits >= 1:
        return 0.40
    if skills_hits >= 2:
        return 0.15
    return 0.10


def Q02_vector_search_experience(row) -> float:
    """
    Does the candidate have hands-on experience with vector databases
    or hybrid search systems? Must-have skill #2.

    Same scoring philosophy as Q01 — descriptions carry more weight than skills.

    Additional boost: if skills_has_vector_db flag is TRUE (from Stage 1 parser)
    AND descriptions also show evidence → confidence boost.

    Scoring:
      0 hits                               → 0.0
      flag TRUE + desc hit                 → 0.60
      1-2 desc hits                        → 0.50
      3-5 desc hits                        → 0.75
      5+ desc hits OR 8+ total hits        → 1.0
    """
    all_text = get_all_text(row)
    desc_text = get_description_text(row)
    skills_text = s(row, 'skills_all_names')

    desc_hits = keyword_count(desc_text, VECTOR_DB_KEYWORDS)
    skills_hits = keyword_count(skills_text, VECTOR_DB_KEYWORDS)
    total_hits = keyword_count(all_text, VECTOR_DB_KEYWORDS)
    flag_true = b(row, 'skills_has_vector_db') == True

    if total_hits == 0 and not flag_true:
        return 0.0
    if total_hits >= 8 or desc_hits >= 5:
        return 1.0
    if desc_hits >= 3:
        return 0.75
    if flag_true and desc_hits >= 1:
        return 0.60
    if desc_hits >= 1:
        return 0.50
    if skills_hits >= 2:
        return 0.20
    if flag_true:
        return 0.15
    return 0.05


def Q03_ranking_evaluation_experience(row) -> float:
    """
    Does the candidate have experience with ranking evaluation frameworks?
    NDCG, MRR, MAP, A/B testing for search/retrieval systems.
    Must-have skill #4 (most overlooked — separates junior from senior).

    Scoring:
      0 hits                               → 0.0
      1 metric keyword in descriptions     → 0.35
      2-3 metric keywords in descriptions  → 0.60
      4+ metric keywords                   → 0.80
      Also mentions A/B testing            → +0.10 bonus
      Also mentions LTR or offline eval    → +0.10 bonus
      Max score                            → 1.0
    """
    desc_text = get_description_text(row)
    all_text = get_all_text(row)

    desc_hits = keyword_count(desc_text, RANKING_EVAL_KEYWORDS)
    total_hits = keyword_count(all_text, RANKING_EVAL_KEYWORDS)

    if total_hits == 0:
        return 0.0

    if desc_hits >= 4:
        base = 0.80
    elif desc_hits >= 2:
        base = 0.60
    elif desc_hits >= 1:
        base = 0.35
    else:
        base = 0.10  # only in skills

    # Bonus for A/B testing evidence
    if 'a/b test' in desc_text or 'ab test' in desc_text or 'online eval' in desc_text:
        base = min(1.0, base + 0.10)

    # Bonus for LTR evidence
    ltr_evidence = keyword_hit(desc_text, [
        'learning to rank', 'ltr', 'lambdamart', 'lambdarank', 'xgboost rank'
    ])
    if ltr_evidence:
        base = min(1.0, base + 0.10)

    return clamp(base)


def Q04_finetuning_and_advanced_ml(row) -> float:
    """
    Nice-to-have: fine-tuning, LoRA, RLHF, LTR models.
    This is a differentiator signal — separates strong candidates from adequate ones.
    Not required but heavily rewarded.

    Scoring:
      0 hits                               → 0.0
      1 finetuning keyword in skills       → 0.20
      1-2 finetuning keywords in desc      → 0.45
      3+ finetuning keywords in desc       → 0.70
      Both finetuning AND LTR evidence     → 0.90
    """
    desc_text = get_description_text(row)
    skills_text = s(row, 'skills_all_names')
    all_text = get_all_text(row)

    ft_desc = keyword_count(desc_text, FINETUNING_KEYWORDS)
    ft_skills = keyword_count(skills_text, FINETUNING_KEYWORDS)
    ltr_desc = keyword_hit(desc_text, RANKING_EVAL_KEYWORDS)

    if ft_desc == 0 and ft_skills == 0:
        return 0.0

    if ft_desc >= 3 and ltr_desc:
        return 0.90
    if ft_desc >= 3:
        return 0.70
    if ft_desc >= 1:
        return 0.45
    if ft_skills >= 1:
        return 0.20
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY 2: CAREER QUALITY SIGNALS (Q05–Q07)
# Weight 0.25 — these separate product-company practitioners from consultants
# ─────────────────────────────────────────────────────────────────────────────

def Q05_product_company_experience(row) -> float:
    """
    Has the candidate shipped ML/AI at a PRODUCT company?
    This is the most important career-quality signal for this role.

    Must have at least 1 product company in career history.
    If all companies are IT services → hard disqualifier territory
    (handled in Q09, but Q05 still scores).

    Scoring uses:
      career_has_product_company flag (from Stage 1 parser)
      career_it_service_company_count vs career_total_companies
      presence of known product AI companies in career_all_companies

    Scoring:
      has_product=FALSE                    → 0.0
      has_product=TRUE, all others service → 0.30
      has_product=TRUE, 50%+ product       → 0.60
      known AI product company in history  → 0.80
      current role at product company      → +0.10 bonus
      Max                                  → 1.0
    """
    has_product = b(row, 'career_has_product_company')
    if has_product != True:
        return 0.0

    it_count = n(row, 'career_it_service_company_count')
    total = n(row, 'career_total_companies')
    companies_text = s(row, 'career_all_companies')
    current_industry = s(row, 'career_current_industry')

    if total <= 0:
        return 0.30

    product_ratio = max(0, (total - it_count)) / total
    known_ai = keyword_hit(companies_text, PRODUCT_AI_COMPANIES)
    current_is_product = not keyword_hit(current_industry, ['it services', 'consulting'])

    base = 0.0
    if product_ratio >= 0.8:
        base = 0.75
    elif product_ratio >= 0.5:
        base = 0.60
    elif product_ratio >= 0.25:
        base = 0.40
    else:
        base = 0.30  # has_product=TRUE but barely

    if known_ai:
        base = min(1.0, base + 0.15)
    if current_is_product:
        base = min(1.0, base + 0.10)

    return clamp(base)


def Q06_yoe_fit(row) -> float:
    """
    Years of experience fit for the role: target 4–9 years.
    Hard disqualifier ranges: <3 or >14.
    Soft penalty zones: 3–4 (too junior) and 9–12 (possibly over-qualified).

    Scoring curve:
      YOE < 3   → -1.0 (hard disqualifier via D8)
      YOE 3–4   → 0.30 (borderline junior)
      YOE 4–5   → 0.70 (lower end of target)
      YOE 5–9   → 1.00 (sweet spot)
      YOE 9–12  → 0.70 (senior, slightly above target)
      YOE 12–14 → 0.40 (likely over-experienced / too expensive)
      YOE > 14  → -1.0 (hard disqualifier via D8)
    """
    yoe = n(row, 'profile_years_of_experience', default=np.nan)
    if np.isnan(yoe):
        return 0.30  # missing data — don't disqualify but penalize

    if yoe < 3 or yoe > 14:
        return -1.0  # Hard disqualifier
    if 5.0 <= yoe <= 9.0:
        return 1.0
    if 4.0 <= yoe < 5.0:
        return 0.70
    if 3.0 <= yoe < 4.0:
        return 0.30
    if 9.0 < yoe <= 12.0:
        return 0.70
    if 12.0 < yoe <= 14.0:
        return 0.40
    return 0.20


def Q07_engineering_title_fit(row) -> float:
    """
    Is the candidate's career trajectory that of a hands-on engineer?
    We check current title AND career title history.

    Signal logic:
      1. Current title must be coding/engineering oriented
      2. Career title history should not be predominantly management
      3. ANY non-coding title in last 18 months is a soft penalty
         (founding team needs immediate code contribution)

    Scoring:
      Current title is non-coding AND recent              → 0.10
      Current title is non-coding, rest engineering       → 0.35
      Current title is engineering                        → 0.65
      All titles are engineering titles                   → 0.85
      Titles include search/ranking/NLP specific          → 1.0
    """
    current_title = s(row, 'profile_current_title')
    all_titles = s(row, 'career_all_titles')
    all_text = current_title + ' ' + all_titles

    # Check for NLP/Search/Ranking specialist titles — highest value
    specialist_titles = [
        'search engineer', 'ranking engineer', 'retrieval engineer',
        'nlp engineer', 'applied ml', 'applied scientist',
        'machine learning engineer', 'ml engineer', 'ai engineer',
        'recommendation', 'relevance engineer',
    ]
    is_specialist = keyword_hit(all_text, specialist_titles)

    current_non_coding = keyword_hit(current_title, NON_CODING_TITLES)
    current_engineering = keyword_hit(current_title, ENGINEERING_TITLES)

    # Count management vs engineering in full career
    mgmt_count = keyword_count(all_titles, NON_CODING_TITLES)
    eng_count = keyword_count(all_titles, ENGINEERING_TITLES)

    if is_specialist:
        return 1.0
    if current_non_coding and mgmt_count > eng_count:
        return 0.10  # Predominantly management career
    if current_non_coding:
        return 0.35  # Currently management but was engineer
    if current_engineering and eng_count > mgmt_count:
        return 0.85
    if current_engineering:
        return 0.65
    return 0.40  # Unknown title, moderate score


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY 3: HARD DISQUALIFIER CHECKS (Q08–Q10)
# Weight 0.20 — any return of -1.0 eliminates the candidate
# ─────────────────────────────────────────────────────────────────────────────

def Q08_consulting_only_disqualifier(row) -> float:
    """
    D1: Entire career in IT services/consulting.
    Must have at least ONE product company to qualify.

    Logic:
      career_has_product_company = FALSE     → -1.0 (hard disqualify)
      career_it_service_count = total_count  → -1.0
      career_has_service_company TRUE but has product too → 0.60 (penalised but OK)
      Never worked at any service firm       → 1.0

    Note: Q05 also checks product experience. Q08 is the HARD version.
    If Q05 > 0, Q08 should return a positive score (not disqualify).
    Q08 only fires -1.0 when career_has_product_company is definitely FALSE.
    """
    has_product = b(row, 'career_has_product_company')
    has_service = b(row, 'career_has_service_company')
    it_count = n(row, 'career_it_service_company_count')
    total = n(row, 'career_total_companies')

    if has_product == False:
        return -1.0  # Hard disqualifier

    if total > 0 and it_count >= total:
        return -1.0  # All companies are IT services

    if has_service == True:
        return 0.60  # Has both product and service experience
    return 1.0


def Q09_cv_speech_without_nlp_disqualifier(row) -> float:
    """
    D5: Primary domain is CV/Speech/Robotics with NO NLP/IR experience.
    The role needs NLP/retrieval, not vision or speech.

    If CV/speech keywords dominate AND no NLP/IR keywords → disqualify.
    If they have BOTH CV and NLP experience → penalise but allow.

    Logic:
      cv_speech_count > 5 AND nlp_ir_count = 0  → -1.0 (hard disqualify)
      cv_speech_count > 5 AND nlp_ir_count < 2  → 0.20 (heavy penalty)
      cv_speech_count > 0 AND nlp_ir_count >= 3 → 0.65 (both domains, NLP leads)
      cv_speech_count = 0 AND nlp_ir_count > 0  → 1.0 (pure NLP/IR — ideal)
      Neither domain                             → 0.50 (neutral)
    """
    all_text = get_all_text(row)
    desc_text = get_description_text(row)

    cv_count = keyword_count(all_text, CV_SPEECH_KEYWORDS)
    nlp_count = keyword_count(all_text, NLP_IR_KEYWORDS)
    cv_desc = keyword_count(desc_text, CV_SPEECH_KEYWORDS)
    nlp_desc = keyword_count(desc_text, NLP_IR_KEYWORDS)

    if cv_desc > 5 and nlp_desc == 0:
        return -1.0  # Hard disqualifier
    if cv_desc > 3 and nlp_desc < 2:
        return 0.20
    if cv_count > 0 and nlp_count >= 3:
        return 0.65
    if cv_count == 0 and nlp_count > 0:
        return 1.0
    if nlp_count > 0:
        return 0.70
    return 0.50  # No domain signal — neutral


def Q10_toy_wrapper_only_disqualifier(row) -> float:
    """
    D3: AI experience consists ONLY of post-2023 LangChain/OpenAI wrapper work
    without any pre-LLM ML/retrieval foundations.

    This is the hardest signal to detect from text alone.
    Proxy: if ALL of these are true simultaneously:
      a) Has LLM/RAG keywords in descriptions
      b) Has ZERO embedding/vector/ranking keywords in descriptions
      c) Has ZERO MLOps/production ML keywords in descriptions
      d) All AI work described sounds recent/surface-level

    Scoring:
      All conditions met → -1.0 (no ML foundations, just API calling)
      Conditions a+b+c but some production evidence → 0.20
      Has embeddings OR vector DB OR ranking eval → 1.0 (not a wrapper-only)
      No AI work at all → 0.50 (neutral — will be caught by Q01/Q02)
    """
    desc_text = get_description_text(row)

    has_llm_work = keyword_hit(desc_text, LLM_KEYWORDS)
    has_embedding = keyword_hit(desc_text, EMBEDDING_KEYWORDS)
    has_vector_db = keyword_hit(desc_text, VECTOR_DB_KEYWORDS)
    has_ranking = keyword_hit(desc_text, RANKING_EVAL_KEYWORDS)
    has_mlops = keyword_hit(desc_text, MLOPS_KEYWORDS)
    has_wrapper = keyword_hit(desc_text, WRAPPER_ONLY_KEYWORDS)

    # Has foundational ML skills → definitely not wrapper-only
    if has_embedding or has_vector_db or has_ranking:
        return 1.0

    # Has LLM work but NO foundations and wrapper language detected
    if has_llm_work and not has_embedding and not has_vector_db and not has_ranking:
        if has_wrapper:
            return -1.0  # Explicit wrapper-only language + no foundations
        if not has_mlops:
            return 0.20  # Likely surface-level, no production ML evidence
        return 0.40  # Has MLOps but still no retrieval depth

    # No AI work at all in descriptions
    if not has_llm_work:
        return 0.50

    return 0.60


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY 4: ROLE FIT SIGNALS (Q11–Q13)
# Weight 0.10 — contextual fit, not core technical
# ─────────────────────────────────────────────────────────────────────────────

def Q11_education_and_branch_fit(row) -> float:
    """
    Education tier + branch fit for the role.
    For a Senior AI Engineer, education matters less than work evidence,
    but extreme cases (MBA only, non-circuital with no CS exposure) penalise.

    Rules from domain expert:
      tier_1 + CSE/AI/Math → 1.0
      tier_1 + EE/ECE      → 0.85
      tier_1 + other       → 0.70 (pedigree compensates)
      tier_2 + CSE         → 0.75
      tier_2 + EE/ECE      → 0.60
      tier_2 + non-circuital → 0.35
      tier_3 + CSE + cgpa>=9 → 0.60
      tier_3 + CSE + cgpa<9  → 0.40
      tier_3 + non-CSE       → 0.20
      tier_4                 → 0.15 (very strong portfolio needed to compensate)
      MBA/Commerce/non-STEM  → 0.05

    Note: Senior roles — work experience outweighs education by ~4:1.
    """
    tier = s(row, 'edu_primary_tier')
    field = s(row, 'edu_primary_field')
    cgpa = n(row, 'cgpa_numeric', default=np.nan)

    CSE_FIELDS = ['computer science','computer engineering','information technology',
                  'artificial intelligence','machine learning','data science',
                  'software engineering']
    EE_FIELDS = ['electrical','electronics','telecommunication']
    NON_STEM = ['commerce','mba','law','arts','management','business']

    is_cse = any(f in field for f in CSE_FIELDS)
    is_ee = any(f in field for f in EE_FIELDS)
    is_non_stem = any(f in field for f in NON_STEM)

    if is_non_stem:
        return 0.05

    if tier == 'tier_1':
        if is_cse:
            return 1.0
        if is_ee:
            return 0.85
        return 0.70

    if tier == 'tier_2':
        if is_cse:
            return 0.75
        if is_ee:
            return 0.60
        return 0.35

    if tier == 'tier_3':
        if is_cse:
            return 0.60 if (np.isnan(cgpa) or cgpa >= 9.0) else 0.40
        return 0.20

    if tier == 'tier_4':
        return 0.15

    return 0.40  # Unknown tier — neutral


def Q12_python_and_coding_strength(row) -> float:
    """
    Python proficiency + evidence of real software engineering.
    For a founding team AI engineer, code quality matters enormously.

    Signals used:
      skills_has_python flag
      keyword evidence in descriptions
      github_activity_score
      skill_assessment_avg_score (if available)

    Scoring:
      No Python evidence anywhere                      → 0.0
      Python in skills only, no desc evidence          → 0.20
      Python in descriptions, no github                → 0.45
      Python in descriptions + github score >= 40      → 0.70
      Python + github >= 60 + engineering descriptions → 0.85
      Python + github >= 80 OR assessment >= 70        → 1.0
    """
    has_python_flag = b(row, 'skills_has_python') == True
    desc_text = get_description_text(row)
    python_in_desc = keyword_hit(desc_text, ['python', 'pyspark', 'pytorch', 'tensorflow'])
    github = n(row, 'sig_github_activity_score', default=np.nan)
    assessment = n(row, 'sig_skill_assessment_avg_score', default=np.nan)

    if not has_python_flag and not python_in_desc:
        return 0.0

    # Assessment overrides everything if available
    if not np.isnan(assessment) and assessment >= 70:
        return 1.0

    if np.isnan(github):
        if python_in_desc:
            return 0.45
        return 0.20

    if github >= 80:
        return 1.0
    if github >= 60 and python_in_desc:
        return 0.85
    if github >= 40 and python_in_desc:
        return 0.70
    if github >= 20 and python_in_desc:
        return 0.55
    if python_in_desc:
        return 0.45
    return 0.20


def Q13_production_ml_deployment(row) -> float:
    """
    Evidence of deploying ML systems to production, not just research/notebooks.
    This separates applied engineers from researchers and Kaggle competitors.

    Signals:
      MLOps keywords in descriptions
      Production/deployment language in descriptions
      GitHub activity (active coder who ships things)
      Company type (product company = likely production deployment)

    Scoring:
      No production evidence                           → 0.10
      MLOps keywords OR deployment language in desc    → 0.45
      MLOps + product company                          → 0.65
      MLOps + product + github >= 30                  → 0.80
      Explicit production ML scale mentioned           → 1.0
    """
    desc_text = get_description_text(row)
    has_mlops = keyword_hit(desc_text, MLOPS_KEYWORDS)
    has_product = b(row, 'career_has_product_company') == True
    github = n(row, 'sig_github_activity_score', default=np.nan)

    PRODUCTION_LANGUAGE = [
        'production', 'deploy', 'shipped', 'serving', 'inference',
        'real users', 'live system', 'online system', 'latency',
        'throughput', 'million requests', 'billion', 'at scale',
        'microservice', 'api endpoint', 'streaming pipeline',
        'real-time', 'low latency', 'high availability',
    ]
    has_prod_lang = keyword_hit(desc_text, PRODUCTION_LANGUAGE)

    if not has_mlops and not has_prod_lang:
        return 0.10

    if has_mlops and has_product and not np.isnan(github) and github >= 30:
        return 0.80
    if has_mlops and has_product:
        return 0.65
    if has_mlops or has_prod_lang:
        return 0.45

    return 0.20


# ─────────────────────────────────────────────────────────────────────────────
# FAMILY 5: AVAILABILITY SIGNALS (Q14–Q15)
# Weight 0.05 — final tiebreaker, not core qualification
# ─────────────────────────────────────────────────────────────────────────────

def Q14_location_and_relocation_fit(row) -> float:
    """
    Role is Pune/Noida. Candidate must be India-based or willing to relocate.
    From EDA: 24,887 non-India candidates (24.9%). 17,756 have location problem.

    Logic:
      India-based in Pune/Noida/Delhi/Hyderabad/Mumbai/Bangalore → 1.0
      India-based elsewhere + willing_to_relocate=TRUE           → 0.80
      India-based anywhere + willing_to_relocate=FALSE           → 0.60
      Not India + willing_to_relocate=TRUE                       → 0.30
      Not India + willing_to_relocate=FALSE                      → -1.0 (D7)
    """
    country = s(row, 'profile_country')
    location = s(row, 'profile_location')
    willing = b(row, 'sig_willing_to_relocate')

    is_india = 'india' in country
    in_acceptable_city = keyword_hit(location, ACCEPTABLE_INDIA_CITIES)

    if not is_india:
        if willing == True:
            return 0.30
        return -1.0  # Hard disqualifier: abroad + won't relocate

    # India-based
    if in_acceptable_city:
        return 1.0
    if willing == True:
        return 0.80
    return 0.60  # India but different city, not stated willing to relocate


def Q15_active_and_reachable(row) -> float:
    """
    Is the candidate active enough to actually respond to outreach?
    From EDA: inactive 180+ days = 26,932 candidates.

    This is a TIEBREAKER signal at the top of the rankings.
    A highly qualified but ghost candidate ranks below a slightly less
    qualified but active candidate.

    Scoring:
      inactive > 180 days + response_rate < 0.10 → 0.0 (unreachable)
      inactive > 180 days                         → 0.15
      inactive 90-180 days                        → 0.40
      inactive 30-90 days                         → 0.65
      inactive <= 30 days + open_to_work=TRUE     → 0.90
      inactive <= 30 days + open_to_work=TRUE
        + response_rate >= 0.60                   → 1.0
    """
    inactive = n(row, 'sig_days_since_last_active', default=np.nan)
    rrr = n(row, 'sig_recruiter_response_rate', default=np.nan)
    open_work = b(row, 'sig_open_to_work')

    if np.isnan(inactive):
        return 0.40  # No data — neutral

    if inactive > 180 and (not np.isnan(rrr) and rrr < 0.10):
        return 0.0  # Unreachable — ghost profile

    if inactive > 180:
        return 0.15
    if inactive > 90:
        return 0.40
    if inactive > 30:
        return 0.65

    # Active in last 30 days
    base = 0.75
    if open_work == True:
        base = 0.90
    if not np.isnan(rrr) and rrr >= 0.60:
        base = min(1.0, base + 0.10)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

ALL_Q_SIGNALS = [
    # Family 1: Technical Depth (weight 0.40)
    ('Q01', Q01_embedding_retrieval_depth,         'TECH',         0.40 / 4),
    ('Q02', Q02_vector_search_experience,          'TECH',         0.40 / 4),
    ('Q03', Q03_ranking_evaluation_experience,     'TECH',         0.40 / 4),
    ('Q04', Q04_finetuning_and_advanced_ml,        'TECH',         0.40 / 4),

    # Family 2: Career Quality (weight 0.25)
    ('Q05', Q05_product_company_experience,        'CAREER',       0.25 / 3),
    ('Q06', Q06_yoe_fit,                           'CAREER',       0.25 / 3),
    ('Q07', Q07_engineering_title_fit,             'CAREER',       0.25 / 3),

    # Family 3: Hard Disqualifiers (weight 0.20)
    ('Q08', Q08_consulting_only_disqualifier,      'DISQUALIFIER', 0.20 / 3),
    ('Q09', Q09_cv_speech_without_nlp_disqualifier,'DISQUALIFIER', 0.20 / 3),
    ('Q10', Q10_toy_wrapper_only_disqualifier,     'DISQUALIFIER', 0.20 / 3),

    # Family 4: Role Fit (weight 0.10)
    ('Q11', Q11_education_and_branch_fit,          'ROLE_FIT',     0.10 / 3),
    ('Q12', Q12_python_and_coding_strength,        'ROLE_FIT',     0.10 / 3),
    ('Q13', Q13_production_ml_deployment,          'ROLE_FIT',     0.10 / 3),

    # Family 5: Availability (weight 0.05)
    ('Q14', Q14_location_and_relocation_fit,       'AVAILABILITY', 0.05 / 2),
    ('Q15', Q15_active_and_reachable,              'AVAILABILITY', 0.05 / 2),
]

# Signals that can return -1.0 (hard disqualifiers)
HARD_DISQUALIFIER_SIGNALS = {'Q06', 'Q08', 'Q09', 'Q10', 'Q14'}
