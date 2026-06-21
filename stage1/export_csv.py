"""
export_csv.py

Flattens every candidate from candidates.jsonl into a single CSV row.

Design rules:
  - One row per candidate. Always.
  - Nested arrays (skills, career_history, education) are summarized into
    scalar columns PLUS preserved as pipe-separated raw strings so the
    analyst can inspect the originals.
  - No data is thrown away. If a field is complex, it appears TWICE:
    once as a computed scalar summary, once as a raw string dump.
  - All column names are lowercase with underscores. No spaces.
  - Missing values are empty string "". Never None, never NaN in strings.

Run:
  python export_csv.py                  # full 100k run
  python export_csv.py --sample         # 50-candidate dev run
  python export_csv.py --limit 1000     # first N candidates
"""

import os
import sys
import csv
import orjson
import math
from pathlib import Path
from tqdm import tqdm
from datetime import datetime, date

# Ensure we are in the correct directory
os.chdir(Path(__file__).resolve().parent)

CURRENT_YEAR = 2026
CURRENT_DATE = date(2026, 6, 19)
OUTPUT_PATH = "candidates_flat.csv"


# ─────────────────────────────────────────────────────────────────────────────
# SAFE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def s(val, default=""):
    """Return val as stripped string, or default if None/empty."""
    if val is None:
        return default
    result = str(val).strip()
    return result if result else default


def f(val, default=""):
    """Return val as float string rounded to 2 dp, or default."""
    if val is None or val == "":
        return default
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return default
        return str(round(v, 2))
    except (TypeError, ValueError):
        return default


def i(val, default=""):
    """Return val as int string, or default."""
    if val is None or val == "":
        return default
    try:
        return str(int(float(val)))
    except (TypeError, ValueError):
        return default


def b(val, default=""):
    """Return val as TRUE/FALSE string, or default."""
    if val is None:
        return default
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    sv = str(val).strip().lower()
    if sv in ("true", "1", "yes"):
        return "TRUE"
    if sv in ("false", "0", "no"):
        return "FALSE"
    return default


def safe_date_str(val, default=""):
    """Parse any date string and return YYYY-MM-DD, or default."""
    if not val:
        return default
    sv = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(sv[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return sv[:10] if len(sv) >= 10 else default


def days_since(date_str: str) -> str:
    """Return number of days between date_str and CURRENT_DATE as string."""
    ds = safe_date_str(date_str)
    if not ds:
        return ""
    try:
        d = datetime.strptime(ds, "%Y-%m-%d").date()
        return str((CURRENT_DATE - d).days)
    except Exception:
        return ""


def pipe(lst: list) -> str:
    """Join a list of strings with pipe separator."""
    return " | ".join(str(x) for x in lst if x is not None and str(x).strip())


# ─────────────────────────────────────────────────────────────────────────────
# EDUCATION EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_education(edu_list: list) -> dict:
    """
    Extract education fields. We take the HIGHEST degree entry
    (latest end_year) as the primary education record.
    All entries are also preserved as raw strings.
    """
    if not edu_list or not isinstance(edu_list, list):
        return {
            "edu_primary_institution": "",
            "edu_primary_degree": "",
            "edu_primary_field": "",
            "edu_primary_start_year": "",
            "edu_primary_end_year": "",
            "edu_primary_grade": "",
            "edu_primary_tier": "",
            "edu_total_degrees": "0",
            "edu_all_institutions": "",
            "edu_all_degrees": "",
            "edu_all_fields": "",
            "edu_all_tiers": "",
            "edu_all_grades": "",
        }

    # Sort by end_year descending to get most recent/highest degree first
    def sort_key(e):
        try:
            return int(e.get("end_year") or 0)
        except (TypeError, ValueError):
            return 0

    sorted_edu = sorted(edu_list, key=sort_key, reverse=True)
    primary = sorted_edu[0] if sorted_edu else {}

    return {
        "edu_primary_institution": s(primary.get("institution")),
        "edu_primary_degree": s(primary.get("degree")),
        "edu_primary_field": s(primary.get("field_of_study")),
        "edu_primary_start_year": i(primary.get("start_year")),
        "edu_primary_end_year": i(primary.get("end_year")),
        "edu_primary_grade": s(primary.get("grade")),
        "edu_primary_tier": s(primary.get("tier")),
        "edu_total_degrees": str(len(edu_list)),
        "edu_all_institutions": pipe([s(e.get("institution")) for e in sorted_edu]),
        "edu_all_degrees": pipe([s(e.get("degree")) for e in sorted_edu]),
        "edu_all_fields": pipe([s(e.get("field_of_study")) for e in sorted_edu]),
        "edu_all_tiers": pipe([s(e.get("tier")) for e in sorted_edu]),
        "edu_all_grades": pipe([s(e.get("grade")) for e in sorted_edu]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SKILLS EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_skills(skills_list: list) -> dict:
    """
    Skills are extracted at multiple levels:
      - Count summaries by proficiency level
      - Top skills by endorsement count
      - Total endorsements, avg duration
      - Full raw dump as pipe-separated strings for manual inspection
    """
    if not skills_list or not isinstance(skills_list, list):
        return {
            "skills_total_count": "0",
            "skills_beginner_count": "",
            "skills_intermediate_count": "",
            "skills_advanced_count": "",
            "skills_expert_count": "",
            "skills_total_endorsements": "",
            "skills_avg_duration_months": "",
            "skills_max_duration_months": "",
            "skills_top3_by_endorsements": "",
            "skills_advanced_or_expert_names": "",
            "skills_all_names": "",
            "skills_all_proficiencies": "",
            "skills_all_endorsements": "",
            "skills_all_durations_months": "",
            "skills_has_llm": "",
            "skills_has_rag": "",
            "skills_has_vector_db": "",
            "skills_has_python": "",
            "skills_has_mlops": "",
        }

    total = len(skills_list)
    beginner = sum(1 for s_ in skills_list if (s_.get("proficiency") or "").lower() == "beginner")
    intermediate = sum(1 for s_ in skills_list if (s_.get("proficiency") or "").lower() == "intermediate")
    advanced = sum(1 for s_ in skills_list if (s_.get("proficiency") or "").lower() == "advanced")
    expert = sum(1 for s_ in skills_list if (s_.get("proficiency") or "").lower() == "expert")

    endorsements = []
    durations = []
    for sk in skills_list:
        try:
            endorsements.append(int(sk.get("endorsements") or 0))
        except (TypeError, ValueError):
            endorsements.append(0)
        try:
            durations.append(int(sk.get("duration_months") or 0))
        except (TypeError, ValueError):
            durations.append(0)

    total_endorsements = sum(endorsements)
    avg_duration = round(sum(durations) / len(durations), 1) if durations else 0
    max_duration = max(durations) if durations else 0

    # Top 3 skills by endorsement count
    indexed = sorted(
        zip(skills_list, endorsements),
        key=lambda x: x[1],
        reverse=True
    )
    top3 = pipe([
        f"{s_.get('name', '')}({end})"
        for s_, end in indexed[:3]
    ])

    # Advanced/expert skill names
    adv_expert_names = pipe([
        s_.get("name", "")
        for s_ in skills_list
        if (s_.get("proficiency") or "").lower() in ("advanced", "expert")
    ])

    # Keyword presence flags (for downstream use)
    all_names_lower = " ".join(
        (s_.get("name") or "").lower() for s_ in skills_list
    )

    llm_keywords = ["llm", "large language", "gpt", "claude", "gemini",
                    "fine-tun", "finetuning", "instruction tuning", "lora", "qlora",
                    "rlhf", "peft", "transformers", "bert", "t5"]
    rag_keywords = ["rag", "retrieval", "retrieval-augmented", "langchain",
                    "llamaindex", "llama_index", "semantic search", "hybrid search"]
    vector_keywords = ["vector", "pinecone", "weaviate", "qdrant", "chroma",
                       "milvus", "faiss", "pgvector", "embedding store"]
    python_keywords = ["python", "pyspark", "pytorch", "tensorflow"]
    mlops_keywords = ["mlflow", "mlops", "weights & biases", "wandb", "bentoml",
                      "ray", "triton", "kubeflow", "sagemaker", "vertex ai",
                      "model serving", "inference", "docker", "kubernetes"]

    def has_keyword(text, keywords):
        return "TRUE" if any(kw in text for kw in keywords) else "FALSE"

    return {
        "skills_total_count": str(total),
        "skills_beginner_count": str(beginner),
        "skills_intermediate_count": str(intermediate),
        "skills_advanced_count": str(advanced),
        "skills_expert_count": str(expert),
        "skills_total_endorsements": str(total_endorsements),
        "skills_avg_duration_months": str(avg_duration),
        "skills_max_duration_months": str(max_duration),
        "skills_top3_by_endorsements": top3,
        "skills_advanced_or_expert_names": adv_expert_names,
        "skills_all_names": pipe([s_.get("name", "") for s_ in skills_list]),
        "skills_all_proficiencies": pipe([s_.get("proficiency", "") for s_ in skills_list]),
        "skills_all_endorsements": pipe([str(e) for e in endorsements]),
        "skills_all_durations_months": pipe([str(d) for d in durations]),
        "skills_has_llm": has_keyword(all_names_lower, llm_keywords),
        "skills_has_rag": has_keyword(all_names_lower, rag_keywords),
        "skills_has_vector_db": has_keyword(all_names_lower, vector_keywords),
        "skills_has_python": has_keyword(all_names_lower, python_keywords),
        "skills_has_mlops": has_keyword(all_names_lower, mlops_keywords),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CAREER HISTORY EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_career(career_list: list) -> dict:
    """
    Career history extraction:
      - Total companies, total months, current job details
      - Company size, industry distributions
      - Tenure per role, gaps between roles
      - Full raw dump for manual inspection
    """
    if not career_list or not isinstance(career_list, list):
        return {
            "career_total_companies": "0",
            "career_total_months": "",
            "career_current_company": "",
            "career_current_title": "",
            "career_current_industry": "",
            "career_current_company_size": "",
            "career_current_duration_months": "",
            "career_avg_tenure_months": "",
            "career_max_tenure_months": "",
            "career_min_tenure_months": "",
            "career_all_companies": "",
            "career_all_titles": "",
            "career_all_industries": "",
            "career_all_company_sizes": "",
            "career_all_durations_months": "",
            "career_all_start_dates": "",
            "career_all_end_dates": "",
            "career_has_product_company": "",
            "career_has_service_company": "",
            "career_has_startup": "",
            "career_it_service_company_count": "",
            "career_all_descriptions_concat": "",
        }

    total = len(career_list)
    durations = []
    current_job = None

    companies = []
    titles = []
    industries = []
    company_sizes = []
    all_durations = []
    start_dates = []
    end_dates = []
    descriptions = []

    it_service_keywords = [
        "tcs", "tata consultancy", "infosys", "wipro", "hcl", "tech mahindra",
        "mindtree", "mphasis", "accenture", "capgemini", "cognizant", "ibm",
        "l&t infotech", "ltimindtree", "hexaware", "niit technologies",
        "zensar", "mastech", "kpit", "cyient", "birlasoft", "sonata software",
        "it services", "consulting", "outsourcing"
    ]
    product_company_indicators = [
        "product", "saas", "startup", "fintech", "healthtech", "edtech",
        "ecommerce", "e-commerce", "platform", "software company"
    ]
    service_indicators = ["it services", "consulting", "outsourcing", "bpo", "staffing"]

    it_service_count = 0
    has_product = False
    has_service = False
    has_startup = False

    for job in career_list:
        company = s(job.get("company"))
        title = s(job.get("title"))
        industry = s(job.get("industry", ""))
        company_size = s(job.get("company_size", ""))
        duration = job.get("duration_months")
        is_current = job.get("is_current", False)
        start = safe_date_str(job.get("start_date"))
        end = safe_date_str(job.get("end_date")) if job.get("end_date") else "current"
        desc = s(job.get("description", ""))

        companies.append(company)
        titles.append(title)
        industries.append(industry)
        company_sizes.append(company_size)
        start_dates.append(start)
        end_dates.append(end)
        descriptions.append(desc)

        try:
            dur = int(duration or 0)
            durations.append(dur)
            all_durations.append(str(dur))
        except (TypeError, ValueError):
            all_durations.append("")

        if is_current or (not job.get("end_date")):
            current_job = job

        # Company type classification
        company_lower = company.lower()
        industry_lower = industry.lower()
        combined = company_lower + " " + industry_lower

        if any(kw in company_lower for kw in it_service_keywords):
            it_service_count += 1
            has_service = True
        elif any(kw in combined for kw in service_indicators):
            has_service = True
        
        if any(kw in combined for kw in product_company_indicators):
            if "paper" not in combined:
                has_product = True
        
        if "startup" in combined or (company_size and company_size in ("1-10", "11-50", "51-200")):
            has_startup = True

    total_months = sum(durations)
    avg_tenure = round(total_months / len(durations), 1) if durations else 0

    current = current_job or (career_list[0] if career_list else {})

    return {
        "career_total_companies": str(total),
        "career_total_months": str(total_months),
        "career_current_company": s(current.get("company")),
        "career_current_title": s(current.get("title")),
        "career_current_industry": s(current.get("industry", "")),
        "career_current_company_size": s(current.get("company_size", "")),
        "career_current_duration_months": i(current.get("duration_months")),
        "career_avg_tenure_months": str(avg_tenure),
        "career_max_tenure_months": str(max(durations)) if durations else "",
        "career_min_tenure_months": str(min(durations)) if durations else "",
        "career_all_companies": pipe(companies),
        "career_all_titles": pipe(titles),
        "career_all_industries": pipe(industries),
        "career_all_company_sizes": pipe(company_sizes),
        "career_all_durations_months": pipe(all_durations),
        "career_all_start_dates": pipe(start_dates),
        "career_all_end_dates": pipe(end_dates),
        "career_has_product_company": "TRUE" if has_product else "FALSE",
        "career_has_service_company": "TRUE" if has_service else "FALSE",
        "career_has_startup": "TRUE" if has_startup else "FALSE",
        "career_it_service_company_count": str(it_service_count),
        "career_all_descriptions_concat": " ||| ".join(d for d in descriptions if d),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIGNALS EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_signals(signals: dict) -> dict:
    """
    Flatten all redrob_signals fields.
    Includes computed fields like days_since_last_active.
    Skill assessment scores are preserved both as individual columns
    and as a raw dump string.
    """
    if not signals or not isinstance(signals, dict):
        empty = {
            "sig_profile_completeness": "",
            "sig_signup_date": "",
            "sig_last_active_date": "",
            "sig_days_since_last_active": "",
            "sig_days_since_signup": "",
            "sig_open_to_work": "",
            "sig_profile_views_30d": "",
            "sig_applications_30d": "",
            "sig_recruiter_response_rate": "",
            "sig_avg_response_time_hours": "",
            "sig_connection_count": "",
            "sig_endorsements_received": "",
            "sig_notice_period_days": "",
            "sig_salary_min_inr_lpa": "",
            "sig_salary_max_inr_lpa": "",
            "sig_salary_midpoint_inr_lpa": "",
            "sig_preferred_work_mode": "",
            "sig_willing_to_relocate": "",
            "sig_github_activity_score": "",
            "sig_search_appearance_30d": "",
            "sig_saved_by_recruiters_30d": "",
            "sig_interview_completion_rate": "",
            "sig_offer_acceptance_rate": "",
            "sig_verified_email": "",
            "sig_verified_phone": "",
            "sig_linkedin_connected": "",
            "sig_skill_assessment_count": "",
            "sig_skill_assessment_avg_score": "",
            "sig_skill_assessment_max_score": "",
            "sig_skill_assessment_min_score": "",
            "sig_skill_assessment_all": "",
        }
        return empty

    last_active = safe_date_str(signals.get("last_active_date"))
    signup = safe_date_str(signals.get("signup_date"))

    salary_range = signals.get("expected_salary_range_inr_lpa") or {}
    sal_min = f(salary_range.get("min"))
    sal_max = f(salary_range.get("max"))
    sal_mid = ""
    try:
        sal_mid = str(round((float(sal_min) + float(sal_max)) / 2, 2))
    except (TypeError, ValueError):
        pass

    # Skill assessment scores
    assessment = signals.get("skill_assessment_scores") or {}
    assessment_scores = []
    assessment_parts = []
    if isinstance(assessment, dict):
        for skill_name, score in assessment.items():
            try:
                sc = float(score)
                assessment_scores.append(sc)
                assessment_parts.append(f"{skill_name}:{round(sc,1)}")
            except (TypeError, ValueError):
                assessment_parts.append(f"{skill_name}:?")

    avg_assessment = round(sum(assessment_scores) / len(assessment_scores), 2) if assessment_scores else ""
    max_assessment = round(max(assessment_scores), 2) if assessment_scores else ""
    min_assessment = round(min(assessment_scores), 2) if assessment_scores else ""

    return {
        "sig_profile_completeness": f(signals.get("profile_completeness_score")),
        "sig_signup_date": signup,
        "sig_last_active_date": last_active,
        "sig_days_since_last_active": days_since(last_active),
        "sig_days_since_signup": days_since(signup),
        "sig_open_to_work": b(signals.get("open_to_work_flag")),
        "sig_profile_views_30d": i(signals.get("profile_views_received_30d")),
        "sig_applications_30d": i(signals.get("applications_submitted_30d")),
        "sig_recruiter_response_rate": f(signals.get("recruiter_response_rate")),
        "sig_avg_response_time_hours": f(signals.get("avg_response_time_hours")),
        "sig_connection_count": i(signals.get("connection_count")),
        "sig_endorsements_received": i(signals.get("endorsements_received")),
        "sig_notice_period_days": i(signals.get("notice_period_days")),
        "sig_salary_min_inr_lpa": sal_min,
        "sig_salary_max_inr_lpa": sal_max,
        "sig_salary_midpoint_inr_lpa": sal_mid,
        "sig_preferred_work_mode": s(signals.get("preferred_work_mode")),
        "sig_willing_to_relocate": b(signals.get("willing_to_relocate")),
        "sig_github_activity_score": f(signals.get("github_activity_score")),
        "sig_search_appearance_30d": i(signals.get("search_appearance_30d")),
        "sig_saved_by_recruiters_30d": i(signals.get("saved_by_recruiters_30d")),
        "sig_interview_completion_rate": f(signals.get("interview_completion_rate")),
        "sig_offer_acceptance_rate": f(signals.get("offer_acceptance_rate")),
        "sig_verified_email": b(signals.get("verified_email")),
        "sig_verified_phone": b(signals.get("verified_phone")),
        "sig_linkedin_connected": b(signals.get("linkedin_connected")),
        "sig_skill_assessment_count": str(len(assessment_scores)),
        "sig_skill_assessment_avg_score": str(avg_assessment) if avg_assessment != "" else "",
        "sig_skill_assessment_max_score": str(max_assessment) if max_assessment != "" else "",
        "sig_skill_assessment_min_score": str(min_assessment) if min_assessment != "" else "",
        "sig_skill_assessment_all": pipe(assessment_parts),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CERTIFICATIONS + LANGUAGES
# ─────────────────────────────────────────────────────────────────────────────

def extract_certifications(cert_list: list) -> dict:
    if not cert_list or not isinstance(cert_list, list):
        return {"cert_count": "0", "cert_all": ""}
    names = [s(c.get("name") or c.get("title") or str(c)) for c in cert_list if c]
    return {
        "cert_count": str(len(cert_list)),
        "cert_all": pipe(names),
    }


def extract_languages(lang_list: list) -> dict:
    if not lang_list or not isinstance(lang_list, list):
        return {"lang_count": "0", "lang_all": ""}
    parts = [
        f"{s(l.get('language'))}({s(l.get('proficiency'))})"
        for l in lang_list if isinstance(l, dict)
    ]
    return {
        "lang_count": str(len(lang_list)),
        "lang_all": pipe(parts),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MASTER FLATTENER
# ─────────────────────────────────────────────────────────────────────────────

def flatten_candidate(c: dict) -> dict:
    """
    Given a raw candidate dict, return a flat dict of all columns.
    Every value is a string. Empty fields are "".
    """
    profile = c.get("profile") or {}

    row = {}

    # ── Top-level ID ──────────────────────────────────────────────────────────
    row["candidate_id"] = s(c.get("candidate_id"))

    # ── Profile fields ────────────────────────────────────────────────────────
    row["profile_name"] = s(profile.get("anonymized_name"))
    row["profile_headline"] = s(profile.get("headline"))
    row["profile_summary"] = s(profile.get("summary"))
    row["profile_location"] = s(profile.get("location"))
    row["profile_country"] = s(profile.get("country"))
    row["profile_years_of_experience"] = f(profile.get("years_of_experience"))
    row["profile_current_title"] = s(profile.get("current_title"))
    row["profile_current_company"] = s(profile.get("current_company"))
    row["profile_current_company_size"] = s(profile.get("current_company_size"))
    row["profile_current_industry"] = s(profile.get("current_industry"))

    # ── Nested sections ───────────────────────────────────────────────────────
    row.update(extract_education(c.get("education") or []))
    row.update(extract_skills(c.get("skills") or []))
    row.update(extract_career(c.get("career_history") or []))
    row.update(extract_certifications(c.get("certifications") or []))
    row.update(extract_languages(c.get("languages") or []))
    row.update(extract_signals(c.get("redrob_signals") or {}))

    return row


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    use_sample = "--sample" in args
    limit = None
    for arg in args:
        if arg.startswith("--limit="):
            try:
                limit = int(arg.split("=")[1])
            except ValueError:
                pass

    # Determine input source
    if use_sample:
        input_path = "../samples/sample_candidates.json"
        print(f"Mode: SAMPLE ({input_path})")
    else:
        input_path = "../candidates.jsonl"
        if not Path(input_path).exists():
            print(f"WARNING: {input_path} not found. Falling back to ../samples/sample_candidates.json")
            input_path = "../samples/sample_candidates.json"
        print(f"Mode: FULL ({input_path})")

    # Load candidates
    candidates = []
    if input_path.endswith(".json"):
        with open(input_path, "rb") as f:
            data = orjson.loads(f.read())
            candidates = data if isinstance(data, list) else [data]
    else:
        with open(input_path, "rb") as f:
            for line_num, line in enumerate(tqdm(f, desc="Parsing"), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidates.append(orjson.loads(line))
                except Exception as e:
                    print(f"[WARN] Line {line_num} parse error: {e}")
                if limit and len(candidates) >= limit:
                    break

    print(f"Loaded {len(candidates):,} candidates.")

    # Flatten all candidates
    print("Flattening...")
    rows = []
    for c in tqdm(candidates, desc="Flattening"):
        try:
            rows.append(flatten_candidate(c))
        except Exception as e:
            print(f"[WARN] Error flattening {c.get('candidate_id', '?')}: {e}")
            rows.append({"candidate_id": s(c.get("candidate_id")), "_flatten_error": str(e)})

    if not rows:
        print("ERROR: No rows to write.")
        return

    # Define exact columns in the specified reference order to keep it clean
    identity_cols = ["candidate_id"]
    profile_cols = [
        "profile_name", "profile_headline", "profile_summary", "profile_location",
        "profile_country", "profile_years_of_experience", "profile_current_title",
        "profile_current_company", "profile_current_company_size", "profile_current_industry"
    ]
    edu_cols = [
        "edu_primary_institution", "edu_primary_degree", "edu_primary_field",
        "edu_primary_start_year", "edu_primary_end_year", "edu_primary_grade",
        "edu_primary_tier", "edu_total_degrees", "edu_all_institutions",
        "edu_all_degrees", "edu_all_fields", "edu_all_tiers", "edu_all_grades"
    ]
    skills_cols = [
        "skills_total_count", "skills_beginner_count", "skills_intermediate_count",
        "skills_advanced_count", "skills_expert_count", "skills_total_endorsements",
        "skills_avg_duration_months", "skills_max_duration_months",
        "skills_top3_by_endorsements", "skills_advanced_or_expert_names",
        "skills_all_names", "skills_all_proficiencies", "skills_all_endorsements",
        "skills_all_durations_months", "skills_has_llm", "skills_has_rag",
        "skills_has_vector_db", "skills_has_python", "skills_has_mlops"
    ]
    career_cols = [
        "career_total_companies", "career_total_months", "career_current_company",
        "career_current_title", "career_current_industry", "career_current_company_size",
        "career_current_duration_months", "career_avg_tenure_months",
        "career_max_tenure_months", "career_min_tenure_months", "career_all_companies",
        "career_all_titles", "career_all_industries", "career_all_company_sizes",
        "career_all_durations_months", "career_all_start_dates", "career_all_end_dates",
        "career_has_product_company", "career_has_service_company", "career_has_startup",
        "career_it_service_company_count", "career_all_descriptions_concat"
    ]
    cert_cols = ["cert_count", "cert_all"]
    lang_cols = ["lang_count", "lang_all"]
    sig_cols = [
        "sig_profile_completeness", "sig_signup_date", "sig_last_active_date",
        "sig_days_since_last_active", "sig_days_since_signup", "sig_open_to_work",
        "sig_profile_views_30d", "sig_applications_30d", "sig_recruiter_response_rate",
        "sig_avg_response_time_hours", "sig_connection_count", "sig_endorsements_received",
        "sig_notice_period_days", "sig_salary_min_inr_lpa", "sig_salary_max_inr_lpa",
        "sig_salary_midpoint_inr_lpa", "sig_preferred_work_mode", "sig_willing_to_relocate",
        "sig_github_activity_score", "sig_search_appearance_30d", "sig_saved_by_recruiters_30d",
        "sig_interview_completion_rate", "sig_offer_acceptance_rate", "sig_verified_email",
        "sig_verified_phone", "sig_linkedin_connected", "sig_skill_assessment_count",
        "sig_skill_assessment_avg_score", "sig_skill_assessment_max_score",
        "sig_skill_assessment_min_score", "sig_skill_assessment_all"
    ]
    
    all_columns = identity_cols + profile_cols + edu_cols + skills_cols + career_cols + cert_cols + lang_cols + sig_cols

    # Collect any dynamic columns not caught (just in case)
    seen = set(all_columns)
    for row in rows:
        for col in row:
            if col not in seen:
                all_columns.append(col)
                seen.add(col)

    # Write CSV
    print(f"Writing {len(rows):,} rows × {len(all_columns)} columns to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        # utf-8-sig adds BOM so Excel opens it correctly without encoding issues
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction="ignore")
        writer.writeheader()
        for row in tqdm(rows, desc="Writing CSV"):
            # Fill missing columns with empty string
            full_row = {col: row.get(col, "") for col in all_columns}
            writer.writerow(full_row)

    file_size_mb = Path(OUTPUT_PATH).stat().st_size / 1024 / 1024
    print(f"\nDone.")
    print(f"  Output  : {OUTPUT_PATH}")
    print(f"  Rows    : {len(rows):,}")
    print(f"  Columns : {len(all_columns)}")
    print(f"  Size    : {file_size_mb:.1f} MB")
    print(f"\nOpen candidates_flat.csv in Excel or Google Sheets.")
    print(f"Tip: Freeze Row 1, enable filters on all columns (Ctrl+Shift+L in Excel).")


if __name__ == "__main__":
    main()
