"""
Deep field-by-field profiling of the candidate dataset.
Computes null rates, value distributions, range stats, and anomalies
for every field defined in the schema.

This is the most important step for understanding the data before ML.
"""

import orjson
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional
from tqdm import tqdm


# ── HELPER EXTRACTORS ─────────────────────────────────────────────────────────

def safe_float(val) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def safe_int(val) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


# ── SCALAR FIELD PROFILER ─────────────────────────────────────────────────────

def profile_scalar_field(values: List) -> Dict:
    """
    Given a list of raw values from a single field across all candidates,
    return a profile dict with:
      null_count, null_rate, type_distribution, 
      unique_count, top_10_values (for categoricals),
      min, max, mean, median, p25, p75, p95 (for numerics)
    """
    total = len(values)
    nulls = sum(1 for v in values if v is None or v != v)  # handles None and NaN
    non_null = [v for v in values if v is not None]
    
    profile = {
        "total": total,
        "null_count": nulls,
        "null_rate": round(nulls / total, 4) if total > 0 else 0.0,
        "non_null_count": len(non_null),
    }
    
    if not non_null:
        profile["all_null"] = True
        return profile
    
    # Type distribution
    type_dist = Counter(type(v).__name__ for v in non_null)
    profile["type_distribution"] = dict(type_dist.most_common(5))
    
    # Try numeric profiling
    numeric_vals = []
    for v in non_null:
        f = safe_float(v)
        if f is not None:
            numeric_vals.append(f)
    
    if len(numeric_vals) > len(non_null) * 0.8 and len(non_null) > 0:
        # Mostly numeric
        arr = np.array(numeric_vals)
        profile["numeric"] = True
        profile["min"] = float(np.min(arr))
        profile["max"] = float(np.max(arr))
        profile["mean"] = round(float(np.mean(arr)), 3)
        profile["median"] = round(float(np.median(arr)), 3)
        profile["p25"] = round(float(np.percentile(arr, 25)), 3)
        profile["p75"] = round(float(np.percentile(arr, 75)), 3)
        profile["p95"] = round(float(np.percentile(arr, 95)), 3)
        profile["std"] = round(float(np.std(arr)), 3)
        profile["zeros"] = int(np.sum(arr == 0))
        profile["negatives"] = int(np.sum(arr < 0))
    else:
        # Categorical
        profile["numeric"] = False
        profile["unique_count"] = len(set(str(v) for v in non_null))
        top_values = Counter(str(v) for v in non_null).most_common(10)
        profile["top_10_values"] = [{"value": v, "count": c} for v, c in top_values]
    
    return profile


# ── SKILLS ARRAY PROFILER ─────────────────────────────────────────────────────

def profile_skills(candidates: List[Dict]) -> Dict:
    """Profile the skills array field across all candidates."""
    skills_counts = []
    all_skill_names = []
    all_proficiency_levels = []
    all_years_used = []
    candidates_with_skills = 0
    
    for c in candidates:
        skills = c.get("skills") or []
        if skills:
            candidates_with_skills += 1
        skills_counts.append(len(skills))
        
        for s in skills:
            if not isinstance(s, dict):
                continue
            name = s.get("skill_name") or s.get("name")
            if name:
                all_skill_names.append(str(name))
            level = s.get("proficiency_level") or s.get("proficiency")
            if level:
                all_proficiency_levels.append(str(level))
            years = safe_float(s.get("years_used")) or safe_float(s.get("duration_months"))
            if s.get("duration_months") is not None and s.get("years_used") is None:
                # Convert duration_months to years
                years = safe_float(s.get("duration_months")) / 12.0
            if years is not None:
                all_years_used.append(years)
    
    total = len(candidates)
    return {
        "candidates_with_skills": candidates_with_skills,
        "candidates_without_skills": total - candidates_with_skills,
        "missing_skills_rate": round((total - candidates_with_skills) / total, 4) if total > 0 else 0.0,
        "skills_per_candidate": {
            "min": min(skills_counts) if skills_counts else 0,
            "max": max(skills_counts) if skills_counts else 0,
            "mean": round(float(np.mean(skills_counts)), 2) if skills_counts else 0.0,
            "median": float(np.median(skills_counts)) if skills_counts else 0.0,
        },
        "top_30_skill_names": [
            {"skill": v, "count": c}
            for v, c in Counter(all_skill_names).most_common(30)
        ],
        "proficiency_distribution": dict(Counter(all_proficiency_levels)),
        "years_used_stats": {
            "min": min(all_years_used) if all_years_used else None,
            "max": max(all_years_used) if all_years_used else None,
            "mean": round(float(np.mean(all_years_used)), 2) if all_years_used else None,
            "zeros_count": sum(1 for y in all_years_used if y == 0),
        },
    }


# ── WORK EXPERIENCE PROFILER ──────────────────────────────────────────────────

def profile_work_experience(candidates: List[Dict]) -> Dict:
    """Profile the work_experience array field across all candidates."""
    job_counts = []
    all_titles = []
    all_company_names = []
    all_company_types = []
    tenures = []
    candidates_with_jobs = 0
    
    CURRENT_YEAR = 2025
    
    for c in candidates:
        jobs = c.get("career_history") or c.get("work_experience") or []
        if jobs:
            candidates_with_jobs += 1
        job_counts.append(len(jobs))
        
        for job in jobs:
            if not isinstance(job, dict):
                continue
            title = job.get("title") or job.get("role")
            if title:
                all_titles.append(str(title))
            company = job.get("company_name") or job.get("company")
            if company:
                all_company_names.append(str(company))
            ctype = job.get("company_type") or job.get("industry")  # Fallback industry to company_type for profiling
            if ctype:
                all_company_types.append(str(ctype))
            
            # check start_date/end_date (string) or start_year/end_year (int)
            start_year = safe_int(job.get("start_year"))
            end_year = safe_int(job.get("end_year"))
            
            if start_year is None and job.get("start_date"):
                try:
                    start_year = int(job.get("start_date").split("-")[0])
                except:
                    pass
            if end_year is None and job.get("end_date"):
                try:
                    end_year = int(job.get("end_date").split("-")[0])
                except:
                    pass
            elif end_year is None and job.get("is_current"):
                end_year = CURRENT_YEAR
                
            if start_year and (end_year or job.get("is_current")):
                ey = end_year or CURRENT_YEAR
                if ey >= start_year:
                    tenures.append(ey - start_year)
    
    total = len(candidates)
    return {
        "candidates_with_work_experience": candidates_with_jobs,
        "missing_work_experience_rate": round((total - candidates_with_jobs) / total, 4) if total > 0 else 0.0,
        "jobs_per_candidate": {
            "min": min(job_counts) if job_counts else 0,
            "max": max(job_counts) if job_counts else 0,
            "mean": round(float(np.mean(job_counts)), 2) if job_counts else 0.0,
            "median": float(np.median(job_counts)) if job_counts else 0.0,
        },
        "top_30_job_titles": [
            {"title": v, "count": c}
            for v, c in Counter(all_titles).most_common(30)
        ],
        "top_20_companies": [
            {"company": v, "count": c}
            for v, c in Counter(all_company_names).most_common(20)
        ],
        "company_type_distribution": dict(Counter(all_company_types).most_common()),
        "tenure_stats_years": {
            "min": min(tenures) if tenures else None,
            "max": max(tenures) if tenures else None,
            "mean": round(float(np.mean(tenures)), 2) if tenures else None,
            "median": float(np.median(tenures)) if tenures else None,
            "zero_tenure_count": sum(1 for t in tenures if t == 0),
        },
    }


# ── SIGNALS PROFILER ──────────────────────────────────────────────────────────

def profile_signals(candidates: List[Dict]) -> Dict:
    """Profile all 23 behavioral signal fields."""
    signal_values = defaultdict(list)
    
    SIGNAL_FIELDS = [
        "profile_completeness_score",
        "signup_date",
        "last_active_date",
        "open_to_work_flag",
        "profile_views_received_30d",
        "applications_submitted_30d",
        "recruiter_response_rate",
        "avg_response_time_hours",
        "skill_assessment_scores",
        "connection_count",
        "endorsements_received",
        "notice_period_days",
        "expected_salary_range_inr_lpa",
        "preferred_work_mode",
        "willing_to_relocate",
        "github_activity_score",
        "search_appearance_30d",
        "saved_by_recruiters_30d",
        "interview_completion_rate",
        "offer_acceptance_rate",
        "verified_email",
        "verified_phone",
        "linkedin_connected"
    ]
    
    candidates_with_signals = 0
    
    for c in candidates:
        signals = c.get("redrob_signals") or c.get("signals")
        if not isinstance(signals, dict):
            continue
        candidates_with_signals += 1
        
        for field in SIGNAL_FIELDS:
            val = signals.get(field)
            # expected_salary_range_inr_lpa and skill_assessment_scores are dicts, lets profile their sub-elements or length
            if field == "expected_salary_range_inr_lpa" and isinstance(val, dict):
                signal_values["expected_salary_min_lpa"].append(val.get("min"))
                signal_values["expected_salary_max_lpa"].append(val.get("max"))
            elif field == "skill_assessment_scores" and isinstance(val, dict):
                # record average or count
                signal_values["skill_assessments_completed"].append(len(val))
                if val:
                    signal_values["avg_skill_assessment_score"].append(np.mean(list(val.values())))
                else:
                    signal_values["avg_skill_assessment_score"].append(None)
            else:
                signal_values[field].append(val)
        
        # Capture unexpected signals
        for key in signals:
            if key not in SIGNAL_FIELDS:
                signal_values[f"__unexpected__{key}"].append(signals[key])
    
    result = {
        "candidates_with_signals": candidates_with_signals,
        "missing_signals_rate": round((len(candidates) - candidates_with_signals) / len(candidates), 4) if candidates else 0.0,
        "per_signal_profiles": {},
    }
    
    for field, values in signal_values.items():
        result["per_signal_profiles"][field] = profile_scalar_field(values)
    
    return result


# ── MASTER PROFILER ───────────────────────────────────────────────────────────

def profile_all(candidates: List[Dict]) -> Dict:
    """
    Run the complete profiling suite on all candidates.
    Returns a single comprehensive profile dict.
    """
    print("Profiling scalar fields...")
    
    # We should adapt the profile structure to candidate_schema.json
    scalar_field_extractors = {
        "candidate_id": lambda c: c.get("candidate_id"),
        "anonymized_name": lambda c: c.get("profile", {}).get("anonymized_name") if isinstance(c.get("profile"), dict) else None,
        "years_of_experience": lambda c: c.get("profile", {}).get("years_of_experience") if isinstance(c.get("profile"), dict) else None,
        "graduation_year": lambda c: max([edu.get("end_year") for edu in c.get("education") if isinstance(edu, dict) and edu.get("end_year")]) if isinstance(c.get("education"), list) and c.get("education") else None,
        "current_title": lambda c: c.get("profile", {}).get("current_title") if isinstance(c.get("profile"), dict) else None,
        "current_company": lambda c: c.get("profile", {}).get("current_company") if isinstance(c.get("profile"), dict) else None,
        "location": lambda c: c.get("profile", {}).get("location") if isinstance(c.get("profile"), dict) else None,
    }
    
    scalar_profiles = {}
    for field, extractor in scalar_field_extractors.items():
        values = [extractor(c) for c in candidates]
        scalar_profiles[field] = profile_scalar_field(values)
    
    print("Profiling skills array...")
    skills_profile = profile_skills(candidates)
    
    print("Profiling work experience array...")
    work_profile = profile_work_experience(candidates)
    
    print("Profiling behavioral signals...")
    signals_profile = profile_signals(candidates)
    
    # Cross-field consistency check
    print("Running cross-field consistency checks...")
    yoe_vals = [safe_float(c.get("profile", {}).get("years_of_experience")) if isinstance(c.get("profile"), dict) else None for c in candidates]
    
    # Graduation year check (education array)
    grad_vals = []
    for c in candidates:
        grads = []
        edu_list = c.get("education") or []
        for edu in edu_list:
            if isinstance(edu, dict):
                end_y = safe_int(edu.get("end_year"))
                if end_y:
                    grads.append(end_y)
        grad_vals.append(max(grads) if grads else None)
        
    CURRENT_YEAR = 2025
    yoe_vs_grad_inconsistencies = 0
    for yoe, grad in zip(yoe_vals, grad_vals):
        if yoe is not None and grad is not None:
            max_possible = CURRENT_YEAR - grad + 2
            if yoe > max_possible:
                yoe_vs_grad_inconsistencies += 1
    
    return {
        "dataset_size": len(candidates),
        "scalar_field_profiles": scalar_profiles,
        "skills_profile": skills_profile,
        "work_experience_profile": work_profile,
        "signals_profile": signals_profile,
        "cross_field_checks": {
            "yoe_exceeds_graduation_year_count": yoe_vs_grad_inconsistencies,
            "yoe_exceeds_graduation_year_rate": round(
                yoe_vs_grad_inconsistencies / len(candidates), 4
            ) if candidates else 0.0,
        },
    }
