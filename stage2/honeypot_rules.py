import os
from pathlib import Path

# Change working directory to the directory of this script to resolve paths correctly
os.chdir(Path(__file__).resolve().parent)

import math
from typing import Dict, Any, List, Tuple
from datetime import datetime

CURRENT_YEAR = 2026
CURRENT_DATE = datetime(2026, 6, 19).date()

# ── COMPANY FOUNDING YEARS LOOKUP ──────────────────────────────────────────────
# Used to check if a candidate's start year at a company predates its existence.
COMPANY_FOUNDED_YEARS = {
    # Real-world tech startups (India & Global)
    "Krutrim": 2023,
    "Sarvam AI": 2023,
    "Glance": 2019,
    "Rephrase.ai": 2019,
    "CRED": 2018,
    "Aganitha": 2017,
    "Genpact AI": 2017,
    "Observe.AI": 2017,
    "Saarthi.ai": 2017,
    "Yellow.ai": 2016,
    "Locobuzz": 2015,
    "Meesho": 2015,
    "Unacademy": 2015,
    "upGrad": 2015,
    "Verloop.io": 2015,
    "Wysa": 2015,
    "Razorpay": 2014,
    "Swiggy": 2014,
    "Haptik": 2013,
    "Mad Street Den": 2013,
    "Nykaa": 2012,
    "BYJU'S": 2011,
    "Vedantu": 2011,
    "Freshworks": 2010,
    "Ola": 2010,
    "Paytm": 2010,
    "Uber": 2009,
    "Dream11": 2008,
    "Zomato": 2008,
    "Flipkart": 2007,
    "InMobi": 2007,
    
    # Fictional companies in the dataset (earliest start year is 2011)
    "Pied Piper": 2011,
    "Initech": 2011,
    "Wayne Enterprises": 2011,
    "Acme Corp": 2011,
    "Stark Industries": 2011,
    "Hooli": 2011,
    "Globex Inc": 2011,
    "Dunder Mifflin": 2011,
}

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def safe_get(d: Dict, *keys, default=None):
    """Safely navigate nested dict keys."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
        if d is None:
            return default
    return d


def get_skills(candidate: Dict) -> List[Dict]:
    return candidate.get("skills", []) or []


def get_work_experience(candidate: Dict) -> List[Dict]:
    # Support both career_history (actual schema) and work_experience
    return candidate.get("career_history") or candidate.get("work_experience") or []


def get_graduation_year(candidate: Dict) -> int | None:
    # Extract highest graduation year from education array
    edu_list = candidate.get("education") or []
    years = []
    for edu in edu_list:
        if isinstance(edu, dict):
            y = edu.get("end_year") or edu.get("graduation_year")
            if y:
                years.append(int(y))
    return max(years) if years else None


def get_claimed_yoe(candidate: Dict) -> float | None:
    # Support both nested profile.years_of_experience and root years_of_experience
    yoe = safe_get(candidate, "profile", "years_of_experience")
    if yoe is None:
        yoe = candidate.get("years_of_experience")
    return float(yoe) if yoe is not None else None


def parse_date(date_str: Any, default_val: datetime.date) -> datetime.date:
    if not date_str:
        return default_val
    try:
        if isinstance(date_str, str):
            return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except:
        pass
    return default_val


# ── RULE 1: IMPOSSIBLE TENURE ─────────────────────────────────────────────────

def rule_impossible_tenure(candidate: Dict) -> Dict:
    """
    For each job, check if candidate's start year predates when the company was founded.
    This is a hard logical contradiction. Confidence: 1.0
    """
    triggered = False
    details = []
    
    for job in get_work_experience(candidate):
        company = job.get("company") or job.get("company_name", "Unknown")
        start_date_str = job.get("start_date")
        
        if not start_date_str or not company:
            continue
            
        try:
            start_year = int(str(start_date_str).split("-")[0])
        except:
            continue
            
        if company in COMPANY_FOUNDED_YEARS:
            founded_year = COMPANY_FOUNDED_YEARS[company]
            if start_year < founded_year:
                years_before = founded_year - start_year
                details.append(
                    f"Started at {company} in {start_year} but company founded in {founded_year} "
                    f"({years_before} yrs before it existed)"
                )
                triggered = True
                
    return {
        "rule_id": "R01_impossible_tenure",
        "triggered": triggered,
        "confidence": 1.0 if triggered else 0.0,
        "detail": "; ".join(details) if details else "OK"
    }


# ── RULE 2: SKILL YEARS EXCEED CAREER LENGTH ──────────────────────────────────

def rule_skill_years_exceed_career(candidate: Dict) -> Dict:
    """
    Check if years_used for any skill exceeds claimed total YOE or time since graduation.
    Confidence: 1.0 for hard excess.
    """
    triggered = False
    details = []
    max_possible_career = None
    
    grad_year = get_graduation_year(candidate)
    claimed_yoe = get_claimed_yoe(candidate)
    
    if grad_year:
        max_possible_career = CURRENT_YEAR - grad_year
    elif claimed_yoe is not None:
        max_possible_career = claimed_yoe
        
    if max_possible_career is None:
        return {
            "rule_id": "R02_skill_years_exceed_career",
            "triggered": False,
            "confidence": 0.0,
            "detail": "Insufficient data to evaluate"
        }
        
    for skill in get_skills(candidate):
        skill_name = skill.get("name") or skill.get("skill_name", "Unknown")
        duration_months = skill.get("duration_months")
        
        if duration_months is None:
            # support years_used fallback
            years_used = skill.get("years_used", 0)
        else:
            years_used = duration_months / 12.0
            
        if years_used > max_possible_career + 0.5: # 6-month buffer
            details.append(
                f"{skill_name}: {years_used:.1f} yrs used but max career is {max_possible_career:.1f} yrs"
            )
            triggered = True
            
    return {
        "rule_id": "R02_skill_years_exceed_career",
        "triggered": triggered,
        "confidence": 1.0 if triggered else 0.0,
        "detail": "; ".join(details) if details else "OK"
    }


# ── RULE 3: EXPERT PROFICIENCY WITH ZERO YEARS ────────────────────────────────

def rule_expert_with_zero_years(candidate: Dict) -> Dict:
    """
    If a skill is listed as 'expert' but duration_months/years_used is 0.
    Confidence: 1.0
    """
    triggered = False
    details = []
    
    for skill in get_skills(candidate):
        proficiency = str(skill.get("proficiency") or skill.get("proficiency_level", "")).lower()
        duration_months = skill.get("duration_months")
        years_used = skill.get("years_used")
        skill_name = skill.get("name") or skill.get("skill_name", "Unknown")
        
        # Check if duration is explicitly 0
        is_zero = False
        if duration_months is not None and duration_months == 0:
            is_zero = True
        elif years_used is not None and years_used == 0:
            is_zero = True
            
        if proficiency == "expert" and is_zero:
            details.append(f"{skill_name}: expert proficiency with 0 duration")
            triggered = True
            
    return {
        "rule_id": "R03_expert_zero_years",
        "triggered": triggered,
        "confidence": 1.0 if triggered else 0.0,
        "detail": "; ".join(details) if details else "OK"
    }


# ── RULE 4: TOTAL YOE EXCEEDS PHYSICAL MAXIMUM ────────────────────────────────

def rule_yoe_exceeds_physical_max(candidate: Dict) -> Dict:
    """
    Claimed YOE > time since graduation.
    Allows 2-year buffer.
    Confidence: 1.0 if excess > 3 years, 0.7 if 1-3 years.
    """
    grad_year = get_graduation_year(candidate)
    claimed_yoe = get_claimed_yoe(candidate)
    
    if grad_year is None or claimed_yoe is None:
        return {
            "rule_id": "R04_yoe_exceeds_physical_max",
            "triggered": False,
            "confidence": 0.0,
            "detail": "Missing graduation_year or yoe"
        }
        
    max_possible = CURRENT_YEAR - grad_year + 2 # 2-year buffer
    
    if claimed_yoe > max_possible:
        excess = claimed_yoe - max_possible
        confidence = 1.0 if excess > 3 else 0.7
        return {
            "rule_id": "R04_yoe_exceeds_physical_max",
            "triggered": True,
            "confidence": confidence,
            "detail": f"Claimed {claimed_yoe} YOE but graduated {grad_year} (max possible: {max_possible})"
        }
        
    return {
        "rule_id": "R04_yoe_exceeds_physical_max",
        "triggered": False,
        "confidence": 0.0,
        "detail": "OK"
    }


# ── RULE 5: OVERLAPPING JOB PERIODS ───────────────────────────────────────────

def rule_overlapping_jobs(candidate: Dict) -> Dict:
    """
    Two jobs at different companies with overlapping full-time periods.
    Allows up to 6 months transition/notice overlap.
    Confidence: 0.9 for overlap > 12 months, 0.6 for 6-12 months.
    """
    jobs = get_work_experience(candidate)
    if len(jobs) < 2:
        return {
            "rule_id": "R05_overlapping_jobs",
            "triggered": False,
            "confidence": 0.0,
            "detail": "Fewer than 2 jobs"
        }
        
    periods = []
    for job in jobs:
        comp = job.get("company") or job.get("company_name", "Unknown")
        start = parse_date(job.get("start_date"), CURRENT_DATE)
        end = parse_date(job.get("end_date"), CURRENT_DATE)
        if start:
            periods.append((start, end, comp))
            
    triggered = False
    details = []
    max_confidence = 0.0
    
    for i in range(len(periods)):
        for j in range(i + 1, len(periods)):
            s1, e1, c1 = periods[i]
            s2, e2, c2 = periods[j]
            
            # Skip same company
            if c1.lower() == c2.lower():
                continue
                
            overlap_start = max(s1, s2)
            overlap_end = min(e1, e2)
            
            if overlap_end > overlap_start:
                overlap_days = (overlap_end - overlap_start).days
                overlap_months = overlap_days / 30.4
                
                if overlap_months > 6.0:
                    confidence = 0.9 if overlap_months > 12.0 else 0.6
                    details.append(
                        f"Overlap of {overlap_months:.1f} months between {c1} and {c2}"
                    )
                    triggered = True
                    max_confidence = max(max_confidence, confidence)
                    
    return {
        "rule_id": "R05_overlapping_jobs",
        "triggered": triggered,
        "confidence": max_confidence,
        "detail": "; ".join(details) if details else "OK"
    }


# ── RULE 6: IMPLAUSIBLE SKILL BREADTH ─────────────────────────────────────────

def rule_implausible_skill_breadth(candidate: Dict) -> Dict:
    """
    Candidate with YOE < 5 claiming expert-level proficiency in > 8 skills.
    Confidence: 0.85
    """
    claimed_yoe = get_claimed_yoe(candidate) or 0
    skills = get_skills(candidate)
    
    expert_skills = [
        s for s in skills 
        if str(s.get("proficiency") or s.get("proficiency_level", "")).lower() == "expert"
    ]
    expert_count = len(expert_skills)
    
    if claimed_yoe < 5 and expert_count > 8:
        confidence = 0.85 if claimed_yoe < 3 else 0.7
        return {
            "rule_id": "R06_implausible_skill_breadth",
            "triggered": True,
            "confidence": confidence,
            "detail": f"{expert_count} expert skills claimed with only {claimed_yoe} YOE"
        }
        
    return {
        "rule_id": "R06_implausible_skill_breadth",
        "triggered": False,
        "confidence": 0.0,
        "detail": "OK"
    }


# ── RULE 7: FUTURE START DATES ─────────────────────────────────────────────────

def rule_future_dates(candidate: Dict) -> Dict:
    """
    Check if start or end dates are in the future (relative to June 2026).
    Confidence: 1.0
    """
    triggered = False
    details = []
    
    for job in get_work_experience(candidate):
        company = job.get("company") or job.get("company_name", "Unknown")
        start_date_str = job.get("start_date")
        end_date_str = job.get("end_date")
        
        if start_date_str:
            dt = parse_date(start_date_str, CURRENT_DATE)
            if dt > CURRENT_DATE:
                details.append(f"{company}: start date {start_date_str} is in the future")
                triggered = True
                
        if end_date_str:
            dt = parse_date(end_date_str, CURRENT_DATE)
            if dt > CURRENT_DATE:
                details.append(f"{company}: end date {end_date_str} is in the future")
                triggered = True
                
    return {
        "rule_id": "R07_future_dates",
        "triggered": triggered,
        "confidence": 1.0 if triggered else 0.0,
        "detail": "; ".join(details) if details else "OK"
    }


# ── RULE 8: GRADUATION YEAR IN FUTURE ─────────────────────────────────────────

def rule_future_graduation(candidate: Dict) -> Dict:
    """Graduation year is after current date (June 2026)."""
    grad_year = get_graduation_year(candidate)
    
    if grad_year and grad_year > CURRENT_YEAR:
        return {
            "rule_id": "R08_future_graduation",
            "triggered": True,
            "confidence": 1.0,
            "detail": f"Graduation year {grad_year} is in the future (current: {CURRENT_YEAR})"
        }
        
    return {
        "rule_id": "R08_future_graduation",
        "triggered": False,
        "confidence": 0.0,
        "detail": "OK"
    }


# ── RULE 9: SUM OF SKILL YEARS FAR EXCEEDS CAREER ────────────────────────────

def rule_sum_skill_years_implausible(candidate: Dict) -> Dict:
    """
    Sum of skill years exceeds 3× claimed YOE.
    Confidence: 0.75
    """
    claimed_yoe = get_claimed_yoe(candidate) or 0
    if claimed_yoe == 0:
        return {
            "rule_id": "R09_sum_skill_years_implausible",
            "triggered": False,
            "confidence": 0.0,
            "detail": "Cannot evaluate - 0 claimed YOE"
        }
        
    total_skill_years = 0.0
    for s in get_skills(candidate):
        duration_months = s.get("duration_months")
        if duration_months is not None:
            total_skill_years += duration_months / 12.0
        else:
            total_skill_years += s.get("years_used", 0)
            
    ratio = total_skill_years / claimed_yoe
    
    if ratio > 3.0 and total_skill_years > 20:
        return {
            "rule_id": "R09_sum_skill_years_implausible",
            "triggered": True,
            "confidence": 0.75,
            "detail": f"Total skill-years {total_skill_years:.1f} is {ratio:.1f}x claimed YOE {claimed_yoe}"
        }
        
    return {
        "rule_id": "R09_sum_skill_years_implausible",
        "triggered": False,
        "confidence": 0.0,
        "detail": f"Ratio {ratio:.1f}x — OK"
    }


# ── AGGREGATOR ────────────────────────────────────────────────────────────────

ALL_RULES = [
    rule_impossible_tenure,
    rule_skill_years_exceed_career,
    rule_expert_with_zero_years,
    rule_yoe_exceeds_physical_max,
    rule_overlapping_jobs,
    rule_implausible_skill_breadth,
    rule_future_dates,
    rule_future_graduation,
    rule_sum_skill_years_implausible,
]


def evaluate_candidate(candidate: Dict) -> Dict:
    """
    Run all honeypot rules on a single candidate.
    """
    candidate_id = candidate.get("candidate_id", "UNKNOWN")
    # Support profile-level name
    name = safe_get(candidate, "profile", "anonymized_name") or candidate.get("name", "Unknown")
    
    all_results = [rule(candidate) for rule in ALL_RULES]
    triggered = [r for r in all_results if r["triggered"]]
    
    hard_rules = [r for r in triggered if r["confidence"] >= 1.0]
    soft_rules = [r for r in triggered if 0 < r["confidence"] < 1.0]
    
    if hard_rules:
        composite_score = 1.0
    elif soft_rules:
        composite_score = min(0.95, sum(r["confidence"] for r in soft_rules) / max(len(soft_rules), 1))
    else:
        composite_score = 0.0
        
    if composite_score >= 0.9 or len(hard_rules) > 0:
        review_flag = "AUTO_DISCARD"
        is_honeypot = True
    elif composite_score >= 0.4:
        review_flag = "NEEDS_HUMAN_REVIEW"
        is_honeypot = False
    else:
        review_flag = "CLEAN"
        is_honeypot = False
        
    return {
        "candidate_id": candidate_id,
        "name": name,
        "is_honeypot": is_honeypot,
        "composite_score": round(composite_score, 4),
        "review_flag": review_flag,
        "triggered_rules": triggered,
        "all_rules": all_results,
    }
