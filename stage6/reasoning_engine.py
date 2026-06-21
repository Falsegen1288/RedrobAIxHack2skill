import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

import hashlib
import random
import config

PROFICIENCY_RANK = {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}

SENTENCE1_TEMPLATES = [
    "{title} with {yoe} years of experience, bringing hands-on {skills} expertise directly relevant to the role's retrieval and ranking requirements.",
    "A strong technical match: {yoe} years as a {title}, with demonstrated work in {skills}.",
    "{yoe}-year {title} whose background in {skills} lines up well with the JD's core embedding and retrieval focus.",
    "Hands-on experience in {skills} as a {title} ({yoe} years) makes this a credible fit for the founding AI engineering role.",
    "{title} ({yoe} YOE) with practical exposure to {skills}, matching the must-have technical requirements closely.",
    "This candidate's {yoe} years as a {title} are backed by concrete work in {skills}, a solid alignment with the role's core stack.",
    "Background as a {title} for {yoe} years, with {skills} experience that maps directly onto the JD's retrieval and ranking needs.",
    "{yoe} years of relevant experience as a {title}, including {skills}, position this candidate well against the role's technical bar.",
]
SENTENCE1_NOSKILL_TEMPLATES = [
    "{title} with {yoe} years of experience, ranked highly by semantic similarity to the role's technical requirements.",
    "{yoe}-year {title} whose overall profile matched closely with the JD despite no single flagship keyword skill standing out in the structured skill list.",
]

WITH_CONCERN_TEMPLATES = [
    "Despite {concern}, they show {strength}.",
    "The main caveat is {concern}, though they have {strength}.",
    "While {concern} is noted, they bring {strength}.",
    "One gap to flag is {concern}, but on the positive side they have {strength}.",
    "They demonstrate {strength}, although {concern} is worth noting before an offer.",
]
NO_CONCERN_TEMPLATES = [
    "This is further supported by the fact that they have {strength}.",
    "No major concerns surfaced in the behavioral signals; notably, they have {strength}.",
    "On the platform side, they show {strength}, with no significant red flags.",
    "Behaviorally, they demonstrate {strength}, reinforcing the overall fit.",
]


def _seeded_rng(candidate_id, salt=""):
    h = hashlib.md5((candidate_id + salt).encode("utf-8")).hexdigest()
    return random.Random(int(h, 16))


def _format_skill_list(skills):
    skills = [s for s in skills if s]
    if not skills:
        return ""
    if len(skills) == 1:
        return skills[0]
    if len(skills) == 2:
        return f"{skills[0]} and {skills[1]}"
    return f"{', '.join(skills[:-1])}, and {skills[-1]}"


def extract_matching_skills(profile, max_skills=None):
    max_skills = max_skills or config.MAX_MATCHING_SKILLS_IN_REASONING
    skills = profile.get("skills", []) or []

    def sort_key(s):
        prof = (s.get("proficiency") or "").lower()
        return (-PROFICIENCY_RANK.get(prof, 0), -(s.get("duration_months") or 0))

    sorted_skills = sorted(skills, key=sort_key)
    matched = []
    for s in sorted_skills:
        name = (s.get("name") or "").strip()
        if not name:
            continue
        name_l = name.lower()
        if any(kw in name_l for kw in config.JD_SKILL_KEYWORDS):
            matched.append(name)
        if len(matched) >= max_skills:
            break
    return matched


def build_sentence1(profile, rng):
    p = profile.get("profile", {}) or {}
    title = p.get("current_title") or "this candidate"
    yoe = p.get("years_of_experience")
    yoe_text = f"{yoe:.0f}" if isinstance(yoe, (int, float)) else "several"

    matched_skills = extract_matching_skills(profile)
    if matched_skills:
        skills_text = _format_skill_list(matched_skills)
        template = rng.choice(SENTENCE1_TEMPLATES)
        return template.format(title=title, yoe=yoe_text, skills=skills_text)
    else:
        template = rng.choice(SENTENCE1_NOSKILL_TEMPLATES)
        return template.format(title=title, yoe=yoe_text)


def _pick_concern(row):
    """row is a plain dict with both raw and derived fields merged in by
    the caller (see stage6/run_stage6.py:build_reasoning_row).
    Returns (concern_type, concern_clause_text) or (None, None)."""
    min_salary = row.get("expected_min_salary_lpa")
    if min_salary is not None and min_salary == min_salary and min_salary > config.JD_SALARY_MAX_LPA:
        return ("salary", f"compensation expectations of at least {min_salary:.0f} LPA sit above the role's "
                           f"{config.JD_SALARY_MIN_LPA}-{config.JD_SALARY_MAX_LPA} LPA band")

    notice = row.get("notice_period_days")
    if notice is not None and notice == notice and notice > config.CONCERN_NOTICE_DAYS:
        return ("notice", f"a {notice:.0f}-day notice period")

    days_inactive = row.get("days_inactive")
    if days_inactive is not None and days_inactive == days_inactive and days_inactive > config.CONCERN_INACTIVITY_DAYS:
        return ("activity", f"no recorded platform activity in {days_inactive:.0f} days")

    mode = row.get("preferred_work_mode")
    relocate = row.get("willing_to_relocate")
    if mode is not None and str(mode).strip().lower() == "remote" and relocate is False:
        return ("location", "a remote-only work preference without stated willingness to relocate "
                             "for this hybrid Pune or Noida role")

    rate = row.get("recruiter_response_rate")
    if rate is not None and rate == rate and rate < config.CONCERN_LOW_RESPONSE_RATE:
        return ("response_rate", f"a recruiter response rate of only {rate:.0%}")

    return (None, None)


def _pick_strength(row, exclude_type):
    family_scores = [
        ("A", row.get("FAMILY_A_SCORE", 0)),
        ("B", row.get("FAMILY_B_SCORE", 0)),
        ("C", row.get("FAMILY_C_SCORE", 0)),
        ("D", row.get("FAMILY_D_SCORE", 0)),
    ]
    family_scores.sort(key=lambda kv: -(kv[1] if kv[1] == kv[1] else 0))

    def family_a_strength():
        if exclude_type != "notice" and (row.get("notice_period_days") or 9999) <= config.NOTICE_GRACE_DAYS:
            return "a sub-30-day notice period"
        if exclude_type != "response_rate" and (row.get("recruiter_response_rate") or 0) >= 0.5:
            return f"a strong recruiter response rate of {row['recruiter_response_rate']:.0%}"
        di = row.get("days_inactive")
        if exclude_type != "activity" and di is not None and di == di and di <= 30:
            return "very recent platform activity"
        if row.get("open_to_work_flag") is True:
            return "an active open-to-work status"
        return None

    def family_b_strength():
        gh = row.get("github_activity_score")
        if gh is not None and gh == gh and gh > config.GITHUB_BOOST_THRESHOLD:
            return f"an active GitHub profile (activity score {gh:.0f})"
        if (row.get("recruiter_interest_score") or 0) >= 0.75:
            return "strong recent recruiter interest (profile saves and views)"
        ir = row.get("interview_completion_rate")
        if ir is not None and ir == ir and ir >= 0.7:
            return f"a high interview completion rate of {ir:.0%}"
        return None

    def family_c_strength():
        if exclude_type != "salary" and (row.get("salary_score") or 0) >= 0.9:
            return "compensation expectations within the role's budget"
        if row.get("willing_to_relocate") is True:
            return "stated willingness to relocate for the role"
        return None

    def family_d_strength():
        if (row.get("verification_score") or 0) >= 0.99:
            return "a fully verified profile (email, phone, and LinkedIn)"
        if (row.get("completeness_score") or 0) >= 0.8:
            return f"a highly complete profile ({row['completeness_score']:.0%})"
        if (row.get("assessment_score") or 0) >= 0.7:
            return "a strong platform skill-assessment score"
        return None

    strength_fns = {"A": family_a_strength, "B": family_b_strength,
                     "C": family_c_strength, "D": family_d_strength}

    for fam, _ in family_scores:
        result = strength_fns[fam]()
        if result:
            return result

    return "consistent overall platform engagement metrics"


def build_sentence2(row, rng):
    concern_type, concern_clause = _pick_concern(row)
    strength_clause = _pick_strength(row, exclude_type=concern_type)

    if concern_clause:
        template = rng.choice(WITH_CONCERN_TEMPLATES)
        strength_cap = strength_clause[0].upper() + strength_clause[1:]
        return template.format(concern=concern_clause, strength=strength_clause, strength_cap=strength_cap)
    else:
        template = rng.choice(NO_CONCERN_TEMPLATES)
        return template.format(strength=strength_clause)


def generate_reasoning(profile, row):
    """profile: full nested candidate JSON (from stage4_clean.jsonl)
    row: plain dict merging raw + derived signals (see run_stage6.py)"""
    cid = profile["candidate_id"]
    rng1 = _seeded_rng(cid, salt="s1")
    rng2 = _seeded_rng(cid, salt="s2")

    s1 = build_sentence1(profile, rng1)
    s2 = build_sentence2(row, rng2)

    return f"{s1} {s2}"
