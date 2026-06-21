import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re
import config


def _truncate_with_keyword_priority(text: str, max_chars: int, keywords: list) -> str:
    """Greedily keep keyword-bearing sentences first, then fill remaining
    budget with the rest of the original text, in original order.
    Deterministic and reproducible — no randomness."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    sentences = re.split(r"(?<=[.!?])\s+", text)
    lower_keywords = [k.lower() for k in keywords]

    def keyword_score(sentence: str) -> int:
        s = sentence.lower()
        return sum(1 for k in lower_keywords if k in s)

    # Stable sort: keyword-bearing sentences first (by descending score),
    # ties keep original relative order; preserve original order info via index.
    indexed = list(enumerate(sentences))
    indexed.sort(key=lambda pair: (-keyword_score(pair[1]), pair[0]))

    out = []
    used = 0
    for _, sentence in indexed:
        sentence = sentence.strip()
        if not sentence:
            continue
        addition = (" " if out else "") + sentence
        if used + len(addition) > max_chars:
            continue
        out.append(sentence)
        used += len(addition)
        if used >= max_chars:
            break

    if not out:
        return text[:max_chars]
    return " ".join(out)


def build_candidate_summary(profile_json: dict) -> str:
    """Builds a structured [ROLE]/[SKILLS]/[EXPERIENCE]/[WORK]/[EDUCATION]
    summary string from a full nested candidate profile (as found in
    stage3_clean.jsonl)."""
    profile = profile_json.get("profile", {}) or {}
    career_history = profile_json.get("career_history", []) or []
    education = profile_json.get("education", []) or []
    skills = profile_json.get("skills", []) or []

    current_title = profile.get("current_title") or ""
    headline = profile.get("headline") or ""
    yoe = profile.get("years_of_experience")
    yoe_text = f"{yoe} years of experience" if yoe is not None else "experience unknown"

    role_line = f"[ROLE] {current_title} | {headline} | {yoe_text}".strip()

    # --- SKILLS: top MAX_SKILLS by (proficiency rank, duration_months) desc ---
    def skill_sort_key(s):
        prof = (s.get("proficiency") or "").lower()
        prof_rank = config.PROFICIENCY_RANK.get(prof, 0)
        duration = s.get("duration_months") or 0
        return (-prof_rank, -duration)

    sorted_skills = sorted(skills, key=skill_sort_key)
    skill_names = [s.get("name", "").strip() for s in sorted_skills if s.get("name")]
    skill_names = skill_names[: config.MAX_SKILLS]
    skills_line = "[SKILLS] " + ", ".join(skill_names)

    # --- EXPERIENCE: up to MAX_TITLES most recent title @ company entries ---
    def start_date_key(entry):
        return entry.get("start_date") or ""

    sorted_career = sorted(career_history, key=start_date_key, reverse=True)
    titles = []
    for entry in sorted_career[: config.MAX_TITLES]:
        title = entry.get("title") or ""
        company = entry.get("company") or ""
        if title or company:
            titles.append(f"{title} at {company}".strip())
    experience_line = "[EXPERIENCE] " + "; ".join(titles)

    # --- WORK: concatenated, keyword-prioritized, truncated descriptions ---
    descriptions = [
        (entry.get("description") or "").strip()
        for entry in career_history
        if entry.get("description")
    ]
    full_description_text = " ".join(descriptions)
    work_text = _truncate_with_keyword_priority(
        full_description_text, config.MAX_DESCRIPTION_CHARS, config.PRIORITY_KEYWORDS
    )
    work_line = f"[WORK] {work_text}"

    # --- EDUCATION: primary field of study (first entry) ---
    primary_field = ""
    primary_degree = ""
    if education:
        primary_field = education[0].get("field_of_study") or ""
        primary_degree = education[0].get("degree") or ""
    education_line = f"[EDUCATION] {primary_degree} in {primary_field}".strip() if primary_field else f"[EDUCATION] {primary_degree}".strip()
    if not primary_degree and not primary_field:
        education_line = "[EDUCATION] not specified"

    return "\n".join([role_line, skills_line, experience_line, work_line, education_line])


def build_jd_query() -> str:
    """Builds the structured JD query text. The query prefix
    (config.QUERY_PREFIX) is applied separately at encode time, not baked
    in here, so the prefix application stays explicit in rank_online.py."""
    must_have_text = " ".join(config.JD_MUST_HAVE)
    nice_to_have_text = " ".join(config.JD_NICE_TO_HAVE)

    role_line = f"[ROLE] {config.JD_ROLE_TEXT} | {config.JD_EXPERIENCE_TEXT}"
    skills_line = f"[SKILLS] MUST HAVE: {must_have_text} NICE TO HAVE: {nice_to_have_text}"
    experience_line = (
        "[EXPERIENCE] Primary technical requirement: hands-on production "
        "experience in embeddings, dense retrieval, vector databases, and "
        "ranking evaluation including NDCG MRR MAP and A/B testing."
    )
    work_line = (
        "[WORK] Looking for engineers who have shipped semantic search, "
        "retrieval augmented generation, or recommendation and ranking "
        "systems in production, not only consulting engagements or "
        "academic research."
    )
    education_line = (
        "[EDUCATION] Computer Science, Information Retrieval, Machine "
        "Learning, or a related technical field preferred but not required."
    )
    return "\n".join([role_line, skills_line, experience_line, work_line, education_line])
