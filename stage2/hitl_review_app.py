import os
from pathlib import Path

# Change working directory to the directory of this script to resolve paths correctly
os.chdir(Path(__file__).resolve().parent)

import streamlit as st
import pandas as pd
import orjson
import json
import yaml

st.set_page_config(
    page_title="HITL Gate 1 — Honeypot Review",
    page_icon="🔍",
    layout="wide"
)

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def safe_get(d, *keys, default=None):
    """Safely navigate nested dict keys."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
        if d is None:
            return default
    return d

# ── Session state init ────────────────────────────────────────────────────────

if "decisions" not in st.session_state:
    st.session_state.decisions = {}  # candidate_id -> "KEEP" | "DISCARD"

if "current_idx" not in st.session_state:
    st.session_state.current_idx = 0


# ── Load data ─────────────────────────────────────────────────────────────────

@st.cache_data
def load_results(path="honeypot_scan_results.json"):
    with open(path, "rb") as f:
        all_results = orjson.loads(f.read())
    # Only show NEEDS_HUMAN_REVIEW rows — AUTO_DISCARD and CLEAN are pre-decided
    review_queue = [r for r in all_results if r["review_flag"] == "NEEDS_HUMAN_REVIEW"]
    return all_results, review_queue


@st.cache_data
def load_raw_candidates():
    """Build a lookup dict of candidate_id -> full candidate dict."""
    lookup = {}
    paths_to_try = ["../stage1/stage1_clean.jsonl", "../candidates.jsonl", "../samples/sample_candidates.json"]
    
    found_path = None
    for p in paths_to_try:
        if Path(p).exists():
            found_path = Path(p)
            break
            
    if not found_path:
        st.error("Could not find any candidate source file (stage1_clean.jsonl, candidates.jsonl, sample_candidates.json)")
        return lookup
        
    st.sidebar.caption(f"Loaded profiles from: {found_path.name}")
    
    if found_path.suffix == ".json":
        with open(found_path, "rb") as f:
            samples = orjson.loads(f.read())
        for c in samples:
            lookup[c["candidate_id"]] = c
    else: # jsonl
        with open(found_path, "rb") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        c = orjson.loads(line)
                        lookup[c["candidate_id"]] = c
                    except:
                        pass
    return lookup


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🔍 HITL Gate 1 — Honeypot Review Queue")

all_results, review_queue = load_results()
raw_candidates = load_raw_candidates()

# ── Sidebar stats ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Session Progress")
    
    total_queue = len(review_queue)
    reviewed = len(st.session_state.decisions)
    remaining = total_queue - reviewed
    
    st.metric("Total in queue", total_queue)
    st.metric("Reviewed", reviewed)
    st.metric("Remaining", remaining)
    
    if total_queue > 0:
        progress = reviewed / total_queue
        st.progress(progress, text=f"{progress*100:.0f}% complete")
    
    st.divider()
    
    # Pre-decision stats
    auto_discard = sum(1 for r in all_results if r["review_flag"] == "AUTO_DISCARD")
    clean = sum(1 for r in all_results if r["review_flag"] == "CLEAN")
    
    st.markdown("**Pre-decided counts:**")
    st.markdown(f"- 🔴 Auto-discarded: **{auto_discard:,}**")
    st.markdown(f"- 🟡 Your queue: **{total_queue:,}**")
    st.markdown(f"- 🟢 Auto-clean: **{clean:,}**")
    
    st.divider()
    
    if st.button("💾 Save decisions to YAML", type="primary"):
        output = {
            "hitl_gate": 1,
            "decisions": st.session_state.decisions,
            "auto_discard_ids": [r["candidate_id"] for r in all_results if r["review_flag"] == "AUTO_DISCARD"],
            "auto_clean_ids": [r["candidate_id"] for r in all_results if r["review_flag"] == "CLEAN"],
        }
        with open("hitl_gate1_decisions.yaml", "w") as f:
            yaml.dump(output, f, default_flow_style=False)
        st.success("Saved to hitl_gate1_decisions.yaml ✅")
    
    st.divider()
    st.markdown("**Jump to candidate:**")
    jump_idx = st.number_input("Index (0-based)", min_value=0, 
                                max_value=max(0, total_queue - 1), 
                                value=st.session_state.current_idx)
    if jump_idx != st.session_state.current_idx:
        st.session_state.current_idx = jump_idx
        st.rerun()


# ── Main review panel ──────────────────────────────────────────────────────────

if not review_queue:
    st.success("✅ No candidates need human review. All decisions are pre-decided by rules.")
    st.stop()

idx = st.session_state.current_idx
if idx >= len(review_queue):
    st.balloons()
    st.success("🎉 You've reviewed all candidates in the queue!")
    st.stop()

current = review_queue[idx]
cid = current["candidate_id"]
raw = raw_candidates.get(cid, {})

# ── Candidate header ───────────────────────────────────────────────────────────
col_hdr1, col_hdr2, col_hdr3 = st.columns([3, 1, 1])

with col_hdr1:
    st.subheader(f"Candidate {idx + 1} / {len(review_queue)}: {current['name']}")
    st.caption(f"ID: {cid}")

with col_hdr2:
    score = current["composite_score"]
    color = "🔴" if score > 0.7 else "🟡" if score > 0.4 else "🟢"
    st.metric("Honeypot Score", f"{color} {score:.2f}")

with col_hdr3:
    current_decision = st.session_state.decisions.get(cid, None)
    if current_decision:
        badge = "KEEP" if current_decision == "KEEP" else "DISCARD"
        st.metric("Your Decision", badge)

st.divider()

# ── Triggered Rules Table ─────────────────────────────────────────────────────
st.markdown("### ⚠️ Triggered Rules")

if current["triggered_rules"]:
    rules_table = []
    for rule in current["triggered_rules"]:
        conf = rule["confidence"]
        severity = "🔴 HARD" if conf >= 1.0 else "🟡 SOFT"
        rules_table.append({
            "Severity": severity,
            "Confidence": f"{conf:.0%}",
            "Rule ID": rule["rule_id"],
            "Error Details": rule["detail"]
        })
    st.table(pd.DataFrame(rules_table))
else:
    st.info("No rules triggered.")

st.divider()

# ── Candidate Profile Structured Section ──────────────────────────────────────
st.markdown("### 📄 Candidate Profile Data")

# 1. Profile Metadata Table
col_profile1, col_profile2 = st.columns([1, 1])

# Extract graduation year
edu_list = raw.get("education") or []
grads = [int(e.get("end_year") or e.get("graduation_year", 0)) for e in edu_list if e.get("end_year") or e.get("graduation_year")]
grad_yr = max(grads) if grads else "N/A"

# Skills metrics
skills = raw.get("skills", [])
expert_count = sum(1 for s in skills if str(s.get("proficiency") or s.get("proficiency_level", "")).lower() == "expert")

# Jobs metrics
jobs = raw.get("career_history") or raw.get("work_experience") or []
signals = raw.get("redrob_signals") or raw.get("signals") or {}

# expected salary range lpa
salary_min = safe_get(signals, "expected_salary_range_inr_lpa", "min")
salary_max = safe_get(signals, "expected_salary_range_inr_lpa", "max")
salary_range = f"{salary_min} - {salary_max} LPA" if salary_min and salary_max else "N/A"

with col_profile1:
    st.markdown("**Overview Details**")
    overview_table = [
        {"Field": "Claimed YOE", "Value": str(safe_get(raw, "profile", "years_of_experience") or "N/A")},
        {"Field": "Graduation Year", "Value": str(grad_yr)},
        {"Field": "Current Title", "Value": str(safe_get(raw, "profile", "current_title") or "N/A")},
        {"Field": "Current Company", "Value": str(safe_get(raw, "profile", "current_company") or "N/A")},
        {"Field": "Location", "Value": str(safe_get(raw, "profile", "location") or safe_get(raw, "profile", "country") or "N/A")},
    ]
    st.table(pd.DataFrame(overview_table))

with col_profile2:
    st.markdown("**Platform Activity Signals**")
    activity_table = [
        {"Signal": "Total Skills", "Value": str(len(skills))},
        {"Signal": "Expert Skills", "Value": str(expert_count)},
        {"Signal": "Total Jobs Listed", "Value": str(len(jobs))},
        {"Signal": "Last Active Date", "Value": str(signals.get("last_active_date") or "N/A")},
        {"Signal": "Open to Work", "Value": str(signals.get("open_to_work_flag") if signals.get("open_to_work_flag") is not None else "N/A")},
        {"Signal": "Expected Salary", "Value": salary_range},
        {"Signal": "Notice Period", "Value": f"{signals.get('notice_period_days', 'N/A')} Days"},
    ]
    st.table(pd.DataFrame(activity_table))

# 2. Skills Table
st.markdown("**Skills List**")
if skills:
    skills_table = []
    for s in skills:
        skills_table.append({
            "Skill Name": s.get("name") or s.get("skill_name", ""),
            "Proficiency": s.get("proficiency") or s.get("proficiency_level", ""),
            "Duration (Months)": s.get("duration_months") or int(s.get("years_used", 0) * 12),
            "Endorsements": s.get("endorsements", 0)
        })
    st.dataframe(pd.DataFrame(skills_table), use_container_width=True, hide_index=True)
else:
    st.info("No skills listed.")

# 3. Work History Table
st.markdown("**Career History**")
if jobs:
    jobs_table = []
    for j in jobs:
        jobs_table.append({
            "Company": j.get("company") or j.get("company_name", ""),
            "Title": j.get("title", ""),
            "Start Date": j.get("start_date") or j.get("start_year", ""),
            "End Date": j.get("end_date") or j.get("end_year") or "Current",
            "Duration (Months)": j.get("duration_months") or "N/A",
            "Industry / Size": f"{j.get('industry', 'N/A')} ({j.get('company_size', 'N/A')})",
            "Description": j.get("description", "")
        })
    st.dataframe(pd.DataFrame(jobs_table), use_container_width=True, hide_index=True)
else:
    st.info("No work history listed.")

# 4. Raw JSON Expander
with st.expander("Raw Candidate JSON"):
    st.json(raw, expanded=False)

st.divider()

# ── Decision buttons ───────────────────────────────────────────────────────────
st.markdown("### Your Decision")
st.markdown("""
**Guidelines:**
- **KEEP** — The triggers seem to be data quality issues (missing fields, edge cases) rather than intentional poisoning. The overall profile looks plausible.
- **DISCARD** — The logical contradictions are real. This candidate is a honeypot — their profile contains impossible claims.
""")

col_keep, col_discard, col_skip = st.columns([1, 1, 1])

with col_keep:
    if st.button("✅ KEEP (genuine candidate)", type="secondary", use_container_width=True):
        st.session_state.decisions[cid] = "KEEP"
        st.session_state.current_idx = min(idx + 1, len(review_queue) - 1)
        st.rerun()

with col_discard:
    if st.button("❌ DISCARD (honeypot confirmed)", type="primary", use_container_width=True):
        st.session_state.decisions[cid] = "DISCARD"
        st.session_state.current_idx = min(idx + 1, len(review_queue) - 1)
        st.rerun()

with col_skip:
    if st.button("⏭️ Skip (decide later)", use_container_width=True):
        st.session_state.current_idx = min(idx + 1, len(review_queue) - 1)
        st.rerun()

# ── Navigation ────────────────────────────────────────────────────────────────
st.divider()
nav1, nav2, nav3 = st.columns([1, 3, 1])
with nav1:
    if st.button("← Previous") and idx > 0:
        st.session_state.current_idx -= 1
        st.rerun()
with nav3:
    if st.button("Next →") and idx < len(review_queue) - 1:
        st.session_state.current_idx += 1
        st.rerun()
