import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

import json
import numpy as np
import pandas as pd
import config


def load_inputs():
    profiles_by_id = {}
    with open(config.STAGE4_CLEAN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            profiles_by_id[obj["candidate_id"]] = obj

    scored = pd.read_csv(config.STAGE4_SCORED_CSV)
    retrieved = scored[scored["SEMANTIC_ZONE"] == "RETRIEVED"][
        ["candidate_id", "SEMANTIC_SCORE", "SEMANTIC_RANK"]
    ].copy()

    jsonl_ids = set(profiles_by_id.keys())
    csv_ids = set(retrieved["candidate_id"])
    if jsonl_ids != csv_ids:
        only_jsonl = jsonl_ids - csv_ids
        only_csv = csv_ids - jsonl_ids
        print(f"FAIL: stage4_clean.jsonl and RETRIEVED rows in the CSV do not match "
              f"({len(only_jsonl)} only in jsonl, {len(only_csv)} only in csv).")
        sys.exit(1)

    print(f"OK: {len(jsonl_ids)} candidate_ids match exactly between stage4_clean.jsonl "
          f"and candidates_stage4_scored.csv's RETRIEVED rows.")
    return profiles_by_id, retrieved


def extract_signals(profiles_by_id, candidate_ids):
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
    return pd.DataFrame(rows)


def compute_family_a(df):
    notice = pd.to_numeric(df["notice_period_days"], errors="coerce")
    notice_score = pd.Series(0.5, index=df.index)
    has_notice = notice.notna()
    notice_score.loc[has_notice & (notice <= config.NOTICE_GRACE_DAYS)] = 1.0
    mid = has_notice & (notice > config.NOTICE_GRACE_DAYS) & (notice < config.NOTICE_CEILING_DAYS)
    span = config.NOTICE_CEILING_DAYS - config.NOTICE_GRACE_DAYS
    notice_score.loc[mid] = 1.0 - (notice[mid] - config.NOTICE_GRACE_DAYS) / span
    notice_score.loc[has_notice & (notice >= config.NOTICE_CEILING_DAYS)] = 0.0

    response_rate = pd.to_numeric(df["recruiter_response_rate"], errors="coerce").fillna(0.5)
    response_rate_score = response_rate.clip(0, 1)

    resp_time = pd.to_numeric(df["avg_response_time_hours"], errors="coerce")
    response_time_score = resp_time.rank(ascending=False, pct=True, na_option="keep").fillna(0.5)

    open_to_work_score = df["open_to_work_flag"].map(
        lambda v: 1.0 if v is True else (0.0 if v is False else 0.5)
    )

    last_active = pd.to_datetime(df["last_active_date"], errors="coerce")
    reference_date = last_active.max()
    if pd.isna(reference_date):
        reference_date = pd.Timestamp("2026-06-21")
    days_inactive = (reference_date - last_active).dt.days
    activity_score = pd.Series(0.5, index=df.index)
    has_active = days_inactive.notna()
    activity_score.loc[has_active & (days_inactive <= config.ACTIVITY_GRACE_DAYS)] = 1.0
    beyond = has_active & (days_inactive > config.ACTIVITY_GRACE_DAYS)
    activity_score.loc[beyond] = 0.5 ** (
        (days_inactive[beyond] - config.ACTIVITY_GRACE_DAYS) / config.ACTIVITY_HALF_LIFE_DAYS
    )

    w = config.FAMILY_A_WEIGHTS
    family_a = (
        w["notice"] * notice_score
        + w["response_rate"] * response_rate_score
        + w["response_time"] * response_time_score
        + w["open_to_work"] * open_to_work_score
        + w["activity_recency"] * activity_score
    )

    return family_a, {
        "notice_score": notice_score, "response_rate_score": response_rate_score,
        "response_time_score": response_time_score, "open_to_work_score": open_to_work_score,
        "activity_score": activity_score, "days_inactive": days_inactive,
    }


def compute_family_b(df):
    gh = pd.to_numeric(df["github_activity_score"], errors="coerce")
    github_score = pd.Series(0.0, index=df.index)
    no_account = gh.isna() | (gh == config.GITHUB_NO_ACCOUNT_SENTINEL)
    github_score.loc[no_account] = 0.0
    has_account = ~no_account
    github_score.loc[has_account] = (gh[has_account] / config.GITHUB_ASSUMED_MAX).clip(0, 1)

    saved = pd.to_numeric(df["saved_by_recruiters_30d"], errors="coerce")
    views = pd.to_numeric(df["profile_views_received_30d"], errors="coerce")
    saved_pct = saved.rank(ascending=True, pct=True, na_option="keep").fillna(0.5)
    views_pct = views.rank(ascending=True, pct=True, na_option="keep").fillna(0.5)
    recruiter_interest_score = (saved_pct + views_pct) / 2.0

    interview_rate = pd.to_numeric(df["interview_completion_rate"], errors="coerce").fillna(0.5)
    interview_score = interview_rate.clip(0, 1)

    w = config.FAMILY_B_WEIGHTS
    family_b = (
        w["github"] * github_score
        + w["recruiter_interest"] * recruiter_interest_score
        + w["interview_completion"] * interview_score
    )
    return family_b, {
        "github_score": github_score, "recruiter_interest_score": recruiter_interest_score,
        "interview_score": interview_score,
    }


def compute_family_c(df):
    min_salary = pd.to_numeric(df["expected_min_salary_lpa"], errors="coerce")
    salary_score = pd.Series(0.5, index=df.index)
    has_salary = min_salary.notna()
    salary_score.loc[has_salary & (min_salary <= config.JD_SALARY_MAX_LPA)] = 1.0
    over = has_salary & (min_salary > config.JD_SALARY_MAX_LPA)
    salary_score.loc[over] = (
        1.0 - (min_salary[over] - config.JD_SALARY_MAX_LPA) / config.SALARY_TOLERANCE_LPA
    ).clip(lower=0.0)

    def work_mode_score(row):
        mode = row.get("preferred_work_mode")
        relocate = row.get("willing_to_relocate")
        if mode is None or (isinstance(mode, float) and pd.isna(mode)):
            return 0.5
        mode_l = str(mode).strip().lower()
        if mode_l == "remote":
            if relocate is True:
                return 0.6
            if relocate is False:
                return 0.0
            return 0.3
        return 1.0

    work_mode_relocation_score = df.apply(work_mode_score, axis=1)

    w = config.FAMILY_C_WEIGHTS
    family_c = w["salary"] * salary_score + w["work_mode_relocation"] * work_mode_relocation_score
    return family_c, {"salary_score": salary_score, "work_mode_relocation_score": work_mode_relocation_score}


def compute_family_d(df):
    def bool_to_float(v):
        return 1.0 if v is True else 0.0

    verification_score = df.apply(
        lambda r: np.mean([
            bool_to_float(r["verified_email"]),
            bool_to_float(r["verified_phone"]),
            bool_to_float(r["linkedin_connected"]),
        ]), axis=1
    )

    completeness = pd.to_numeric(df["profile_completeness_score"], errors="coerce")
    completeness_norm = completeness.where(completeness <= 1.0, completeness / 100.0)
    completeness_score = completeness_norm.clip(0, 1).fillna(0.5)

    offer_rate = pd.to_numeric(df["offer_acceptance_rate"], errors="coerce")
    offer_score = pd.Series(0.5, index=df.index)
    has_offer = offer_rate.notna() & (offer_rate != -1)
    offer_score.loc[has_offer] = offer_rate[has_offer].clip(0, 1)

    def assessment_score_fn(scores_dict):
        if not scores_dict:
            return 0.5
        vals = list(scores_dict.values())
        return float(np.mean(vals)) / 100.0

    assessment_score = df["skill_assessment_scores"].map(assessment_score_fn).clip(0, 1)

    w = config.FAMILY_D_WEIGHTS
    family_d = (
        w["verification"] * verification_score
        + w["completeness"] * completeness_score
        + w["offer_acceptance"] * offer_score
        + w["assessment"] * assessment_score
    )
    return family_d, {
        "verification_score": verification_score, "completeness_score": completeness_score,
        "offer_score": offer_score, "assessment_score": assessment_score,
    }


def main():
    print("=" * 70)
    print("STAGE 5 -- BEHAVIORAL SIGNAL COMPOSITING")
    print("=" * 70)

    profiles_by_id, retrieved = load_inputs()
    candidate_ids = list(retrieved["candidate_id"])

    signals_df = extract_signals(profiles_by_id, candidate_ids)

    family_a, detail_a = compute_family_a(signals_df)
    family_b, detail_b = compute_family_b(signals_df)
    family_c, detail_c = compute_family_c(signals_df)
    family_d, detail_d = compute_family_d(signals_df)

    fw = config.FAMILY_WEIGHTS
    behavioral_raw = (
        fw["A"] * family_a + fw["B"] * family_b + fw["C"] * family_c + fw["D"] * family_d
    )

    out = signals_df[["candidate_id"]].copy()
    out["FAMILY_A_SCORE"] = family_a
    out["FAMILY_B_SCORE"] = family_b
    out["FAMILY_C_SCORE"] = family_c
    out["FAMILY_D_SCORE"] = family_d
    out["BEHAVIORAL_SCORE_RAW"] = behavioral_raw

    for d in (detail_a, detail_b, detail_c, detail_d):
        for k, v in d.items():
            out[k] = v

    out = out.merge(retrieved, on="candidate_id", how="left")

    def minmax(series):
        lo, hi = series.min(), series.max()
        if hi - lo < 1e-12:
            return pd.Series(0.5, index=series.index)
        return (series - lo) / (hi - lo)

    out["NORM_SEMANTIC_SCORE"] = minmax(out["SEMANTIC_SCORE"])
    out["NORM_BEHAVIORAL_SCORE"] = minmax(out["BEHAVIORAL_SCORE_RAW"])

    cw = config.COMPOSITE_WEIGHTS
    out["COMPOSITE_SCORE"] = (
        cw["semantic"] * out["NORM_SEMANTIC_SCORE"] + cw["behavioral"] * out["NORM_BEHAVIORAL_SCORE"]
    )

    assert len(out) == len(candidate_ids), "row count must be preserved through scoring"
    out.to_csv(config.STAGE5_SCORED_CSV, index=False)

    print(f"Scored {len(out)} candidates.")
    print(f"COMPOSITE_SCORE stats: min={out['COMPOSITE_SCORE'].min():.4f} "
          f"max={out['COMPOSITE_SCORE'].max():.4f} mean={out['COMPOSITE_SCORE'].mean():.4f}")
    print(f"Saved -> {config.STAGE5_SCORED_CSV}")
    print("=" * 70)
    print("STAGE 5 BEHAVIORAL SCORING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
