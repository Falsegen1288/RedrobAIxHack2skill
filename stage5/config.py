import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
STAGE4_CLEAN_JSONL = Path("stage4/stage4_clean.jsonl")             # input, 500 lines
STAGE4_SCORED_CSV  = Path("stage4/candidates_stage4_scored.csv")   # input, 100,000 rows

STAGE5_DIR = Path("stage5")
STAGE5_DIR.mkdir(exist_ok=True)
STAGE5_SCORED_CSV = STAGE5_DIR / "stage5_scored.csv"   # output, 500 rows

# ---------------------------------------------------------------------------
# Salary fit
# ---------------------------------------------------------------------------
JD_SALARY_MAX_LPA = 45
SALARY_TOLERANCE_LPA = 25   # salary_score reaches 0 at JD_SALARY_MAX_LPA + this = 70 LPA

# ---------------------------------------------------------------------------
# Notice period
# ---------------------------------------------------------------------------
NOTICE_GRACE_DAYS = 30      # <= this: full score
NOTICE_CEILING_DAYS = 180   # >= this: zero score

# ---------------------------------------------------------------------------
# Activity recency
# ---------------------------------------------------------------------------
ACTIVITY_GRACE_DAYS = 90        # <= this many days inactive: full score
ACTIVITY_HALF_LIFE_DAYS = 90    # score halves every additional ACTIVITY_HALF_LIFE_DAYS beyond grace

# ---------------------------------------------------------------------------
# GitHub
# ---------------------------------------------------------------------------
GITHUB_NO_ACCOUNT_SENTINEL = -1
GITHUB_ASSUMED_MAX = 100

# ---------------------------------------------------------------------------
# Family weights (must sum to 1.0)
# ---------------------------------------------------------------------------
FAMILY_WEIGHTS = {"A": 0.35, "B": 0.25, "C": 0.25, "D": 0.15}

# Within-family sub-component weights (each family's must sum to 1.0)
FAMILY_A_WEIGHTS = {"notice": 0.40, "response_rate": 0.25, "response_time": 0.15,
                     "open_to_work": 0.10, "activity_recency": 0.10}
FAMILY_B_WEIGHTS = {"github": 0.40, "recruiter_interest": 0.35, "interview_completion": 0.25}
FAMILY_C_WEIGHTS = {"salary": 0.60, "work_mode_relocation": 0.40}
FAMILY_D_WEIGHTS = {"verification": 0.30, "completeness": 0.30,
                     "offer_acceptance": 0.20, "assessment": 0.20}

# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------
COMPOSITE_WEIGHTS = {"semantic": 0.70, "behavioral": 0.30}
