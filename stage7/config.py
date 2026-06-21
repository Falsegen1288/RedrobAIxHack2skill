import os, sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _SCRIPT_DIR)

from pathlib import Path

STAGE6_REASONED_CSV = Path("stage6/stage6_reasoned.csv")   # input, 500 rows
STAGE4_CLEAN_JSONL  = Path("stage4/stage4_clean.jsonl")                          # input, 500 lines

STAGE7_DIR = Path("stage7")
STAGE7_DIR.mkdir(exist_ok=True)
STAGE7_CLEAN_JSONL = STAGE7_DIR / "stage7_clean.jsonl"   # output, exactly 100 rows

SUBMISSION_CSV = Path("submission.csv")   # output, exactly 100 rows, project root

TOP_N_FINAL = 100
