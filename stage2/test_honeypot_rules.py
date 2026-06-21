import os, sys
from pathlib import Path

# Set working directory to project root and add to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.data_loader import load_sample
from honeypot_rules import evaluate_candidate

try:
    samples = load_sample()
    print(f"Testing rules on {len(samples)} sample candidates...")
    
    flagged_count = 0
    for idx, candidate in enumerate(samples[:15]):
        result = evaluate_candidate(candidate)
        print(f"\n[{result['review_flag']:22s}] {result['name']:30s} score={result['composite_score']:.2f}")
        for rule in result["triggered_rules"]:
            print(f"    -> {rule['rule_id']}: {rule['detail'][:100]}")
            flagged_count += 1
            
    print("\n[SUCCESS] Rule evaluation completed.")
except Exception as e:
    print(f"[FAIL] Rule evaluation failed: {e}")
