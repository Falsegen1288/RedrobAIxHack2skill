import os, sys
from pathlib import Path

# Set working directory to project root and add stage2 and root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_PROJECT_ROOT))

import orjson
import yaml
from tqdm import tqdm


def load_decisions(decisions_path: str = "stage2/hitl_gate1_decisions.yaml") -> dict:
    """Load human and auto decisions from YAML."""
    if not Path(decisions_path).exists():
        raise FileNotFoundError(f"Decisions file {decisions_path} not found. Please review and save decisions in Streamlit first.")
        
    with open(decisions_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_discard_set(decisions: dict) -> set:
    """
    Build the full set of candidate_ids to discard:
      1. All auto-discarded by rule engine
      2. All marked DISCARD by human reviewer
    """
    discard_set = set(decisions.get("auto_discard_ids", []))
    
    for cid, decision in decisions.get("decisions", {}).items():
        if decision == "DISCARD":
            discard_set.add(cid)
            
    return discard_set


def apply_decisions(
    input_path: str = "stage1/stage1_clean.jsonl",
    output_path: str = "stage2/stage2_clean.jsonl",
    decisions_path: str = "stage2/hitl_gate1_decisions.yaml"
):
    print("\n" + "="*50)
    print("APPLYING HONEYPOT DECISIONS (HITL GATE 1)")
    print("="*50)
    
    # 1. Load decisions
    try:
        decisions = load_decisions(decisions_path)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return
        
    discard_set = build_discard_set(decisions)
    print(f"Loaded decisions from {decisions_path}")
    print(f"Total candidate IDs marked for discarding: {len(discard_set):,}")
    
    # 2. Select input file
    in_file = Path(input_path)
    if not in_file.exists():
        in_file = Path("candidates.jsonl")
    print(f"Streaming from input: {in_file.name}")
    print(f"Writing clean pool to: {output_path}")
    
    # 3. Filter candidates
    total = 0
    kept = 0
    discarded = 0
    
    with open(in_file, "rb") as f_in, open(output_path, "wb") as f_out:
        for line in tqdm(f_in, desc="Filtering candidates"):
            line = line.strip()
            if not line:
                continue
            try:
                candidate = orjson.loads(line)
                cid = candidate.get("candidate_id")
                total += 1
                
                if cid in discard_set:
                    discarded += 1
                else:
                    f_out.write(line + b"\n")
                    kept += 1
            except Exception as e:
                print(f"[WARN] Error processing candidate line: {e}")
                continue
                
    print("\n" + "="*50)
    print("FILTERING COMPLETE")
    print("="*50)
    print(f"Total candidates processed : {total:>8,}")
    print(f"Candidates kept            : {kept:>8,}  ({kept/max(1,total)*100:.2f}%)")
    print(f"Candidates discarded       : {discarded:>8,}  ({discarded/max(1,total)*100:.2f}%)")
    print(f"Clean output saved to      : {output_path}")


if __name__ == "__main__":
    apply_decisions()
