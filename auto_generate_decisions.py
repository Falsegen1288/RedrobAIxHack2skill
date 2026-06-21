import os
from pathlib import Path

# Change working directory to the directory of this script to resolve paths correctly
os.chdir(Path(__file__).resolve().parent)

import orjson
import yaml

def auto_generate():
    print("Generating hitl_gate1_decisions.yaml automatically...")
    
    if not Path("honeypot_scan_results.json").exists():
        print("[ERROR] honeypot_scan_results.json not found. Run run_honeypot_scan.py first.")
        return
        
    with open("honeypot_scan_results.json", "rb") as f:
        all_results = orjson.loads(f.read())
        
    auto_discard_ids = []
    auto_clean_ids = []
    decisions = {}
    
    for r in all_results:
        cid = r["candidate_id"]
        flag = r["review_flag"]
        
        if flag == "AUTO_DISCARD":
            auto_discard_ids.append(cid)
        elif flag == "CLEAN":
            auto_clean_ids.append(cid)
        elif flag == "NEEDS_HUMAN_REVIEW":
            # Default to KEEP for soft triggers to preserve candidate pool breadth
            decisions[cid] = "KEEP"
            
    output = {
        "hitl_gate": 1,
        "decisions": decisions,
        "auto_discard_ids": auto_discard_ids,
        "auto_clean_ids": auto_clean_ids
    }
    
    with open("hitl_gate1_decisions.yaml", "w", encoding="utf-8") as f:
        yaml.dump(output, f, default_flow_style=False)
        
    print("\n" + "="*50)
    print("DECISION GENERATION COMPLETE")
    print("="*50)
    print(f"Auto-discarded (Honeypots)  : {len(auto_discard_ids):>8,}")
    # Count of keeping in decisions
    print(f"Kept from review queue      : {len(decisions):>8,}")
    print(f"Auto-clean                  : {len(auto_clean_ids):>8,}")
    print("Saved decisions to hitl_gate1_decisions.yaml")


if __name__ == "__main__":
    auto_generate()
