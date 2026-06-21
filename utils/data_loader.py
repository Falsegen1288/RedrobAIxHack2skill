import os
from pathlib import Path

# Change working directory to the project root to resolve paths correctly
os.chdir(Path(__file__).resolve().parent.parent)

import orjson
import json
from typing import Iterator, List, Dict, Any
import jsonschema
from tqdm import tqdm


def load_schema(schema_path: str = "candidate_schema.json") -> Dict:
    """Load and return the candidate JSON schema."""
    with open(schema_path, "rb") as f:
        return orjson.loads(f.read())


def stream_candidates(jsonl_path: str) -> Iterator[Dict[str, Any]]:
    """
    Stream candidates one at a time from the JSONL file.
    Yields each candidate as a dict. Skips and logs malformed rows.
    """
    path = Path(jsonl_path)
    print(f"[DEBUG] stream_candidates - CWD: {os.getcwd()} | path: {path} | resolved: {path.resolve()} | exists: {path.exists()}")
    if not path.exists():
        raise FileNotFoundError(f"Cannot find {jsonl_path}")
    
    with open(path, "rb") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield orjson.loads(line)
            except orjson.JSONDecodeError as e:
                print(f"[WARN] Line {line_num}: JSON decode error — {e}")
                continue


def load_sample(sample_path: str = "samples/sample_candidates.json") -> List[Dict[str, Any]]:
    """Load the 50-candidate sample file for development and benchmarking."""
    with open(sample_path, "rb") as f:
        return orjson.loads(f.read())


def validate_candidate(candidate: Dict, schema: Dict) -> List[str]:
    """
    Validate a candidate dict against the JSON schema.
    Returns a list of validation error messages (empty if valid).
    """
    errors = []
    try:
        jsonschema.validate(instance=candidate, schema=schema)
    except jsonschema.ValidationError as e:
        errors.append(str(e.message))
    except jsonschema.SchemaError as e:
        errors.append(f"Schema error: {e.message}")
    return errors


def load_all_to_memory(jsonl_path: str, max_rows: int = None) -> List[Dict[str, Any]]:
    """
    Load all candidates into memory as a list. 
    Use max_rows=50 during development, None for full run.
    Prints progress every 10,000 rows.
    """
    candidates = []
    for i, candidate in enumerate(tqdm(stream_candidates(jsonl_path), desc="Loading candidates")):
        candidates.append(candidate)
        if max_rows and i + 1 >= max_rows:
            break
    print(f"Loaded {len(candidates):,} candidates.")
    return candidates
