"""
Schema validation module for Stage 1.
Validates each candidate against candidate_schema.json.
Collects per-field error rates to identify structural data quality issues.
"""

import orjson
import jsonschema
from jsonschema import Draft7Validator
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Tuple
from tqdm import tqdm


def load_schema(path: str = "candidate_schema.json") -> Tuple[Dict, Draft7Validator]:
    """Load and compile the JSON schema for fast repeated validation."""
    with open(path, "rb") as f:
        schema = orjson.loads(f.read())
    # Pre-compile the schema for performance
    validator = Draft7Validator(schema)
    return schema, validator


def validate_single(candidate: Dict, validator: Draft7Validator) -> List[str]:
    """
    Validate one candidate. Returns list of error message strings.
    Empty list means valid.
    """
    errors = []
    for error in validator.iter_errors(candidate):
        # Include the JSON path to the failing field for precise reporting
        path = " -> ".join(str(p) for p in error.absolute_path) or "root"
        errors.append(f"[{path}] {error.message}")
    return errors


def validate_all(
    candidates: List[Dict],
    validator: Draft7Validator,
    max_errors_per_candidate: int = 5,
) -> Dict:
    """
    Validate all candidates and collect aggregate statistics.
    
    Returns a dict with:
      total              — int: total candidates validated
      valid_count        — int: candidates with zero schema errors
      invalid_count      — int: candidates with >= 1 schema error
      error_rate         — float: fraction of candidates with errors
      field_error_counts — dict: {field_path -> error_count}
      error_type_counts  — dict: {error_message_template -> count}
      invalid_candidates — list of {candidate_id, errors} for invalid ones
    """
    total = 0
    valid_count = 0
    invalid_count = 0
    field_error_counts = defaultdict(int)
    error_type_counts = defaultdict(int)
    invalid_candidates = []

    for candidate in tqdm(candidates, desc="Schema validation"):
        total += 1
        errors = validate_single(candidate, validator)
        
        if not errors:
            valid_count += 1
        else:
            invalid_count += 1
            # Collect per-field and per-type stats
            for err in errors[:max_errors_per_candidate]:
                # Extract field path from "[path] message" format
                if err.startswith("["):
                    bracket_end = err.index("]")
                    field_path = err[1:bracket_end]
                    message = err[bracket_end + 2:]
                else:
                    field_path = "unknown"
                    message = err
                
                field_error_counts[field_path] += 1
                # Normalize message to a template (strip variable parts)
                msg_template = message.split("'")[0].strip() if "'" in message else message[:50]
                error_type_counts[msg_template] += 1
            
            if invalid_candidates is not None:
                invalid_candidates.append({
                    "candidate_id": candidate.get("candidate_id", "UNKNOWN"),
                    "errors": errors[:max_errors_per_candidate],
                })
    
    return {
        "total": total,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "error_rate": round(invalid_count / total, 4) if total > 0 else 0.0,
        "field_error_counts": dict(sorted(field_error_counts.items(), key=lambda x: -x[1])),
        "error_type_counts": dict(sorted(error_type_counts.items(), key=lambda x: -x[1])),
        "invalid_candidates": invalid_candidates[:500],  # Cap at 500 for memory
    }


def print_validation_report(stats: Dict):
    """Print a formatted validation report to stdout."""
    print("\n" + "="*60)
    print("SCHEMA VALIDATION REPORT")
    print("="*60)
    print(f"Total candidates   : {stats['total']:>10,}")
    print(f"Valid (0 errors)   : {stats['valid_count']:>10,}  ({(1 - stats['error_rate'])*100:.1f}%)")
    print(f"Invalid (>= 1 err) : {stats['invalid_count']:>10,}  ({stats['error_rate']*100:.1f}%)")
    
    if stats["field_error_counts"]:
        print("\nTop fields with schema errors:")
        for field, count in list(stats["field_error_counts"].items())[:15]:
            bar = "=" * min(40, count // max(1, stats["total"] // 40))
            print(f"  {field:40s} {count:>6,}  {bar}")
    
    if stats["error_type_counts"]:
        print("\nTop error types:")
        for err_type, count in list(stats["error_type_counts"].items())[:10]:
            print(f"  [{count:>6,}]  {err_type[:70]}")
    
    if stats["invalid_candidates"]:
        print(f"\nFirst 3 invalid candidate examples:")
        for entry in stats["invalid_candidates"][:3]:
            print(f"  {entry['candidate_id']}:")
            for err in entry["errors"][:2]:
                print(f"    - {err[:100]}")
