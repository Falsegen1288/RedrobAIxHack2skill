"""
Benchmark three JSONL parsing strategies:
  A) stdlib json  — baseline, no dependencies
  B) orjson       — Rust-backed, typically 3-5x faster than stdlib
  C) pandas       — read_json with lines=True, good for tabular analysis

Measures:
  - Wall-clock time (median of 3 runs)
  - Peak RAM (RSS) during parse
  - Records parsed per second

Run with: python benchmark_parsers.py
"""

import os
from pathlib import Path

# Change working directory to the directory of this script to resolve paths correctly
os.chdir(Path(__file__).resolve().parent)

import time
import json
import gc
import statistics
import psutil

JSONL_PATH = "../candidates.jsonl"
SAMPLE_PATH = "../samples/sample_candidates.json"
N_RUNS = 3


def get_rss_mb() -> float:
    """Return current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def benchmark_stdlib_json(path: str) -> tuple[float, float, int]:
    """Parse with stdlib json. Returns (time_sec, peak_ram_mb, record_count)."""
    gc.collect()
    baseline_ram = get_rss_mb()
    start = time.perf_counter()
    records = []
    peak_ram = baseline_ram

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
                current_ram = get_rss_mb()
                if current_ram > peak_ram:
                    peak_ram = current_ram

    elapsed = time.perf_counter() - start
    return elapsed, peak_ram - baseline_ram, len(records)


def benchmark_orjson(path: str) -> tuple[float, float, int]:
    """Parse with orjson. Returns (time_sec, peak_ram_mb, record_count)."""
    import orjson
    gc.collect()
    baseline_ram = get_rss_mb()
    start = time.perf_counter()
    records = []
    peak_ram = baseline_ram

    with open(path, "rb") as f:  # orjson reads bytes, not str
        for line in f:
            line = line.strip()
            if line:
                records.append(orjson.loads(line))
                current_ram = get_rss_mb()
                if current_ram > peak_ram:
                    peak_ram = current_ram

    elapsed = time.perf_counter() - start
    return elapsed, peak_ram - baseline_ram, len(records)


def benchmark_pandas(path: str) -> tuple[float, float, int]:
    """
    Parse with pandas read_json. 
    Note: pandas flattens nested structures — useful for tabular profiling
    but loses nested arrays. We use it here only for speed comparison.
    """
    import pandas as pd
    gc.collect()
    baseline_ram = get_rss_mb()
    start = time.perf_counter()

    df = pd.read_json(path, lines=True)
    peak_ram = get_rss_mb() - baseline_ram

    elapsed = time.perf_counter() - start
    return elapsed, peak_ram, len(df)


def run_benchmark(name: str, fn, path: str, n_runs: int = N_RUNS):
    """Run a benchmark function n_runs times and report median stats."""
    times = []
    rams = []
    records = 0
    
    print(f"\n  Running {name} ({n_runs} runs)...")
    for i in range(n_runs):
        t, ram, records = fn(path)
        times.append(t)
        rams.append(ram)
        print(f"    Run {i+1}: {t:.2f}s, {ram:.0f}MB RAM delta, {records:,} records")
    
    return {
        "parser": name,
        "median_time_sec": round(statistics.median(times), 3),
        "median_ram_delta_mb": round(statistics.median(rams), 1),
        "records_per_sec": round(records / statistics.median(times)),
        "record_count": records,
    }


if __name__ == "__main__":
    if not Path(JSONL_PATH).exists():
        print(f"WARNING: {JSONL_PATH} not found. Running on sample instead.")
        JSONL_PATH = SAMPLE_PATH

    print(f"Benchmarking parsers on: {JSONL_PATH}")
    print(f"File size: {Path(JSONL_PATH).stat().st_size / 1024 / 1024:.1f} MB")
    print("="*60)

    results = []
    results.append(run_benchmark("stdlib json", benchmark_stdlib_json, JSONL_PATH))
    results.append(run_benchmark("orjson",      benchmark_orjson,      JSONL_PATH))
    results.append(run_benchmark("pandas",      benchmark_pandas,      JSONL_PATH))

    print("\n" + "="*60)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*60)

    try:
        from tabulate import tabulate
    except ImportError:
        def tabulate(rows, headers=None):
            if not rows:
                return ""
            col_widths = [max(len(str(val)) for val in col) for col in zip(*(rows + ([headers] if headers else [])))]
            line = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
            result = []
            if headers:
                result.append(line)
                result.append("| " + " | ".join(str(val).ljust(w) for val, w in zip(headers, col_widths)) + " |")
                result.append(line.replace("+", "|")) # separator line
            for row in rows:
                result.append("| " + " | ".join(str(val).ljust(w) for val, w in zip(row, col_widths)) + " |")
            result.append(line)
            return "\n".join(result)
    table = [[
        r["parser"],
        f"{r['median_time_sec']:.3f}s",
        f"{r['median_ram_delta_mb']:.0f} MB",
        f"{r['records_per_sec']:,} rec/s",
    ] for r in results]
    
    print(tabulate(table, headers=["Parser", "Median Time", "RAM Delta", "Throughput"]))

    fastest = min(results, key=lambda x: x["median_time_sec"])
    print(f"\n[RECOMMENDED] PARSER: {fastest['parser']}")
    print(f"   Reason: fastest at {fastest['median_time_sec']:.2f}s "
          f"({fastest['records_per_sec']:,} records/sec)")
    
    # Save results
    import orjson
    with open("benchmark_parser_results.json", "wb") as f:
        f.write(orjson.dumps(results, option=orjson.OPT_INDENT_2))
    print("\nResults saved to benchmark_parser_results.json")
