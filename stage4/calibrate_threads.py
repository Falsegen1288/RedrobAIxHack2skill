import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import subprocess
import time
import config


def run_one(num_threads: int) -> float:
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_thread_worker.py")
    result = subprocess.run(
        [sys.executable, worker_path, str(num_threads), str(config.CALIBRATION_SAMPLE_SIZE)],
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        print(f"  WARNING: worker for num_threads={num_threads} exited with code {result.returncode}")
        print(f"  stderr tail: {result.stderr[-500:]}")
        return float("inf")
    for line in result.stdout.splitlines():
        if line.startswith("RESULT:"):
            return float(line.split("RESULT:")[1])
    print(f"  WARNING: no RESULT line found in worker output for num_threads={num_threads}")
    return float("inf")


def main():
    print("=" * 70)
    print("STAGE 4 — THREAD COUNT CALIBRATION")
    print(f"Sweeping {config.THREAD_CANDIDATES} threads on a "
          f"{config.CALIBRATION_SAMPLE_SIZE}-document sample, each in a fresh subprocess.")
    print("(Fresh subprocesses are required because OMP_NUM_THREADS/MKL_NUM_THREADS "
          "are read once at first torch use and don't reliably change mid-process.)")
    print("=" * 70)

    results = {}
    for n in config.THREAD_CANDIDATES:
        print(f"Testing num_threads={n} ...")
        elapsed = run_one(n)
        results[str(n)] = elapsed
        print(f"  -> {elapsed:.2f}s for {config.CALIBRATION_SAMPLE_SIZE} docs "
              f"({config.CALIBRATION_SAMPLE_SIZE / elapsed:.1f} docs/sec)" if elapsed != float("inf") else "  -> FAILED")

    valid_results = {k: v for k, v in results.items() if v != float("inf")}
    if not valid_results:
        print("FAIL: every thread-count candidate failed. Falling back to num_threads=4.")
        winner = 4
    else:
        # Lowest elapsed time wins; ties broken toward the lower thread count.
        winner = int(min(valid_results.items(), key=lambda kv: (kv[1], int(kv[0])))[0])

    config_out = {
        "num_threads": winner,
        "all_results_seconds": results,
        "sample_size": config.CALIBRATION_SAMPLE_SIZE,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(config.THREAD_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_out, f, indent=2)

    print("=" * 70)
    print(f"WINNER: num_threads={winner}")
    print(f"Written to {config.THREAD_CONFIG_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
