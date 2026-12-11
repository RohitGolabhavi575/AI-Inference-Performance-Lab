
import csv
import random
import platform
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

import torch


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

MATRIX_SIZES = [512, 1024, 2048]
THREAD_CONFIGURATIONS = [1, 2, 4, 8]

ROUNDS = 5
WARMUP_ITERATIONS = 5
MEASUREMENT_ITERATIONS = 20

RANDOM_SEED = 42

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

RAW_FILE = RESULTS_DIR / f"matmul_raw_{TIMESTAMP}.csv"
SUMMARY_FILE = RESULTS_DIR / f"matmul_summary_{TIMESTAMP}.csv"


# --------------------------------------------------
# Benchmark function
# --------------------------------------------------

def benchmark_configuration(
    matrix_size: int,
    num_threads: int,
    round_number: int,
):
    torch.set_num_threads(num_threads)

    # Generate inputs outside the timed region.
    torch.manual_seed(RANDOM_SEED + matrix_size)

    A = torch.randn(matrix_size, matrix_size)
    B = torch.randn(matrix_size, matrix_size)

    # Warm-up iterations.
    for _ in range(WARMUP_ITERATIONS):
        C = A @ B

    # Sanity check.
    if not torch.isfinite(C).all().item():
        raise RuntimeError("Invalid matrix multiplication output")

    timings = []

    # Actual measurements.
    for iteration in range(1, MEASUREMENT_ITERATIONS + 1):
        start = time.perf_counter()

        C = A @ B

        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

        # Prevent accidental removal of the result from the workload.
        if iteration == MEASUREMENT_ITERATIONS:
            if not torch.isfinite(C).all().item():
                raise RuntimeError("Invalid output during measurement")

    return [
        {
            "matrix_size": matrix_size,
            "threads": num_threads,
            "round": round_number,
            "iteration": iteration,
            "latency_ms": latency,
        }
        for iteration, latency in enumerate(timings, start=1)
    ]


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    print("=" * 70)
    print("CPU MATRIX MULTIPLICATION PERFORMANCE EXPERIMENT")
    print("=" * 70)

    print("PyTorch:", torch.__version__)
    print("CPU capability:", torch.backends.cpu.get_cpu_capability())
    print("Platform:", platform.platform())
    print("Logical CPU count:", torch.get_num_threads())

    print("\nExperiment configuration:")
    print("Matrix sizes:", MATRIX_SIZES)
    print("Thread configurations:", THREAD_CONFIGURATIONS)
    print("Rounds:", ROUNDS)
    print("Warm-up iterations:", WARMUP_ITERATIONS)
    print("Measurement iterations:", MEASUREMENT_ITERATIONS)

    raw_results = []

    random_generator = random.Random(RANDOM_SEED)

    total_configurations = (
        len(MATRIX_SIZES)
        * len(THREAD_CONFIGURATIONS)
        * ROUNDS
    )

    completed = 0

    # Randomize execution order independently in each round.
    for round_number in range(1, ROUNDS + 1):

        configurations = [
            (matrix_size, threads)
            for matrix_size in MATRIX_SIZES
            for threads in THREAD_CONFIGURATIONS
        ]

        random_generator.shuffle(configurations)

        print(f"\nROUND {round_number}/{ROUNDS}")

        for matrix_size, threads in configurations:

            completed += 1

            print(
                f"[{completed}/{total_configurations}] "
                f"Matrix: {matrix_size} | Threads: {threads}"
            )

            measurements = benchmark_configuration(
                matrix_size=matrix_size,
                num_threads=threads,
                round_number=round_number,
            )

            raw_results.extend(measurements)

    # --------------------------------------------------
    # Save raw measurements
    # --------------------------------------------------

    with RAW_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "matrix_size",
                "threads",
                "round",
                "iteration",
                "latency_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(raw_results)

    # --------------------------------------------------
    # Generate summary statistics
    # --------------------------------------------------

    summary_results = []

    for matrix_size in MATRIX_SIZES:

        for threads in THREAD_CONFIGURATIONS:

            timings = [
                row["latency_ms"]
                for row in raw_results
                if row["matrix_size"] == matrix_size
                and row["threads"] == threads
            ]

            sorted_timings = sorted(timings)

            p95_index = int(0.95 * len(sorted_timings)) - 1

            summary_results.append(
                {
                    "matrix_size": matrix_size,
                    "threads": threads,
                    "samples": len(timings),
                    "mean_ms": statistics.mean(timings),
                    "median_ms": statistics.median(timings),
                    "p95_ms": sorted_timings[p95_index],
                    "min_ms": min(timings),
                    "max_ms": max(timings),
                }
            )

    with SUMMARY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "matrix_size",
                "threads",
                "samples",
                "mean_ms",
                "median_ms",
                "p95_ms",
                "min_ms",
                "max_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(summary_results)

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    print(
        f"{'Matrix':>8} "
        f"{'Threads':>8} "
        f"{'Samples':>8} "
        f"{'Mean':>12} "
        f"{'Median':>12} "
        f"{'P95':>12}"
    )

    for result in summary_results:

        print(
            f"{result['matrix_size']:>8} "
            f"{result['threads']:>8} "
            f"{result['samples']:>8} "
            f"{result['mean_ms']:>12.3f} "
            f"{result['median_ms']:>12.3f} "
            f"{result['p95_ms']:>12.3f}"
        )

    print("\nFiles saved:")
    print("Raw measurements:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()

