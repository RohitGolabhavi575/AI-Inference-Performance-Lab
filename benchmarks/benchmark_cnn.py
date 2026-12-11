
import csv
import random
import statistics
import time
import platform
import os

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from torchvision.models import mobilenet_v2


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

MODEL_NAME = "MobileNetV2"
INPUT_SHAPE = (1, 3, 224, 224)
THREAD_CONFIGURATIONS = [1, 2, 4, 8]

ROUNDS = 5
WARMUP_ITERATIONS = 20
MEASUREMENT_ITERATIONS = 100

RANDOM_SEED = 42

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

RAW_FILE = RESULTS_DIR / f"mobilenet_v2_raw_{TIMESTAMP}.csv"
SUMMARY_FILE = RESULTS_DIR / f"mobilenet_v2_summary_{TIMESTAMP}.csv"


# --------------------------------------------------
# Model and input
# --------------------------------------------------

def create_model():
    model = mobilenet_v2(weights=None)
    model.eval()
    return model


def create_input():
    torch.manual_seed(RANDOM_SEED)
    return torch.randn(INPUT_SHAPE, dtype=torch.float32)


# --------------------------------------------------
# Benchmark one configuration
# --------------------------------------------------

def benchmark_configuration(
    model,
    input_tensor,
    num_threads,
    round_number,
    process,
):

    torch.set_num_threads(num_threads)

    # Warm-up
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            output = model(input_tensor)

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Model produced invalid output")

    latencies = []

    # Measure individual inference latency.
    with torch.inference_mode():

        total_start = time.perf_counter()

        for iteration in range(1, MEASUREMENT_ITERATIONS + 1):

            start = time.perf_counter()

            output = model(input_tensor)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed * 1000)

        total_elapsed = time.perf_counter() - total_start

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Invalid model output during measurement")

    # Process-level memory snapshot, not model-only memory.
    memory_mb = process.memory_info().rss / (1024 ** 2)

    return {
        "round": round_number,
        "threads": num_threads,
        "latencies": latencies,
        "throughput": MEASUREMENT_ITERATIONS / total_elapsed,
        "memory_mb": memory_mb,
    }


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    torch.manual_seed(RANDOM_SEED)

    print("=" * 75)
    print("MOBILENETV2 CPU INFERENCE BENCHMARK")
    print("=" * 75)

    print("PyTorch:", torch.__version__)
    print("Platform:", platform.platform())
    print("Logical CPUs:", os.cpu_count())
    print("CPU capability:", torch.backends.cpu.get_cpu_capability())
    print("Input shape:", INPUT_SHAPE)
    print("Data type: FP32")
    print("Device: CPU")

    print("\nInitializing model...")

    model = create_model()
    input_tensor = create_input()

    parameters = sum(p.numel() for p in model.parameters())

    print("Parameters:", parameters)
    print("Model initialized.")

    process = psutil.Process(os.getpid())

    # Inter-op thread count remains unchanged throughout.
    interop_threads = torch.get_num_interop_threads()
    print("Inter-op threads:", interop_threads)

    configurations = []

    rng = random.Random(RANDOM_SEED)

    raw_results = []
    summary_results = []

    for round_number in range(1, ROUNDS + 1):

        round_configurations = THREAD_CONFIGURATIONS.copy()
        rng.shuffle(round_configurations)

        print(f"\nROUND {round_number}/{ROUNDS}")

        for threads in round_configurations:

            print(f"Benchmarking with {threads} thread(s)...")

            result = benchmark_configuration(
                model=model,
                input_tensor=input_tensor,
                num_threads=threads,
                round_number=round_number,
                process=process,
            )

            latencies = result["latencies"]

            for iteration, latency in enumerate(latencies, start=1):
                raw_results.append({
                    "round": round_number,
                    "threads": threads,
                    "iteration": iteration,
                    "latency_ms": latency,
                })

            sorted_latencies = sorted(latencies)

            p95_index = int(0.95 * len(sorted_latencies)) - 1

            summary_results.append({
                "round": round_number,
                "threads": threads,
                "samples": len(latencies),
                "mean_ms": statistics.mean(latencies),
                "median_ms": statistics.median(latencies),
                "p95_ms": sorted_latencies[p95_index],
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "throughput_images_per_sec": result["throughput"],
                "process_rss_mb": result["memory_mb"],
            })

    # --------------------------------------------------
    # Save raw measurements
    # --------------------------------------------------

    with RAW_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "round",
                "threads",
                "iteration",
                "latency_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(raw_results)

    # --------------------------------------------------
    # Aggregate across rounds
    # --------------------------------------------------

    final_summary = []

    for threads in THREAD_CONFIGURATIONS:

        round_data = [
            row for row in summary_results
            if row["threads"] == threads
        ]

        all_latencies = [
            row["latency_ms"]
            for row in raw_results
            if row["threads"] == threads
        ]

        sorted_latencies = sorted(all_latencies)
        p95_index = int(0.95 * len(sorted_latencies)) - 1

        final_summary.append({
            "threads": threads,
            "samples": len(all_latencies),
            "mean_ms": statistics.mean(all_latencies),
            "median_ms": statistics.median(all_latencies),
            "p95_ms": sorted_latencies[p95_index],
            "min_ms": min(all_latencies),
            "max_ms": max(all_latencies),
            "mean_throughput": statistics.mean(
                row["throughput_images_per_sec"]
                for row in round_data
            ),
            "mean_process_rss_mb": statistics.mean(
                row["process_rss_mb"]
                for row in round_data
            ),
        })

    with SUMMARY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(final_summary[0].keys()),
        )

        writer.writeheader()
        writer.writerows(final_summary)

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 105)
    print("FINAL SUMMARY")
    print("=" * 105)

    print(
        f"{'Threads':>8} "
        f"{'Mean':>10} "
        f"{'Median':>10} "
        f"{'P95':>10} "
        f"{'Throughput':>14} "
        f"{'RSS (MB)':>12}"
    )

    for row in final_summary:

        print(
            f"{row['threads']:>8} "
            f"{row['mean_ms']:>10.3f} "
            f"{row['median_ms']:>10.3f} "
            f"{row['p95_ms']:>10.3f} "
            f"{row['mean_throughput']:>14.2f} "
            f"{row['mean_process_rss_mb']:>12.1f}"
        )

    print("\nFiles saved:")
    print("Raw:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
