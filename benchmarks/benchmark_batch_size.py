
import csv
import random
import statistics
import time
import os

from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from torchvision.models import mobilenet_v2


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

MODEL_NAME = "MobileNetV2"

BATCH_SIZES = [1, 2, 4, 8, 16]
NUM_THREADS = 4

ROUNDS = 5
WARMUP_ITERATIONS = 10
MEASUREMENT_ITERATIONS = 50

RANDOM_SEED = 42

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

RAW_FILE = RESULTS_DIR / f"batch_size_raw_{TIMESTAMP}.csv"
SUMMARY_FILE = RESULTS_DIR / f"batch_size_summary_{TIMESTAMP}.csv"


# --------------------------------------------------
# Model initialization
# --------------------------------------------------

def create_model():
    model = mobilenet_v2(weights=None)
    model.eval()
    return model


def create_input(batch_size):
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED + batch_size)

    return torch.randn(
        batch_size,
        3,
        224,
        224,
        generator=generator,
        dtype=torch.float32,
    )


# --------------------------------------------------
# Benchmark one batch-size configuration
# --------------------------------------------------

def benchmark_configuration(
    model,
    batch_size,
    round_number,
    process,
):

    input_tensor = create_input(batch_size)

    # Warm-up
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            output = model(input_tensor)

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Invalid output during warm-up")

    latencies = []

    # Individual batch latency measurements
    with torch.inference_mode():

        block_start = time.perf_counter()

        for iteration in range(1, MEASUREMENT_ITERATIONS + 1):

            start = time.perf_counter()

            output = model(input_tensor)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed * 1000)

        block_elapsed = time.perf_counter() - block_start

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Invalid output during measurement")

    total_images = batch_size * MEASUREMENT_ITERATIONS

    throughput = total_images / block_elapsed

    memory_mb = process.memory_info().rss / (1024 ** 2)

    return {
        "round": round_number,
        "batch_size": batch_size,
        "latencies": latencies,
        "block_elapsed_ms": block_elapsed * 1000,
        "throughput": throughput,
        "memory_mb": memory_mb,
    }


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(NUM_THREADS)

    print("=" * 80)
    print("MOBILENETV2 BATCH-SIZE SCALING EXPERIMENT")
    print("=" * 80)

    print("PyTorch:", torch.__version__)
    print("CPU capability:", torch.backends.cpu.get_cpu_capability())
    print("Logical CPUs:", os.cpu_count())
    print("Model:", MODEL_NAME)
    print("Threads:", NUM_THREADS)
    print("Precision: FP32")
    print("Device: CPU")

    print("\nInitializing model...")

    model = create_model()
    process = psutil.Process(os.getpid())

    print("Model initialized.")

    rng = random.Random(RANDOM_SEED)

    raw_results = []
    round_results = []

    total_configurations = ROUNDS * len(BATCH_SIZES)
    completed = 0

    # --------------------------------------------------
    # Execute experiments
    # --------------------------------------------------

    for round_number in range(1, ROUNDS + 1):

        batch_order = BATCH_SIZES.copy()
        rng.shuffle(batch_order)

        print(f"\nROUND {round_number}/{ROUNDS}")

        for batch_size in batch_order:

            completed += 1

            print(
                f"[{completed}/{total_configurations}] "
                f"Batch size: {batch_size}"
            )

            result = benchmark_configuration(
                model=model,
                batch_size=batch_size,
                round_number=round_number,
                process=process,
            )

            for iteration, latency in enumerate(
                result["latencies"], start=1
            ):
                raw_results.append({
                    "round": round_number,
                    "batch_size": batch_size,
                    "iteration": iteration,
                    "batch_latency_ms": latency,
                    "per_image_latency_ms": latency / batch_size,
                })

            sorted_latencies = sorted(result["latencies"])

            p95_index = int(0.95 * len(sorted_latencies)) - 1

            round_results.append({
                "round": round_number,
                "batch_size": batch_size,
                "samples": len(result["latencies"]),
                "mean_batch_latency_ms": statistics.mean(
                    result["latencies"]
                ),
                "median_batch_latency_ms": statistics.median(
                    result["latencies"]
                ),
                "p95_batch_latency_ms": sorted_latencies[p95_index],
                "mean_per_image_latency_ms": (
                    statistics.mean(result["latencies"]) / batch_size
                ),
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
                "batch_size",
                "iteration",
                "batch_latency_ms",
                "per_image_latency_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(raw_results)

    # --------------------------------------------------
    # Aggregate round-level results
    # --------------------------------------------------

    final_summary = []

    for batch_size in BATCH_SIZES:

        rows = [
            row for row in round_results
            if row["batch_size"] == batch_size
        ]

        all_latencies = [
            row["batch_latency_ms"]
            for row in raw_results
            if row["batch_size"] == batch_size
        ]

        sorted_latencies = sorted(all_latencies)
        p95_index = int(0.95 * len(sorted_latencies)) - 1

        final_summary.append({
            "batch_size": batch_size,
            "samples": len(all_latencies),
            "median_batch_latency_ms": statistics.median(
                all_latencies
            ),
            "p95_batch_latency_ms": sorted_latencies[p95_index],
            "median_per_image_latency_ms": statistics.median(
                latency / batch_size for latency in all_latencies
            ),
            "mean_throughput_images_per_sec": statistics.mean(
                row["throughput_images_per_sec"] for row in rows
            ),
            "mean_process_rss_mb": statistics.mean(
                row["process_rss_mb"] for row in rows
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

    print("\n" + "=" * 110)
    print("FINAL SUMMARY")
    print("=" * 110)

    print(
        f"{'Batch':>7} "
        f"{'Batch Latency':>15} "
        f"{'P95':>12} "
        f"{'Per-image':>13} "
        f"{'Throughput':>15} "
        f"{'RSS MB':>10}"
    )

    for row in final_summary:

        print(
            f"{row['batch_size']:>7} "
            f"{row['median_batch_latency_ms']:>15.3f} "
            f"{row['p95_batch_latency_ms']:>12.3f} "
            f"{row['median_per_image_latency_ms']:>13.3f} "
            f"{row['mean_throughput_images_per_sec']:>15.2f} "
            f"{row['mean_process_rss_mb']:>10.1f}"
        )

    print("\nFiles saved:")
    print("Raw:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
