
import csv
import gc
import os
import random
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from torchvision.models import (
    mobilenet_v2,
    resnet18,
    efficientnet_b0,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

NUM_THREADS = 4
BATCH_SIZE = 1
INPUT_SHAPE = (BATCH_SIZE, 3, 224, 224)

ROUNDS = 5
WARMUP_ITERATIONS = 20
MEASUREMENT_ITERATIONS = 100

RANDOM_SEED = 42

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

RAW_FILE = (
    RESULTS_DIR /
    f"architecture_raw_{TIMESTAMP}.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR /
    f"architecture_summary_{TIMESTAMP}.csv"
)


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

MODEL_FACTORIES = {
    "MobileNetV2": mobilenet_v2,
    "ResNet18": resnet18,
    "EfficientNetB0": efficientnet_b0,
}


def create_model(model_name):
    model = MODEL_FACTORIES[model_name](weights=None)
    model.eval()
    return model


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


# --------------------------------------------------
# BENCHMARK
# --------------------------------------------------

def benchmark_model(
    model_name,
    input_tensor,
    round_number,
    process,
):
    print(f"\nLoading {model_name}...")

    model = create_model(model_name)

    parameter_count = count_parameters(model)

    rss_after_load = (
        process.memory_info().rss / (1024 ** 2)
    )

    print(f"Parameters: {parameter_count:,}")
    print(f"RSS after model load: {rss_after_load:.1f} MB")

    # Warmup
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            output = model(input_tensor)

    if not torch.isfinite(output).all().item():
        raise RuntimeError(
            f"Non-finite output during warmup: {model_name}"
        )

    # Measured inference
    latencies = []

    with torch.inference_mode():

        block_start = time.perf_counter()

        for iteration in range(
            1,
            MEASUREMENT_ITERATIONS + 1
        ):
            start = time.perf_counter()

            output = model(input_tensor)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed * 1000)

        block_elapsed = time.perf_counter() - block_start

    if not torch.isfinite(output).all().item():
        raise RuntimeError(
            f"Non-finite output during measurement: {model_name}"
        )

    throughput = (
        BATCH_SIZE * MEASUREMENT_ITERATIONS
    ) / block_elapsed

    rss_after_benchmark = (
        process.memory_info().rss / (1024 ** 2)
    )

    sorted_latencies = sorted(latencies)

    p95_index = max(
        0,
        int(0.95 * len(sorted_latencies)) - 1
    )

    result = {
        "round": round_number,
        "model": model_name,
        "parameter_count": parameter_count,
        "samples": len(latencies),
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
        "throughput_images_per_sec": throughput,
        "rss_after_load_mb": rss_after_load,
        "rss_after_benchmark_mb": rss_after_benchmark,
    }

    del output
    del model
    gc.collect()

    return result, latencies


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(NUM_THREADS)

    print("=" * 85)
    print("CNN ARCHITECTURE COMPARISON")
    print("=" * 85)

    print("PyTorch:", torch.__version__)
    print(
        "Torchvision:",
        __import__("torchvision").__version__
    )
    print(
        "CPU capability:",
        torch.backends.cpu.get_cpu_capability()
    )
    print("Logical CPUs:", os.cpu_count())
    print("Threads:", torch.get_num_threads())
    print("Device: CPU")
    print("Precision: FP32")
    print("Input shape:", INPUT_SHAPE)

    print("\nCreating input tensor...")

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    input_tensor = torch.randn(
        INPUT_SHAPE,
        generator=generator,
        dtype=torch.float32,
    )

    process = psutil.Process(os.getpid())

    rng = random.Random(RANDOM_SEED)

    model_names = list(MODEL_FACTORIES.keys())

    raw_results = []
    round_results = []

    total_configurations = ROUNDS * len(model_names)
    completed = 0

    # Randomize model order in each round
    for round_number in range(1, ROUNDS + 1):

        execution_order = model_names.copy()
        rng.shuffle(execution_order)

        print("\n" + "=" * 85)
        print(f"ROUND {round_number}/{ROUNDS}")
        print("Execution order:", execution_order)
        print("=" * 85)

        for model_name in execution_order:

            completed += 1

            print(
                f"\n[{completed}/{total_configurations}] "
                f"Benchmarking {model_name}"
            )

            result, latencies = benchmark_model(
                model_name=model_name,
                input_tensor=input_tensor,
                round_number=round_number,
                process=process,
            )

            round_results.append(result)

            for iteration, latency in enumerate(
                latencies,
                start=1
            ):
                raw_results.append({
                    "round": round_number,
                    "model": model_name,
                    "iteration": iteration,
                    "latency_ms": latency,
                })

            print(
                f"Median: {result['median_latency_ms']:.3f} ms | "
                f"P95: {result['p95_latency_ms']:.3f} ms | "
                f"Throughput: "
                f"{result['throughput_images_per_sec']:.2f} img/s"
            )

    # --------------------------------------------------
    # SAVE RAW RESULTS
    # --------------------------------------------------

    with RAW_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "round",
                "model",
                "iteration",
                "latency_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(raw_results)

    # --------------------------------------------------
    # AGGREGATE RESULTS
    # --------------------------------------------------

    final_summary = []

    for model_name in model_names:

        rows = [
            row
            for row in round_results
            if row["model"] == model_name
        ]

        all_latencies = [
            row["latency_ms"]
            for row in raw_results
            if row["model"] == model_name
        ]

        sorted_latencies = sorted(all_latencies)

        p95_index = max(
            0,
            int(0.95 * len(sorted_latencies)) - 1
        )

        final_summary.append({

            "model": model_name,

            "parameter_count":
                rows[0]["parameter_count"],

            "samples":
                len(all_latencies),

            "median_latency_ms":
                statistics.median(all_latencies),

            "mean_latency_ms":
                statistics.mean(all_latencies),

            "p95_latency_ms":
                sorted_latencies[p95_index],

            "mean_throughput_images_per_sec":
                statistics.mean(
                    row["throughput_images_per_sec"]
                    for row in rows
                ),

            "mean_rss_after_load_mb":
                statistics.mean(
                    row["rss_after_load_mb"]
                    for row in rows
                ),

            "mean_rss_after_benchmark_mb":
                statistics.mean(
                    row["rss_after_benchmark_mb"]
                    for row in rows
                ),
        })

    # --------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------

    with SUMMARY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(final_summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(final_summary)

    # --------------------------------------------------
    # DISPLAY SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 115)
    print("FINAL ARCHITECTURE COMPARISON")
    print("=" * 115)

    print(
        f"{'Model':<20}"
        f"{'Parameters':>15}"
        f"{'Median(ms)':>15}"
        f"{'P95(ms)':>12}"
        f"{'Throughput':>15}"
        f"{'RSS(MB)':>12}"
    )

    for row in final_summary:

        print(
            f"{row['model']:<20}"
            f"{row['parameter_count']:>15,}"
            f"{row['median_latency_ms']:>15.3f}"
            f"{row['p95_latency_ms']:>12.3f}"
            f"{row['mean_throughput_images_per_sec']:>15.2f}"
            f"{row['mean_rss_after_benchmark_mb']:>12.1f}"
        )

    print("\nFiles saved:")
    print("Raw:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
