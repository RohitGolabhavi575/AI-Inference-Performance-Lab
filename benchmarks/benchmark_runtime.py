
import csv
import gc
import os
import random
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch

from torchvision.models import mobilenet_v2


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

NUM_THREADS = 4
ROUNDS = 5
WARMUP_ITERATIONS = 20
MEASUREMENT_ITERATIONS = 100

INPUT_SHAPE = (1, 3, 224, 224)
RANDOM_SEED = 42

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ONNX_FILE = MODEL_DIR / "mobilenet_v2_fp32.onnx"

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

RAW_FILE = RESULTS_DIR / f"runtime_raw_{TIMESTAMP}.csv"
SUMMARY_FILE = RESULTS_DIR / f"runtime_summary_{TIMESTAMP}.csv"


# --------------------------------------------------
# MODEL AND EXPORT
# --------------------------------------------------

def create_model():
    model = mobilenet_v2(weights=None)
    model.eval()
    return model


def export_onnx(model, input_tensor):

    print("\nExporting MobileNetV2 to ONNX...")

    torch.onnx.export(
        model,
        input_tensor,
        str(ONNX_FILE),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    onnx_model = onnx.load(str(ONNX_FILE))
    onnx.checker.check_model(onnx_model)

    print("ONNX export successful:", ONNX_FILE)


# --------------------------------------------------
# RUNTIME INITIALIZATION
# --------------------------------------------------

def create_onnx_session():

    options = ort.SessionOptions()

    options.intra_op_num_threads = NUM_THREADS
    options.inter_op_num_threads = 1

    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(ONNX_FILE),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    print("ONNX providers:", session.get_providers())

    return session


# --------------------------------------------------
# INFERENCE FUNCTIONS
# --------------------------------------------------

def pytorch_inference(model, input_tensor):

    with torch.inference_mode():
        output = model(input_tensor)

    return output.numpy()


def onnx_inference(session, input_array):

    return session.run(
        ["output"],
        {"input": input_array},
    )[0]


# --------------------------------------------------
# CORRECTNESS CHECK
# --------------------------------------------------

def validate_outputs(model, session, input_tensor):

    print("\nValidating runtime outputs...")

    pytorch_output = pytorch_inference(
        model,
        input_tensor
    )

    onnx_output = onnx_inference(
        session,
        input_tensor.numpy()
    )

    absolute_difference = np.abs(
        pytorch_output - onnx_output
    )

    max_difference = float(
        np.max(absolute_difference)
    )

    mean_difference = float(
        np.mean(absolute_difference)
    )

    print("Maximum absolute difference:", max_difference)
    print("Mean absolute difference:", mean_difference)

    np.testing.assert_allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-4,
    )

    print("Output validation PASSED.")


# --------------------------------------------------
# BENCHMARK
# --------------------------------------------------

def benchmark_configuration(
    runtime_name,
    model,
    session,
    input_tensor,
    input_array,
    round_number,
    process,
):

    latencies = []

    # Warmup
    for _ in range(WARMUP_ITERATIONS):

        if runtime_name == "PyTorch":
            output = pytorch_inference(model, input_tensor)

        else:
            output = onnx_inference(session, input_array)

    if not np.isfinite(output).all():
        raise RuntimeError(
            f"Non-finite output from {runtime_name}"
        )

    # Timed measurements
    block_start = time.perf_counter()

    for iteration in range(1, MEASUREMENT_ITERATIONS + 1):

        start = time.perf_counter()

        if runtime_name == "PyTorch":
            output = pytorch_inference(model, input_tensor)

        else:
            output = onnx_inference(session, input_array)

        elapsed = time.perf_counter() - start

        latencies.append(elapsed * 1000)

    block_elapsed = time.perf_counter() - block_start

    if not np.isfinite(output).all():
        raise RuntimeError(
            f"Non-finite output from {runtime_name}"
        )

    throughput = MEASUREMENT_ITERATIONS / block_elapsed

    rss_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    sorted_latencies = sorted(latencies)

    p95_index = max(
        0,
        int(0.95 * len(sorted_latencies)) - 1
    )

    return {
        "round": round_number,
        "runtime": runtime_name,
        "samples": len(latencies),
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
        "throughput_images_per_sec": throughput,
        "process_rss_mb": rss_mb,
        "latencies": latencies,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(NUM_THREADS)

    print("=" * 85)
    print("PYTORCH VS ONNX RUNTIME")
    print("=" * 85)

    print("PyTorch:", torch.__version__)
    print("ONNX:", onnx.__version__)
    print("ONNX Runtime:", ort.__version__)
    print("CPU capability:", torch.backends.cpu.get_cpu_capability())
    print("Logical CPUs:", os.cpu_count())
    print("Threads:", NUM_THREADS)
    print("Precision: FP32")
    print("Input shape:", INPUT_SHAPE)

    # Same input for both runtimes
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    input_tensor = torch.randn(
        INPUT_SHAPE,
        generator=generator,
        dtype=torch.float32,
    )

    input_array = input_tensor.numpy()

    print("\nInitializing model...")

    model = create_model()

    export_onnx(model, input_tensor)

    session = create_onnx_session()

    validate_outputs(
        model,
        session,
        input_tensor,
    )

    process = psutil.Process(os.getpid())

    runtime_names = ["PyTorch", "ONNX Runtime"]

    rng = random.Random(RANDOM_SEED)

    raw_results = []
    round_results = []

    # Randomized order each round
    for round_number in range(1, ROUNDS + 1):

        execution_order = runtime_names.copy()
        rng.shuffle(execution_order)

        print("\n" + "=" * 85)
        print(f"ROUND {round_number}/{ROUNDS}")
        print("Execution order:", execution_order)
        print("=" * 85)

        for runtime_name in execution_order:

            print(f"\nBenchmarking {runtime_name}...")

            result = benchmark_configuration(
                runtime_name=runtime_name,
                model=model,
                session=session,
                input_tensor=input_tensor,
                input_array=input_array,
                round_number=round_number,
                process=process,
            )

            round_results.append({
                key: value
                for key, value in result.items()
                if key != "latencies"
            })

            for iteration, latency in enumerate(
                result["latencies"],
                start=1
            ):

                raw_results.append({
                    "round": round_number,
                    "runtime": runtime_name,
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
    # SAVE RAW DATA
    # --------------------------------------------------

    with RAW_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "round",
                "runtime",
                "iteration",
                "latency_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(raw_results)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    final_summary = []

    for runtime_name in runtime_names:

        rows = [
            row for row in round_results
            if row["runtime"] == runtime_name
        ]

        latencies = [
            row["latency_ms"]
            for row in raw_results
            if row["runtime"] == runtime_name
        ]

        sorted_latencies = sorted(latencies)

        p95_index = max(
            0,
            int(0.95 * len(sorted_latencies)) - 1
        )

        final_summary.append({

            "runtime": runtime_name,

            "samples": len(latencies),

            "median_latency_ms":
                statistics.median(latencies),

            "mean_latency_ms":
                statistics.mean(latencies),

            "p95_latency_ms":
                sorted_latencies[p95_index],

            "mean_throughput_images_per_sec":
                statistics.mean(
                    row["throughput_images_per_sec"]
                    for row in rows
                ),

            "mean_process_rss_mb":
                statistics.mean(
                    row["process_rss_mb"]
                    for row in rows
                ),
        })

    with SUMMARY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(final_summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(final_summary)

    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    print("\n" + "=" * 105)
    print("FINAL RUNTIME COMPARISON")
    print("=" * 105)

    print(
        f"{'Runtime':<20}"
        f"{'Median(ms)':>15}"
        f"{'P95(ms)':>12}"
        f"{'Throughput':>15}"
        f"{'RSS(MB)':>12}"
    )

    for row in final_summary:

        print(
            f"{row['runtime']:<20}"
            f"{row['median_latency_ms']:>15.3f}"
            f"{row['p95_latency_ms']:>12.3f}"
            f"{row['mean_throughput_images_per_sec']:>15.2f}"
            f"{row['mean_process_rss_mb']:>12.1f}"
        )

    print("\nFiles saved:")
    print("Raw:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
