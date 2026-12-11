
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
PROCESSED = ROOT / "results" / "processed"
PLOTS = ROOT / "results" / "plots"

PROCESSED.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=180, bbox_inches="tight")
    plt.close()


def load_csv(filename):
    path = RAW / filename
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return pd.read_csv(path)


def consolidate_matmul():
    files = sorted(RAW.glob("matmul_summary_*.csv"))

    if not files:
        raise FileNotFoundError("No matrix multiplication summary CSVs found.")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["source_run"] = path.stem
        frames.append(frame)

    all_runs = pd.concat(frames, ignore_index=True)

    # Median of run-level statistics. This is not a pooled raw-sample median.
    result = (
        all_runs.groupby(["matrix_size", "threads"], as_index=False)
        .agg(
            run_count=("source_run", "nunique"),
            samples_per_run=("samples", "median"),
            median_latency_ms=("median_ms", "median"),
            median_run_mean_ms=("mean_ms", "median"),
            median_run_p95_ms=("p95_ms", "median"),
            best_run_min_ms=("min_ms", "min"),
            worst_run_max_ms=("max_ms", "max"),
        )
        .sort_values(["matrix_size", "threads"])
    )

    result.to_csv(PROCESSED / "matmul_consolidated.csv", index=False)

    plt.figure(figsize=(9, 5.5))
    for size, group in result.groupby("matrix_size"):
        plt.plot(
            group["threads"],
            group["median_latency_ms"],
            marker="o",
            label=f"{size} × {size}",
        )

    plt.xlabel("Number of threads")
    plt.ylabel("Median latency (ms)")
    plt.title("Matrix multiplication: thread scaling")
    plt.xticks([1, 2, 4, 8])
    plt.legend(title="Matrix size")
    plt.grid(True, alpha=0.3)
    save_plot("matmul_thread_scaling.png")

    return result


def consolidate_cnn_threads():
    result = load_csv("mobilenet_v2_summary_20261204_022358.csv")
    result = result.sort_values("threads")
    result.to_csv(PROCESSED / "cnn_thread_scaling.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(
        result["threads"],
        result["median_ms"],
        marker="o",
        label="Median latency",
    )
    plt.plot(
        result["threads"],
        result["p95_ms"],
        marker="s",
        label="P95 latency",
    )
    plt.xlabel("Number of threads")
    plt.ylabel("Latency (ms)")
    plt.title("MobileNetV2: inference latency vs thread count")
    plt.xticks(result["threads"])
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_plot("cnn_thread_scaling.png")


def consolidate_batch_size():
    result = load_csv("batch_size_summary_20261207_020914.csv")
    result = result.sort_values("batch_size")
    result.to_csv(PROCESSED / "batch_size_comparison.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(
        result["batch_size"],
        result["mean_throughput_images_per_sec"],
        marker="o",
    )
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (images/sec)")
    plt.title("MobileNetV2: batch size vs throughput")
    plt.xticks(result["batch_size"])
    plt.grid(True, alpha=0.3)
    save_plot("batch_size_throughput.png")


def consolidate_architecture():
    result = load_csv("architecture_summary_20261207_033546.csv")
    result.to_csv(PROCESSED / "architecture_comparison.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(result["model"], result["median_latency_ms"])
    plt.ylabel("Median latency (ms)")
    plt.title("CNN architecture comparison: inference latency")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_plot("architecture_latency.png")


def consolidate_runtime():
    result = load_csv("runtime_summary_20261208_022903.csv")
    result.to_csv(PROCESSED / "runtime_comparison.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.bar(result["runtime"], result["median_latency_ms"])
    plt.ylabel("Median latency (ms)")
    plt.title("MobileNetV2: PyTorch vs ONNX Runtime")
    plt.grid(axis="y", alpha=0.3)
    save_plot("runtime_latency.png")


def consolidate_quantization():
    performance = load_csv("quantization_summary_20261209_034910.csv")
    quality = load_csv("quantization_quality_20261209_034910.csv")

    quality_row = quality.iloc[0]
    result = performance.copy()

    result["evaluation_images"] = quality_row["evaluation_images"]
    result["fp32_top1_accuracy_percent"] = (
        quality_row["fp32_top1_accuracy_percent"]
    )
    result["int8_top1_accuracy_percent"] = (
        quality_row["int8_top1_accuracy_percent"]
    )
    result["fp32_top5_accuracy_percent"] = (
        quality_row["fp32_top5_accuracy_percent"]
    )
    result["int8_top5_accuracy_percent"] = (
        quality_row["int8_top5_accuracy_percent"]
    )

    result.to_csv(PROCESSED / "quantization_comparison.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.bar(result["runtime"], result["median_latency_ms"])
    plt.ylabel("Median latency (ms)")
    plt.title("FP32 vs INT8: inference latency")
    plt.grid(axis="y", alpha=0.3)
    save_plot("quantization_latency.png")

    plt.figure(figsize=(7, 5))
    plt.bar(result["runtime"], result["model_size_mb"])
    plt.ylabel("Model size (MB)")
    plt.title("FP32 vs INT8: model size")
    plt.grid(axis="y", alpha=0.3)
    save_plot("quantization_model_size.png")

    accuracy = pd.DataFrame({
        "precision": ["FP32", "INT8"],
        "top1_accuracy_percent": [
            quality_row["fp32_top1_accuracy_percent"],
            quality_row["int8_top1_accuracy_percent"],
        ],
        "top5_accuracy_percent": [
            quality_row["fp32_top5_accuracy_percent"],
            quality_row["int8_top5_accuracy_percent"],
        ],
    })

    accuracy.to_csv(
        PROCESSED / "quantization_accuracy.csv",
        index=False,
    )

    accuracy.plot(
        x="precision",
        y=["top1_accuracy_percent", "top5_accuracy_percent"],
        kind="bar",
        figsize=(8, 5),
    )
    plt.ylabel("Accuracy (%)")
    plt.xlabel("Precision")
    plt.title("FP32 vs INT8: classification accuracy")
    plt.xticks(rotation=0)
    plt.legend(["Top-1", "Top-5"])
    plt.grid(axis="y", alpha=0.3)
    save_plot("quantization_accuracy.png")


def main():
    print("Consolidating benchmark results...\n")

    tasks = [
        ("Matrix multiplication", consolidate_matmul),
        ("CNN thread scaling", consolidate_cnn_threads),
        ("Batch-size comparison", consolidate_batch_size),
        ("Architecture comparison", consolidate_architecture),
        ("Runtime comparison", consolidate_runtime),
        ("Quantization comparison", consolidate_quantization),
    ]

    for name, function in tasks:
        function()
        print(f"[OK] {name}")

    print("\nProcessed results:")
    for path in sorted(PROCESSED.glob("*.csv")):
        print(f"  {path.relative_to(ROOT)}")

    print("\nGenerated plots:")
    for path in sorted(PLOTS.glob("*.png")):
        print(f"  {path.relative_to(ROOT)}")

    print("\nConsolidation complete.")


if __name__ == "__main__":
    main()
