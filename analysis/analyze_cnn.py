
import pandas as pd
from pathlib import Path

results_dir = Path("results/raw")

files = sorted(results_dir.glob("mobilenet_v2_raw_*.csv"))

if not files:
    raise FileNotFoundError("No raw CNN benchmark files found.")

raw_file = files[-1]
df = pd.read_csv(raw_file)

# Calculate statistics independently for each round and thread count.
round_results = (
    df.groupby(["round", "threads"])["latency_ms"]
    .agg(
        mean_ms="mean",
        median_ms="median",
        p95_ms=lambda x: x.quantile(0.95),
        min_ms="min",
        max_ms="max",
        samples="count",
    )
    .reset_index()
)

# Calculate throughput from the mean latency of each round.
# For sequential batch-size-1 inference:
# throughput = 1000 / mean latency in milliseconds.
round_results["throughput_images_per_sec"] = (
    1000 / round_results["mean_ms"]
)

print("Source file:", raw_file)

print("\nROUND-LEVEL CNN RESULTS")
print("=" * 100)

columns = [
    "round",
    "threads",
    "mean_ms",
    "median_ms",
    "p95_ms",
    "throughput_images_per_sec",
]

print(
    round_results[columns]
    .sort_values(["round", "threads"])
    .to_string(index=False, float_format=lambda x: f"{x:.3f}")
)

print("\nVARIABILITY ACROSS ROUNDS")
print("=" * 100)

metrics = [
    "median_ms",
    "p95_ms",
    "throughput_images_per_sec",
]

variability = (
    round_results.groupby("threads")[metrics]
    .agg(["mean", "std", "min", "max"])
)

print(variability.round(3).to_string())

