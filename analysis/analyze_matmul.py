
import pandas as pd
from pathlib import Path

results_dir = Path("results/raw")

files = sorted(results_dir.glob("matmul_raw_*.csv"))

if not files:
    raise FileNotFoundError("No raw benchmark CSV files found.")

raw_file = files[-1]

df = pd.read_csv(raw_file)

# Calculate median latency separately for each round.
round_results = (
    df.groupby(["matrix_size", "threads", "round"])["latency_ms"]
    .median()
    .reset_index()
)

# Summarize the five round-level medians.
summary = (
    round_results.groupby(["matrix_size", "threads"])["latency_ms"]
    .agg(
        mean_round_median="mean",
        median_round_median="median",
        min_round_median="min",
        max_round_median="max",
        std_round_median="std",
    )
    .reset_index()
)

print("Source file:", raw_file)
print("\nROUND-LEVEL MEDIAN LATENCIES")
print(round_results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nROUND-TO-ROUND SUMMARY")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
