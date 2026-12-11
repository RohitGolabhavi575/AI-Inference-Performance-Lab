
import pandas as pd
from pathlib import Path

results_dir = Path("results/raw")
files = sorted(results_dir.glob("matmul_raw_*.csv"))

if not files:
    raise FileNotFoundError("No raw CSV files found.")

df = pd.read_csv(files[-1])

# Focus on the 2048 matrix with 8 threads.
target = df[
    (df["matrix_size"] == 2048)
    & (df["threads"] == 8)
]

print("Individual measurements by round")
print("=" * 65)

for round_number, group in target.groupby("round"):

    values = group["latency_ms"]

    print(f"\nRound {round_number}")
    print("Measurements:", values.round(3).tolist())
    print(f"Mean:   {values.mean():.3f} ms")
    print(f"Median: {values.median():.3f} ms")
    print(f"Min:    {values.min():.3f} ms")
    print(f"Max:    {values.max():.3f} ms")
    print(f"Std:    {values.std():.3f} ms")

print("\nOverall comparison")
print("=" * 65)

comparison = (
    df[df["matrix_size"] == 2048]
    .groupby("threads")["latency_ms"]
    .agg(["mean", "median", "std", "min", "max"])
)

print(comparison.round(3))
