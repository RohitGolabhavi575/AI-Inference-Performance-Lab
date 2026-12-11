
import json
from collections import defaultdict
from pathlib import Path

PROFILES = {
    "FP32": Path("results/profiling/fp32_profile_2026-12-10_02-20-49_966.json"),
    "INT8": Path("results/profiling/int8_profile_2026-12-10_02-20-50_034.json"),
}


def analyze_profile(label, path):
    with path.open() as f:
        events = json.load(f)

    nodes = [e for e in events if e.get("cat") == "Node"]

    by_operator = defaultdict(lambda: {
        "count": 0,
        "total_us": 0,
        "max_us": 0,
    })

    by_node = defaultdict(lambda: {
        "count": 0,
        "total_us": 0,
    })

    for event in nodes:
        args = event.get("args", {})
        operator = args.get("op_name", "Unknown")

        node_name = event.get("name", "Unknown")
        node_name = node_name.removesuffix("_kernel_time")

        duration = event.get("dur", 0)

        stats = by_operator[operator]
        stats["count"] += 1
        stats["total_us"] += duration
        stats["max_us"] = max(stats["max_us"], duration)

        node_stats = by_node[node_name]
        node_stats["count"] += 1
        node_stats["total_us"] += duration

    print("\n" + "=" * 100)
    print(label)
    print("=" * 100)

    print("Total node events:", len(nodes))
    print("Events per inference (120 executions):", len(nodes) / 120)

    print("\nOPERATOR SUMMARY")
    print(
        f"{'Operator':<25}{'Count':>10}"
        f"{'Total(ms)':>15}{'Avg(ms)':>15}{'Max(ms)':>15}"
    )

    for operator, stats in sorted(
        by_operator.items(),
        key=lambda x: x[1]["total_us"],
        reverse=True,
    ):
        count = stats["count"]
        print(
            f"{operator:<25}{count:>10}"
            f"{stats['total_us'] / 1000:>15.3f}"
            f"{stats['total_us'] / count / 1000:>15.5f}"
            f"{stats['max_us'] / 1000:>15.5f}"
        )

    print("\nTOP 15 NODE NAMES BY CUMULATIVE DURATION")

    for node, stats in sorted(
        by_node.items(),
        key=lambda x: x[1]["total_us"],
        reverse=True,
    )[:15]:
        print(
            f"{stats['total_us'] / 1000:>10.3f} ms"
            f" | {stats['count']:>4} calls"
            f" | {node}"
        )


def main():
    for label, path in PROFILES.items():
        if not path.exists():
            print(f"Missing profile: {path}")
            continue

        analyze_profile(label, path)


if __name__ == "__main__":
    main()

