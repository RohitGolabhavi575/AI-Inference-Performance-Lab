
import json
from pathlib import Path

PROFILE_DIR = Path("results/profiling")

PROFILES = {
    "FP32": PROFILE_DIR / "fp32_profile_2026-12-10_02-20-49_966.json",
    "INT8": PROFILE_DIR / "int8_profile_2026-12-10_02-20-50_034.json",
}

for name, path in PROFILES.items():
    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    with path.open() as f:
        events = json.load(f)

    node_events = [
        event for event in events
        if event.get("cat") == "Node"
    ]

    print("Total events:", len(events))
    print("Node events:", len(node_events))

    for index, event in enumerate(node_events[:3]):
        print(f"\n--- Node event {index + 1} ---")
        print(json.dumps(event, indent=2))
