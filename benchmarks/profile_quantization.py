
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import datasets
from torchvision.models import MobileNet_V2_Weights


NUM_THREADS = 4
WARMUP = 20
MEASUREMENTS = 100

DATA_DIR = Path("data/imagenette2-160")

FP32_MODEL = Path("models/mobilenet_v2_pretrained_fp32.onnx")
INT8_MODEL = Path("models/mobilenet_v2_static_int8.onnx")

PROFILE_DIR = Path("results/profiling")
PROFILE_DIR.mkdir(parents=True, exist_ok=True)


def create_session(model_path, profile_name):

    options = ort.SessionOptions()

    options.intra_op_num_threads = NUM_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.enable_profiling = True
    options.profile_file_prefix = str(
        PROFILE_DIR / profile_name
    )

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def get_input():

    dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=MobileNet_V2_Weights.DEFAULT.transforms(),
    )

    rng = random.Random(42)
    index = rng.randrange(len(dataset))

    image, _ = dataset[index]

    return image.numpy()[None, ...].astype(np.float32)


def profile_session(name, session, input_array):

    print(f"\nProfiling {name}...")

    for _ in range(WARMUP):
        session.run(["output"], {"input": input_array})

    for _ in range(MEASUREMENTS):
        session.run(["output"], {"input": input_array})

    profile_path = session.end_profiling()

    print("Profile saved:", profile_path)

    return profile_path


def analyze_profile(profile_path, runtime_name):

    with open(profile_path) as file:
        events = json.load(file)

    operator_events = []

    for event in events:

        if event.get("cat") != "Node":
            continue

        duration = event.get("dur")

        if duration is None:
            continue

        operator_events.append({
            "operator": event.get("name", "unknown"),
            "duration_us": duration,
            "provider": event.get("args", {}).get(
                "provider", "unknown"
            ),
        })

    operator_events.sort(
        key=lambda item: item["duration_us"],
        reverse=True,
    )

    total_duration = sum(
        event["duration_us"]
        for event in operator_events
    )

    print(f"\n{'=' * 90}")
    print(f"{runtime_name} OPERATOR PROFILE")
    print(f"{'=' * 90}")

    print("Operator events:", len(operator_events))
    print(f"Total recorded node duration: {total_duration:.2f} us")

    print("\nTop 20 operators:")

    for event in operator_events[:20]:

        percentage = (
            event["duration_us"] / total_duration * 100
            if total_duration else 0
        )

        print(
            f"{event['operator'][:45]:<45} "
            f"{event['duration_us']:>12.2f} us "
            f"{percentage:>7.2f}% "
            f"{event['provider']}"
        )

    return operator_events


def main():

    input_array = get_input()

    fp32_session = create_session(
        FP32_MODEL,
        "fp32_profile",
    )

    int8_session = create_session(
        INT8_MODEL,
        "int8_profile",
    )

    fp32_path = profile_session(
        "FP32",
        fp32_session,
        input_array,
    )

    int8_path = profile_session(
        "INT8",
        int8_session,
        input_array,
    )

    fp32_events = analyze_profile(fp32_path, "FP32")
    int8_events = analyze_profile(int8_path, "INT8")

    print("\nProfiling complete.")
    print("FP32 events:", len(fp32_events))
    print("INT8 events:", len(int8_events))


if __name__ == "__main__":
    main()
