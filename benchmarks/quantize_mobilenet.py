
import csv
import gc
import random
import statistics
import time
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import (
    mobilenet_v2,
    MobileNet_V2_Weights,
)

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42
NUM_THREADS = 4

CALIBRATION_IMAGES = 200
EVALUATION_IMAGES = 200

WARMUP_ITERATIONS = 20
MEASUREMENT_ITERATIONS = 100
ROUNDS = 5

DATA_DIR = Path("data/imagenette2-160")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

RESULTS_DIR = Path("results/raw")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FP32_MODEL = MODEL_DIR / "mobilenet_v2_pretrained_fp32.onnx"
INT8_MODEL = MODEL_DIR / "mobilenet_v2_static_int8.onnx"

TIMESTAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

RAW_FILE = RESULTS_DIR / f"quantization_raw_{TIMESTAMP}.csv"
SUMMARY_FILE = RESULTS_DIR / f"quantization_summary_{TIMESTAMP}.csv"
QUALITY_FILE = RESULTS_DIR / f"quantization_quality_{TIMESTAMP}.csv"


# --------------------------------------------------
# DATASET
# --------------------------------------------------

def create_datasets():

    weights = MobileNet_V2_Weights.DEFAULT
    transform = weights.transforms()

    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=transform,
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=transform,
    )

    if len(train_dataset) < CALIBRATION_IMAGES:
        raise RuntimeError("Insufficient calibration images")

    if len(val_dataset) < EVALUATION_IMAGES:
        raise RuntimeError("Insufficient validation images")

    return train_dataset, val_dataset


def collect_images(dataset, count, seed):

    indices = list(range(len(dataset)))

    rng = random.Random(seed)
    rng.shuffle(indices)

    images = []

    for index in indices[:count]:

        image_tensor, _ = dataset[index]

        images.append(
            image_tensor.numpy().astype(np.float32)
        )

    return images


# --------------------------------------------------
# CALIBRATION READER
# --------------------------------------------------

class ImageCalibrationReader(CalibrationDataReader):

    def __init__(self, images):

        self.images = images
        self.position = 0

    def get_next(self):

        if self.position >= len(self.images):
            return None

        image = self.images[self.position]
        self.position += 1

        return {
            "input": image[np.newaxis, ...]
        }

    def rewind(self):
        self.position = 0


# --------------------------------------------------
# EXPORT PRETRAINED MODEL
# --------------------------------------------------

def export_fp32_model():

    print("\nLoading pretrained MobileNetV2...")

    weights = MobileNet_V2_Weights.DEFAULT

    model = mobilenet_v2(weights=weights)
    model.eval()

    torch.manual_seed(SEED)

    input_tensor = torch.randn(
        1, 3, 224, 224,
        dtype=torch.float32,
    )

    print("Exporting pretrained FP32 model...")

    torch.onnx.export(
        model,
        input_tensor,
        str(FP32_MODEL),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    onnx.checker.check_model(
        onnx.load(str(FP32_MODEL))
    )

    print("FP32 model exported:", FP32_MODEL)

    del model
    gc.collect()


# --------------------------------------------------
# STATIC INT8 QUANTIZATION
# --------------------------------------------------

def quantize_model(calibration_images):

    print("\nStarting static INT8 quantization...")

    reader = ImageCalibrationReader(
        calibration_images
    )

    quantize_static(
        model_input=str(FP32_MODEL),
        model_output=str(INT8_MODEL),
        calibration_data_reader=reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,

        calibrate_method=CalibrationMethod.MinMax,

        per_channel=True,

        op_types_to_quantize=[
            "Conv",
            "MatMul",
            "Gemm",
        ],

        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
        },
    )

    onnx.checker.check_model(
        onnx.load(str(INT8_MODEL))
    )

    print("INT8 model created:", INT8_MODEL)


# --------------------------------------------------
# RUNTIME
# --------------------------------------------------

def create_session(model_path):

    options = ort.SessionOptions()

    options.intra_op_num_threads = NUM_THREADS
    options.inter_op_num_threads = 1

    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


# --------------------------------------------------
# OUTPUT QUALITY
# --------------------------------------------------


def evaluate_quality(fp32_session, int8_session, dataset, count):

    mapping_path = Path("data/imagenet_class_index.json")

    with mapping_path.open() as file:
        imagenet_mapping = json.load(file)

    # Convert WordNet IDs into ImageNet output indices.
    wnid_to_index = {
        value[0]: int(key)
        for key, value in imagenet_mapping.items()
    }

    rng = random.Random(SEED)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    indices = indices[:count]

    results = {
        "fp32_top1_correct": 0,
        "int8_top1_correct": 0,
        "fp32_top5_correct": 0,
        "int8_top5_correct": 0,
        "top1_agreement": 0,
        "top5_intersection_total": 0,
        "top5_exact_agreement": 0,
        "max_errors": [],
        "mean_errors": [],
    }

    for index in indices:

        image_tensor, dataset_label = dataset[index]

        # ImageFolder class name is the WordNet ID.
        wnid = dataset.classes[dataset_label]

        if wnid not in wnid_to_index:
            raise ValueError(f"Unknown ImageNet synset: {wnid}")

        true_label = wnid_to_index[wnid]

        image = image_tensor.numpy()[np.newaxis, ...].astype(
            np.float32
        )

        fp32_output = fp32_session.run(
            ["output"], {"input": image}
        )[0][0]

        int8_output = int8_session.run(
            ["output"], {"input": image}
        )[0][0]

        fp32_top1 = int(np.argmax(fp32_output))
        int8_top1 = int(np.argmax(int8_output))

        fp32_top5 = set(
            np.argsort(fp32_output)[-5:]
        )

        int8_top5 = set(
            np.argsort(int8_output)[-5:]
        )

        results["fp32_top1_correct"] += (
            fp32_top1 == true_label
        )

        results["int8_top1_correct"] += (
            int8_top1 == true_label
        )

        results["fp32_top5_correct"] += (
            true_label in fp32_top5
        )

        results["int8_top5_correct"] += (
            true_label in int8_top5
        )

        results["top1_agreement"] += (
            fp32_top1 == int8_top1
        )

        results["top5_intersection_total"] += len(
            fp32_top5 & int8_top5
        )

        results["top5_exact_agreement"] += (
            fp32_top5 == int8_top5
        )

        difference = np.abs(fp32_output - int8_output)

        results["max_errors"].append(
            float(np.max(difference))
        )

        results["mean_errors"].append(
            float(np.mean(difference))
        )

    n = len(indices)

    return {
        "evaluation_images": n,

        "fp32_top1_accuracy_percent":
            results["fp32_top1_correct"] / n * 100,

        "int8_top1_accuracy_percent":
            results["int8_top1_correct"] / n * 100,

        "fp32_top5_accuracy_percent":
            results["fp32_top5_correct"] / n * 100,

        "int8_top5_accuracy_percent":
            results["int8_top5_correct"] / n * 100,

        "top1_agreement_percent":
            results["top1_agreement"] / n * 100,

        "mean_top5_overlap_percent":
            results["top5_intersection_total"] / (n * 5) * 100,

        "top5_exact_agreement_percent":
            results["top5_exact_agreement"] / n * 100,

        "mean_max_absolute_error":
            statistics.mean(results["max_errors"]),

        "mean_absolute_error":
            statistics.mean(results["mean_errors"]),
    }

# --------------------------------------------------
# PERFORMANCE
# --------------------------------------------------

def benchmark_session(runtime_name, session, image):

    input_array = image[np.newaxis, ...]

    def infer():
        return session.run(
            ["output"],
            {"input": input_array},
        )[0]

    for _ in range(WARMUP_ITERATIONS):
        infer()

    latencies = []

    block_start = time.perf_counter()

    for _ in range(MEASUREMENT_ITERATIONS):

        start = time.perf_counter()

        infer()

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    block_elapsed = time.perf_counter() - block_start

    sorted_latencies = sorted(latencies)

    p95_index = max(
        0,
        int(0.95 * len(sorted_latencies)) - 1,
    )

    return {
        "runtime": runtime_name,
        "latencies": latencies,
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
        "throughput_images_per_sec": (
            MEASUREMENT_ITERATIONS / block_elapsed
        ),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 85)
    print("MOBILENETV2 FP32 VS STATIC INT8")
    print("=" * 85)

    print("PyTorch:", torch.__version__)
    print("ONNX Runtime:", ort.__version__)
    print("Threads:", NUM_THREADS)

    train_dataset, val_dataset = create_datasets()

    calibration_images = collect_images(
        train_dataset,
        CALIBRATION_IMAGES,
        SEED,
    )

    evaluation_images = collect_images(
        val_dataset,
        EVALUATION_IMAGES,
        SEED + 1,
    )

    print("Calibration images:", len(calibration_images))
    print("Evaluation images:", len(evaluation_images))

    export_fp32_model()

    quantize_model(calibration_images)

    print("\nInitializing ONNX Runtime sessions...")

    fp32_session = create_session(FP32_MODEL)
    int8_session = create_session(INT8_MODEL)

    print("FP32 providers:", fp32_session.get_providers())
    print("INT8 providers:", int8_session.get_providers())

    # Numerical and prediction quality
    quality = evaluate_quality(
       fp32_session,
       int8_session,
       val_dataset,
       EVALUATION_IMAGES,
   )

    print("\nQUALITY RESULTS")

    for key, value in quality.items():
        print(f"{key}: {value}")

    with QUALITY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(quality.keys()),
        )

        writer.writeheader()
        writer.writerow(quality)

    # Benchmark using exactly the same input image
    benchmark_image = evaluation_images[0]

    runtime_names = ["FP32", "INT8"]

    rng = random.Random(SEED)

    raw_results = []
    round_results = []

    for round_number in range(1, ROUNDS + 1):

        order = runtime_names.copy()
        rng.shuffle(order)

        print(f"\nROUND {round_number}/{ROUNDS}")
        print("Execution order:", order)

        for runtime_name in order:

            session = (
                fp32_session
                if runtime_name == "FP32"
                else int8_session
            )

            result = benchmark_session(
                runtime_name,
                session,
                benchmark_image,
            )

            round_results.append({
                "round": round_number,
                "runtime": runtime_name,
                "median_latency_ms": result["median_latency_ms"],
                "p95_latency_ms": result["p95_latency_ms"],
                "throughput_images_per_sec": result[
                    "throughput_images_per_sec"
                ],
            })

            for iteration, latency in enumerate(
                result["latencies"],
                start=1,
            ):

                raw_results.append({
                    "round": round_number,
                    "runtime": runtime_name,
                    "iteration": iteration,
                    "latency_ms": latency,
                })

            print(
                f"{runtime_name}: "
                f"Median {result['median_latency_ms']:.3f} ms | "
                f"P95 {result['p95_latency_ms']:.3f} ms | "
                f"Throughput "
                f"{result['throughput_images_per_sec']:.2f} img/s"
            )

    # Save raw measurements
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

    # Save summary
    summary = []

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
            int(0.95 * len(sorted_latencies)) - 1,
        )

        model_path = (
            FP32_MODEL
            if runtime_name == "FP32"
            else INT8_MODEL
        )

        summary.append({
            "runtime": runtime_name,
            "model_size_mb": (
                model_path.stat().st_size / (1024 ** 2)
            ),
            "median_latency_ms": statistics.median(latencies),
            "p95_latency_ms": sorted_latencies[p95_index],
            "mean_throughput_images_per_sec": statistics.mean(
                row["throughput_images_per_sec"]
                for row in rows
            ),
        })

    with SUMMARY_FILE.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 100)
    print("FINAL QUANTIZATION COMPARISON")
    print("=" * 100)

    for row in summary:
        print(row)

    print("\nFiles saved:")
    print("Raw:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)
    print("Quality:", QUALITY_FILE)


if __name__ == "__main__":
    main()
