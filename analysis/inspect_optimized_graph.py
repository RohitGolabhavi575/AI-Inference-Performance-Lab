
from collections import Counter
from pathlib import Path

import onnx
import onnxruntime as ort


MODELS = {
    "FP32": Path("models/mobilenet_v2_pretrained_fp32.onnx"),
    "INT8": Path("models/mobilenet_v2_static_int8.onnx"),
}

OUTPUT_DIR = Path("models/optimized")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_optimized_model(name, model_path):

    optimized_path = OUTPUT_DIR / f"{name.lower()}_optimized.onnx"

    options = ort.SessionOptions()

    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.optimized_model_filepath = str(optimized_path)

    print(f"\nOptimizing {name}...")

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    print("Providers:", session.get_providers())

    del session

    print("Optimized graph saved:", optimized_path)

    model = onnx.load(str(optimized_path))

    counts = Counter(
        (node.domain or "ai.onnx", node.op_type)
        for node in model.graph.node
    )

    print("\n" + "=" * 85)
    print(f"{name} OPTIMIZED GRAPH")
    print("=" * 85)

    print("Total nodes:", len(model.graph.node))

    for (domain, op_type), count in sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        print(f"{domain:<30} {op_type:<30} {count:>5}")

    print("\nQuantization-related operators:")

    for op_type in [
        "QuantizeLinear",
        "DequantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "ConvInteger",
        "DynamicQuantizeLinear",
    ]:
        count = sum(
            node.op_type == op_type
            for node in model.graph.node
        )

        print(f"{op_type:<30} {count}")

    print("\nOther fused or contrib operators:")

    for node in model.graph.node:

        if node.domain not in ("", "ai.onnx"):
            print(
                f"{node.domain:<30} "
                f"{node.op_type:<30} "
                f"{node.name}"
            )

    print("\nFile size: {:.2f} MB".format(
        optimized_path.stat().st_size / (1024 ** 2)
    ))


def main():

    print("ONNX Runtime:", ort.__version__)

    for name, model_path in MODELS.items():

        inspect_optimized_model(
            name,
            model_path,
        )


if __name__ == "__main__":
    main()
