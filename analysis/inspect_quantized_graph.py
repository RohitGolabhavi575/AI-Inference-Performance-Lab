
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto


FP32_PATH = Path("models/mobilenet_v2_pretrained_fp32.onnx")
INT8_PATH = Path("models/mobilenet_v2_static_int8.onnx")


def inspect_model(path):

    print("\n" + "=" * 100)
    print("MODEL:", path)
    print("=" * 100)

    model = onnx.load(str(path))
    graph = model.graph

    print("Total graph nodes:", len(graph.node))

    operator_counts = Counter(
        (node.domain or "ai.onnx", node.op_type)
        for node in graph.node
    )

    print("\nOPERATOR COUNTS")

    for (domain, op_type), count in sorted(
        operator_counts.items(),
        key=lambda item: (-item[1], item[0])
    ):
        print(f"{domain:<20} {op_type:<25} {count:>6}")

    print("\nQUANTIZATION OPERATORS")

    for op_type in [
        "QuantizeLinear",
        "DequantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "Conv",
        "MatMul",
        "Gemm",
        "Clip",
    ]:
        count = sum(
            node.op_type == op_type
            for node in graph.node
        )

        print(f"{op_type:<25} {count}")

    # Map graph tensor names to their producer nodes.
    producers = {}

    for node in graph.node:
        for output in node.output:
            producers[output] = node

    print("\nCONVOLUTION INPUT PATHS")

    conv_nodes = [
        node for node in graph.node
        if node.op_type in ("Conv", "QLinearConv")
    ]

    for index, node in enumerate(conv_nodes):

        print(f"\nConvolution {index + 1}: {node.name}")

        for input_name in node.input:

            producer = producers.get(input_name)

            if producer is None:
                print(
                    f"  Input {input_name}: "
                    "graph input or initializer"
                )
            else:
                print(
                    f"  Input {input_name}: "
                    f"produced by {producer.op_type} "
                    f"({producer.name})"
                )

    print("\nINITIALIZER STORAGE")

    initializer_bytes = sum(
        len(initializer.raw_data)
        for initializer in graph.initializer
    )

    print(
        f"Total raw initializer storage: "
        f"{initializer_bytes / (1024 ** 2):.2f} MB"
    )

    print(
        f"File size: "
        f"{path.stat().st_size / (1024 ** 2):.2f} MB"
    )


def main():

    inspect_model(FP32_PATH)
    inspect_model(INT8_PATH)


if __name__ == "__main__":
    main()
