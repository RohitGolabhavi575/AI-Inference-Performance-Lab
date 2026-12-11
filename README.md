# AI Inference Performance Lab

**Benchmarking and analyzing CPU-based neural network inference across model architectures, execution runtimes, thread configurations, batch sizes, and numerical precision.**

This project investigates a practical systems question:

*What actually makes neural network inference faster on resource-constrained CPU hardware?*

Rather than assuming that more threads, larger batches, smaller models, or lower numerical precision automatically improve performance, this project evaluates each factor through controlled experiments and profiling.

## Project Overview

The experiments use an Intel 11th Gen Core i5-1135G7 CPU in a WSL2 environment.

The project covers:

- CPU thread scaling for matrix multiplication and CNN inference.
- Batch-size impact on inference latency and throughput.
- Performance comparison across CNN architectures.
- PyTorch versus ONNX Runtime inference performance.
- FP32 versus INT8 static quantization.
- ONNX graph optimization and operator-level profiling.

## Key Results

The following results were obtained on the tested CPU environment. They are experimental observations, not universal performance claims.

| Experiment | Key Finding |
|---|---|
| Runtime comparison | ONNX Runtime achieved approximately **3.66× higher throughput** than PyTorch. |
| Architecture comparison | MobileNetV2 achieved the lowest median latency among the three evaluated architectures. |
| Thread scaling | Four threads delivered the highest measured CNN throughput. |
| Batch-size scaling | Batch size 1 achieved the highest measured throughput. |
| INT8 quantization | Model size decreased by approximately **71.8%**, but inference became slower. |

### 1. PyTorch vs ONNX Runtime

| Runtime | Median Latency | Throughput |
|---|---:|---:|
| PyTorch | 20.61 ms | 47.33 images/s |
| ONNX Runtime | 5.63 ms | 175.83 images/s |

<details>
<summary>View runtime comparison</summary>

![Runtime latency comparison](results/plots/runtime_latency.png)

</details>

### 2. CNN Architecture Comparison

| Model | Parameters | Median Latency | Throughput |
|---|---:|---:|---:|
| MobileNetV2 | 3.50M | 20.14 ms | 48.38 images/s |
| ResNet18 | 11.69M | 37.07 ms | 25.76 images/s |
| EfficientNet-B0 | 5.29M | 27.81 ms | 33.46 images/s |

![Architecture latency comparison](results/plots/architecture_latency.png)

### 3. CPU Thread Scaling

Four threads delivered the highest measured MobileNetV2 throughput. Increasing the thread count to eight did not improve throughput and resulted in higher P95 latency.

![CNN thread scaling](results/plots/cnn_thread_scaling.png)

### 4. Batch-Size Scaling

Batch size 1 achieved the highest measured throughput. Larger batches did not improve throughput in this CPU configuration.

![Batch size throughput](results/plots/batch_size_throughput.png)

### 5. FP32 vs INT8 Quantization

| Metric | FP32 | INT8 |
|---|---:|---:|
| Model size | 13.34 MB | 3.76 MB |
| Median latency | 5.76 ms | 9.46 ms |
| Throughput | 178.83 images/s | 106.09 images/s |
| Top-1 accuracy | 64.5% | 59.0% |
| Top-5 accuracy | 86.5% | 81.5% |

INT8 reduced model size substantially but increased latency and reduced measured accuracy.

![Quantization model size](results/plots/quantization_model_size.png)

![Quantization latency](results/plots/quantization_latency.png)

![Quantization accuracy](results/plots/quantization_accuracy.png)

## Technical Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Model Interchange | ONNX |
| Inference Runtime | ONNX Runtime |
| Quantization | ONNX Runtime Static Quantization |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| System Monitoring | psutil |
| Environment | Ubuntu on WSL2 |

## Repository Structure

```text
ai-inference-performance-lab/
│
├── analysis/
│   ├── analyze_cnn.py
│   ├── analyze_matmul.py
│   ├── analyze_ort_profile.py
│   └── ...
│
├── benchmarks/
│   ├── benchmark_matmul.py
│   ├── benchmark_cnn.py
│   ├── benchmark_batch_size.py
│   ├── benchmark_architectures.py
│   ├── benchmark_runtime.py
│   ├── quantize_mobilenet.py
│   └── ...
│
├── configs/
├── data/
│   └── README.md
│
├── docs/
│   ├── experimental_environment.md
│   └── technical_report.md
│
├── experiments/
├── models/
│   └── README.md
│
├── profiling/
├── results/
│   ├── raw/
│   ├── processed/
│   ├── plots/
│   └── profiling/
│
├── requirements.txt
└── README.md
```

## Reproducing the Experiments

### Prerequisites

- Python 3.12
- A CPU supporting the required PyTorch operations
- Git
- Sufficient memory for model execution and dataset processing

### 1. Clone the repository

```bash
git clone https://github.com/RohitGolabhavi575/AI-Inference-Performance-Lab.git

cd AI-Inference-Performance-Lab
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Download the dataset

Follow the instructions in [`data/README.md`](data/README.md) to download and extract Imagenette 160.

### 5. Generate model artifacts

Follow [`models/README.md`](models/README.md) for model export, quantization, and optimized graph generation.

### 6. Run benchmarks

The benchmark scripts are available under `benchmarks/`.

Run the relevant script from the repository root. Refer to each script for its supported configuration and execution parameters.

### 7. Analyze results

Analysis scripts are available under `analysis/`.

Consolidated CSV results and generated plots are available under:

- `results/processed/`
- `results/plots/`

## Detailed Technical Report

For the experimental methodology, detailed measurements, operator-level profiling, interpretation, and limitations, see:

**[Technical Report](docs/technical_report.md)**

## Important Limitations

This project is an experimental benchmarking study, not a production inference framework.

- Experiments were performed on a single CPU platform.
- Execution took place inside WSL2, so host scheduling and resource allocation may influence measurements.
- No discrete NVIDIA GPU was available.
- Quantization accuracy was evaluated on a limited sample of 200 images.
- Some measurements exhibited run-to-run variation and outliers.
- CPU instruction-set availability does not prove that a particular instruction was used during inference.
- Memory measurements are process RSS snapshots, not peak-memory measurements.

Results should be interpreted within the context of the tested hardware and software environment.

## Project Objective

The objective was to develop a practical understanding of neural network inference as a systems problem.

The experiments demonstrate that model architecture, runtime implementation, parallelism, batch size, numerical precision, and hardware characteristics interact in ways that cannot reliably be predicted from model size or theoretical optimization alone.

**The guiding principle: measure the actual execution behavior before deciding what to optimize.**
