# CPU Neural Network Inference: Performance Benchmarking and Analysis

## 1. Executive Summary

This project investigates how neural network inference performance changes across CPU thread counts, batch sizes, model architectures, inference runtimes, and numerical precision.

Experiments were conducted on an Intel Core i5-1135G7 CPU inside WSL2, using PyTorch and ONNX Runtime.

The main findings were:

- ONNX Runtime achieved approximately 3.66x the throughput of PyTorch in the tested MobileNetV2 runtime comparison.
- MobileNetV2 delivered the lowest median inference latency among the three evaluated architectures.
- Increasing CPU thread count did not produce consistent performance improvements. Four threads gave the best throughput in the CNN thread-scaling experiment.
- Larger batches did not improve throughput on this machine. Batch size 1 achieved the highest measured throughput.
- INT8 quantization reduced model size by approximately 71.8%, but increased inference latency and reduced measured classification accuracy.
- Optimizations that reduce model size or increase parallelism do not necessarily improve end-to-end inference performance.

These results are specific to the tested hardware, software versions, workloads, and execution environment. They should not be interpreted as universal performance rankings.

## 2. Experimental Environment

### Hardware

| Component | Specification |
|---|---|
| CPU | Intel Core i5-1135G7 |
| Generation | 11th Gen Intel |
| Physical cores | 4 |
| Logical processors | 8 |
| Host RAM | 8 GB |
| Execution target | CPU |

### CPU capabilities

The CPU reports support for:

- AVX2
- AVX-512
- AVX-512 VNNI
- FMA

CPU feature support does not, by itself, establish which instructions were used by a particular inference execution.

### Software

| Component | Version / Configuration |
|---|---|
| Operating system | Ubuntu under WSL2 |
| Python | 3.12 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| NumPy | 2.5.5 |
| Pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| psutil | 7.2.2 |

The host has 8 GB of RAM. Experiments ran inside WSL2, whose available memory can be more constrained than the host's total memory.

### Environment limitations

- Experiments ran inside WSL2 rather than directly on a native Linux installation.
- Windows and WSL2 resource scheduling may influence measurements.
- No discrete NVIDIA GPU was available.
- Results are specific to this CPU and software configuration.
- Process RSS measurements are snapshots, not peak-memory measurements.

## 3. Experimental Methodology

The project evaluates performance using several complementary measurements:

- **Median latency:** central inference latency, less sensitive to extreme observations than the mean.
- **P95 latency:** latency below which 95% of measured observations fall.
- **Throughput:** number of images processed per second.
- **Model size:** serialized model size on disk.
- **Accuracy:** top-1 and top-5 classification accuracy for the quantization evaluation.
- **Process RSS:** resident memory observed for the process at the measurement point.

Where applicable, experiments used warmup iterations followed by repeated measurements. Several comparisons used five rounds with randomized configuration order.

The matrix multiplication experiment used three independent runs of 100 samples per configuration. Its consolidated latency is the median of the three run-level medians. It is not the median of all pooled individual samples.

Memory measurements should be interpreted cautiously. RSS includes process-level allocations and may be affected by allocator caching and the libraries loaded into the process.

## 4. Matrix Multiplication: CPU Thread Scaling

Matrix multiplication provides a controlled way to observe how a CPU workload responds to increased parallelism.

Three matrix sizes were evaluated:

- 512 × 512
- 1024 × 1024
- 2048 × 2048

Each configuration was tested with 1, 2, 4, and 8 threads. Three runs were conducted, with 100 samples per configuration in each run.

### Consolidated results

| Matrix size | Threads | Median latency (ms) |
|---:|---:|---:|
| 512 | 1 | 2.734 |
| 512 | 2 | 1.728 |
| 512 | 4 | 1.625 |
| 512 | 8 | 0.934 |
| 1024 | 1 | 20.804 |
| 1024 | 2 | 13.292 |
| 1024 | 4 | 13.040 |
| 1024 | 8 | 7.731 |
| 2048 | 1 | 165.254 |
| 2048 | 2 | 102.226 |
| 2048 | 4 | 101.876 |
| 2048 | 8 | 61.655 |

![Matrix multiplication thread scaling](../results/plots/matmul_thread_scaling.png)

### Analysis

Increasing the thread count reduced median latency across the tested matrix sizes.

For the 2048 × 2048 workload, the 8-thread configuration achieved approximately 2.68x the speed of the 1-thread configuration, based on the consolidated medians.

However, the improvement was not proportional to the increase in thread count. This is expected in practical CPU workloads, where parallel execution is affected by factors such as synchronization, memory access, scheduling, and available compute resources.

The results also show substantial run-to-run variation in some configurations. For example, the worst observed maximum for the 2048 matrix at 8 threads was considerably higher than its typical latency.

### Finding

Thread-level parallelism can improve throughput for computationally intensive workloads, but additional threads do not translate directly into proportional speedup. Measurement noise and system scheduling also matter.

## 5. CNN Inference: Thread Scaling

MobileNetV2 was used to evaluate thread scaling in a neural network inference workload.

Configuration:

- Model: MobileNetV2
- Precision: FP32
- Input: 1 × 3 × 224 × 224
- Batch size: 1
- Thread counts: 1, 2, 4, and 8
- Five rounds
- 20 warmup iterations and 100 measured iterations per round
- Randomized configuration order

### Results

| Threads | Median latency (ms) | P95 latency (ms) | Throughput (images/s) |
|---:|---:|---:|---:|
| 1 | 21.561 | 26.758 | 44.60 |
| 2 | 20.147 | 34.533 | 44.33 |
| 4 | 20.958 | 26.390 | 47.52 |
| 8 | 19.908 | 57.602 | 39.02 |

![CNN thread scaling](../results/plots/cnn_thread_scaling.png)

### Analysis

The lowest median latency was observed with 8 threads, but this configuration did not deliver the highest throughput.

Four threads achieved the highest measured throughput at approximately 47.52 images per second. The 8-thread configuration had a substantially higher P95 latency and lower throughput.

The difference between median latency and P95 latency is important here. Looking only at median latency would make the 8-thread configuration appear attractive, while the tail-latency and throughput measurements reveal a less favorable result.

### Finding

The best thread configuration depends on the performance metric. In this experiment, four threads offered the best throughput, while eight threads showed less predictable latency.

More threads should not automatically be treated as better.

## 6. CNN Inference: Batch-Size Scaling

The next experiment evaluated whether processing multiple images in one inference call improves CPU throughput.

Configuration:

- Model: MobileNetV2
- Precision: FP32
- CPU threads: 4
- Batch sizes: 1, 2, 4, 8, and 16
- Five rounds
- 10 warmup calls and 50 measured calls per round

### Results

| Batch size | Median batch latency (ms) | Median per-image latency (ms) | Throughput (images/s) |
|---:|---:|---:|---:|
| 1 | 19.024 | 19.024 | 53.31 |
| 2 | 36.774 | 18.387 | 52.50 |
| 4 | 77.998 | 19.499 | 50.69 |
| 8 | 179.072 | 22.384 | 43.06 |
| 16 | 379.705 | 23.732 | 40.10 |

![Batch size throughput](../results/plots/batch_size_throughput.png)

### Analysis

Batch size 2 slightly reduced median per-image latency compared with batch size 1. However, it did not improve overall throughput.

As batch size increased beyond 2, both per-image latency and total throughput moved in an unfavorable direction.

This indicates that the tested CPU workload did not benefit from larger batches. The overhead and resource demands associated with processing larger batches may outweigh the benefits of amortizing per-call overhead.

### Finding

Batching is not inherently beneficial for CPU inference. Batch size 1 delivered the highest measured throughput in this experiment.

The optimal batch size depends on the hardware, model, workload, and latency requirements.

## 7. CNN Architecture Comparison

Three CNN architectures were evaluated under the same general inference configuration.

Models:

- MobileNetV2
- ResNet18
- EfficientNet-B0

Configuration:

- FP32
- CPU
- Batch size 1
- 4 threads
- 224 × 224 input
- Five rounds
- 20 warmup iterations and 100 measured iterations per round
- Randomized model execution order

### Results

| Model | Parameters | Median latency (ms) | P95 latency (ms) | Throughput (images/s) |
|---|---:|---:|---:|---:|
| MobileNetV2 | 3,504,872 | 20.143 | 27.009 | 48.38 |
| ResNet18 | 11,689,512 | 37.065 | 57.062 | 25.76 |
| EfficientNet-B0 | 5,288,548 | 27.811 | 48.236 | 33.46 |

![Architecture latency comparison](../results/plots/architecture_latency.png)

### Analysis

MobileNetV2 achieved the lowest median latency and highest throughput among the evaluated architectures.

It was approximately 1.84x faster than ResNet18 based on median latency.

EfficientNet-B0 had fewer parameters than ResNet18 but still showed higher median latency than MobileNetV2. This illustrates why parameter count alone is insufficient to predict inference performance.

Actual execution cost also depends on the operations used by the architecture, their implementation in the runtime, memory access patterns, and hardware characteristics.

### Finding

MobileNetV2 was the fastest architecture in this particular comparison. This does not establish that it is the most accurate or best model for every application; model quality was not compared in this experiment.

## 8. Inference Runtime Comparison: PyTorch vs ONNX Runtime

This experiment compared two inference runtimes using the same MobileNetV2 architecture.

Configuration:

- MobileNetV2 with randomly initialized weights
- FP32
- CPU
- Batch size 1
- 4 threads
- Same model exported to ONNX
- Output equivalence validated between the two execution paths
- Five rounds with 100 measured iterations per round

The maximum absolute output difference was approximately 1.9984 × 10^-15, indicating numerical agreement within floating-point tolerance for the tested input.

### Results

| Runtime | Median latency (ms) | P95 latency (ms) | Throughput (images/s) |
|---|---:|---:|---:|
| PyTorch | 20.610 | 27.980 | 47.33 |
| ONNX Runtime | 5.628 | 7.302 | 175.83 |

![Runtime latency comparison](../results/plots/runtime_latency.png)

### Analysis

ONNX Runtime achieved approximately 3.66x the throughput of PyTorch in this configuration.

Its median latency was also substantially lower.

This demonstrates that inference runtime selection can have a significant effect on CPU performance, even when the underlying model architecture and weights remain unchanged.

The comparison used randomly initialized weights. It is therefore a runtime performance experiment, not an evaluation of pretrained model quality.

The RSS values from this experiment should not be used to compare the memory efficiency of the runtimes because both runtimes were loaded in the same process.

### Finding

ONNX Runtime was substantially faster than PyTorch in the tested setup. This result is specific to the model, execution configuration, runtime versions, and hardware used.

## 9. Model Quantization: FP32 vs INT8

Quantization was evaluated to investigate whether reducing numerical precision could improve inference efficiency and reduce model size.

A pretrained MobileNetV2 model was exported to ONNX and statically quantized using ONNX Runtime.

### Quantization configuration

- Model: pretrained MobileNetV2
- Dataset: Imagenette 160
- Calibration images: 200
- Evaluation images: 200
- Quantization: static quantization
- Format: QDQ
- Activations: QInt8
- Weights: QInt8
- Calibration method: MinMax
- Weight quantization: per-channel
- Targeted operators: Conv, MatMul, and Gemm

### Model size

| Precision | Model size (MB) |
|---|---:|
| FP32 | 13.344 |
| INT8 | 3.763 |

![Quantization model size](../results/plots/quantization_model_size.png)

The INT8 model was approximately 71.8% smaller than the FP32 model, or about 3.55x smaller.

### Classification accuracy

| Precision | Top-1 accuracy | Top-5 accuracy |
|---|---:|---:|
| FP32 | 64.5% | 86.5% |
| INT8 | 59.0% | 81.5% |

![Quantization accuracy](../results/plots/quantization_accuracy.png)

The INT8 model had a 5.5 percentage-point reduction in top-1 accuracy and a 5.0 percentage-point reduction in top-5 accuracy.

These accuracy measurements are preliminary because the evaluation used only 200 images.

### Inference performance

| Precision | Median latency (ms) | P95 latency (ms) | Throughput (images/s) |
|---|---:|---:|---:|
| FP32 | 5.759 | 6.495 | 178.83 |
| INT8 | 9.455 | 10.915 | 106.09 |

![Quantization latency](../results/plots/quantization_latency.png)

In this experiment, INT8 had approximately 64.2% higher median latency and approximately 40.7% lower throughput than FP32.

### Analysis

The results demonstrate that model compression and inference acceleration are different objectives.

INT8 substantially reduced the serialized model size, but it did not improve inference speed in this environment. It also introduced a measurable accuracy reduction on the evaluation sample.

A smaller model is not necessarily a faster model. The final performance depends on the runtime's operator implementations, hardware support, graph transformations, and the overhead of quantized execution.

### Operator-level profiling

The optimized ONNX Runtime graphs were inspected to understand how the runtime transformed the models.

The optimized FP32 graph contained 56 nodes, including 52 `com.microsoft.nchwc::Conv` nodes.

The optimized INT8 graph contained 314 nodes, including:

- 37 `com.microsoft::QLinearConv` nodes
- 1 `QGemm` node
- 111 `DequantizeLinear` nodes
- 71 `QuantizeLinear` nodes
- 15 ordinary `Conv` nodes
- Additional operations including `Clip`, `Transpose`, and `Add`

This confirms that the optimized INT8 graph contained quantized operators. It would be incorrect to conclude that ONNX Runtime ignored quantization and executed the entire model in FP32.

Profiling also showed execution time associated with quantization and dequantization operations, as well as ordinary convolution and layout-related operations.

These profiler node durations are cumulative across profiled executions, including warmup and measured iterations. They may include overlapping work and must not be added together or treated as end-to-end inference latency.

The profiling results suggest that the overhead surrounding quantized execution may have offset computational benefits in this workload. They do not establish the exact cause of the measured latency difference.

Although the CPU supports AVX-512 VNNI, the experiments did not establish through instruction-level profiling that VNNI instructions were actually used.

### Finding

For this particular CPU and runtime configuration, FP32 was the better inference-performance choice. INT8 was useful for reducing model size, but came with slower inference and lower measured accuracy.

Quantization should be evaluated against the target hardware and workload rather than assumed to be an automatic optimization.

## 10. Cross-Experiment Findings

The experiments reveal several broader lessons.

### 10.1 Hardware utilization must be measured

Increasing thread count does not guarantee proportional speedup. Thread scaling should be evaluated using latency, throughput, and tail latency rather than thread count alone.

### 10.2 Batch size is workload-dependent

Larger batches can improve throughput in some environments, but they can also increase latency and memory demands. In this experiment, batch size 1 achieved the highest throughput.

### 10.3 Architecture complexity is not equivalent to inference cost

Parameter count is useful for describing model size, but it does not fully represent computational cost or runtime efficiency.

### 10.4 Runtime selection matters

The PyTorch and ONNX Runtime comparison showed that the execution engine can have a substantial impact on inference performance.

### 10.5 Compression is not synonymous with acceleration

INT8 reduced serialized model size but performed worse in latency and throughput. Model compression, numerical accuracy, and execution speed must be evaluated independently.

### 10.6 Tail latency matters

A configuration with a good median can still have poor P95 latency. This was particularly visible in the 8-thread CNN experiment.

## 11. Limitations and Threats to Validity

The results have several limitations:

1. **Hardware scope:** All experiments were performed on one CPU platform. Results may differ significantly on other processors.
2. **Virtualized environment:** WSL2 and Windows scheduling may affect timing and resource availability.
3. **No GPU comparison:** The project evaluates CPU inference only.
4. **Measurement noise:** Some experiments showed outliers and run-to-run variation.
5. **Limited quantization evaluation:** Classification quality was evaluated on only 200 images. The results are not sufficient to establish production-level accuracy.
6. **Runtime benchmark scope:** The PyTorch vs ONNX Runtime comparison used randomly initialized weights.
7. **Memory measurement:** RSS snapshots do not represent peak memory usage. Some runtime comparisons also loaded multiple runtimes in one process.
8. **Instruction utilization:** CPU feature availability does not prove that a particular instruction set was used during inference.
9. **Profiling interpretation:** Cumulative operator durations are not directly equivalent to end-to-end latency.

These limitations should be considered before applying the findings to production systems.

## 12. Conclusion

This project demonstrates a practical benchmarking and analysis workflow for CPU-based neural network inference.

The most important result is that inference performance depends on the interaction between model architecture, execution runtime, thread configuration, batch size, numerical precision, and hardware.

The experiments showed that:

- ONNX Runtime significantly outperformed PyTorch in the tested runtime comparison.
- MobileNetV2 was the fastest of the three evaluated architectures.
- Four threads provided the best measured CNN throughput.
- Batch size 1 achieved the highest measured throughput.
- INT8 reduced model size but did not improve inference speed or preserve the FP32 accuracy in this evaluation.

The central lesson is that optimization decisions should be driven by measurements on the intended deployment environment. A theoretically attractive optimization is not necessarily an effective one in practice.

## 13. Reproducibility

The repository includes:

- Benchmark scripts
- Analysis scripts
- Raw CSV measurements
- Consolidated result CSVs
- Generated plots
- Experimental environment documentation
- Dependency version pins

Large datasets, exported model binaries, and profiling traces are excluded from version control. Refer to the repository's data and model documentation for acquisition and reproduction instructions.

