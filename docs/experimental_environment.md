# Experimental Environment

## Hardware

- CPU: Intel Core i5-1135G7
- Generation: 11th Gen Intel
- Physical cores: 4
- Logical processors: 8
- RAM: 8 GB

## CPU Features

- AVX2
- AVX-512
- AVX-512 VNNI
- FMA

## Software Environment

- OS: Ubuntu running under WSL2
- Kernel: Linux 6.18.58.1-microsoft-standard-WSL2
- Python: 3.12 (project environment)

## Execution Target

- CPU inference

## Limitations

- Experiments are performed inside WSL2.
- CPU scheduling and resource allocation may be influenced by Windows.
- No discrete NVIDIA GPU is currently available in the environment.
- Results should be interpreted relative to this hardware and environment.
