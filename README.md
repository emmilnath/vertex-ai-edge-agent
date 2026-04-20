# Vertex AI Edge Agent Toolkit

**Build, optimize, and deploy hardware-aware AI agents from Google Cloud Vertex AI to edge devices.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Google Cloud](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI-4285F4?logo=google-cloud)](https://cloud.google.com/vertex-ai)

---

## What This Is

A Python toolkit that bridges the gap between **cloud-hosted AI models on Vertex AI** and **resource-constrained edge hardware** (Raspberry Pi, NVIDIA Jetson, microcontrollers, industrial gateways).

Most ML engineers build models in the cloud and stop there. But real-world AI often runs on devices with limited memory, power, and connectivity. This toolkit handles the full pipeline:

1. **Profile** your target hardware constraints (memory, compute, power budget)
2. **Optimize** Vertex AI models for those constraints (quantization, pruning, distillation)
3. **Export** to edge-ready formats (TFLite, ONNX, TensorRT)
4. **Benchmark** inference performance against your hardware profile
5. **Deploy** with a lightweight agent that handles offline inference, model updates, and telemetry

## Why This Exists

As an electrical engineer working in Cloud AI, I noticed that the tooling for deploying Vertex AI models to edge hardware is fragmented. Cloud engineers don't think about memory budgets. Embedded engineers don't know Vertex AI. This toolkit speaks both languages.

Built during [Google Cloud GEAR '26](https://developers.google.com/program/gear) and informed by real experience with carrier-grade infrastructure at Telefonica Germany.

## Quick Start

### Prerequisites

- Python 3.9+
- Google Cloud SDK with Vertex AI enabled
- A Google Cloud project with billing enabled

### Installation

```bash
git clone https://github.com/emmilnath/vertex-ai-edge-agent.git
cd vertex-ai-edge-agent
pip install -e .
```

### Define Your Hardware Profile

```python
from edge_agent import HardwareProfile

# Define your target device constraints
jetson_nano = HardwareProfile(
    name="NVIDIA Jetson Nano",
    memory_mb=4096,
    compute_tflops=0.472,
    power_budget_watts=10,
    supported_formats=["tflite", "tensorrt", "onnx"],
    has_gpu=True,
    has_npu=False,
)

raspberry_pi = HardwareProfile(
    name="Raspberry Pi 4",
    memory_mb=2048,
    compute_tflops=0.013,
    power_budget_watts=5,
    supported_formats=["tflite"],
    has_gpu=False,
    has_npu=False,
)
```

### Optimize a Vertex AI Model for Edge

```python
from edge_agent import EdgeOptimizer, VertexAISource

# Pull a model from Vertex AI Model Registry
source = VertexAISource(
    project="my-gcp-project",
    location="europe-west3",
    model_id="my-trained-model",
)

# Optimize for your target hardware
optimizer = EdgeOptimizer(
    source=source,
    target_hardware=raspberry_pi,
    optimization_strategy="balanced",  # "latency", "size", or "balanced"
)

result = optimizer.optimize()
print(result.summary())
# Model: my-trained-model
# Original size: 45.2 MB -> Optimized: 11.3 MB (75% reduction)
# Quantization: float32 -> int8 (dynamic range)
# Estimated latency: 142ms on Raspberry Pi 4
# Accuracy drop: -0.8% on validation set
```

### Benchmark on Hardware Profile

```python
from edge_agent import Benchmarker

bench = Benchmarker(
    model_path=result.output_path,
    hardware=raspberry_pi,
)

report = bench.run(num_iterations=100)
print(report)
# Latency (p50): 138ms
# Latency (p99): 167ms
# Memory peak: 89 MB
# Power estimate: 3.2W
# Fits hardware budget: YES
```

### Deploy Edge Agent

```python
from edge_agent import EdgeAgent

agent = EdgeAgent(
    model_path=result.output_path,
    hardware=raspberry_pi,
    sync_interval_minutes=60,      # Check Vertex AI for model updates
    offline_mode=True,             # Continue inference when disconnected
    telemetry_endpoint="https://my-project.cloudfunctions.net/telemetry",
)

# Run inference
prediction = agent.predict(input_data)

# Check agent status
print(agent.status())
# Model version: v3 (synced 12 min ago)
# Inference count: 1,247
# Avg latency: 141ms
# Connection: online
```

## Project Structure

```
vertex-ai-edge-agent/
├── src/
│   └── edge_agent/
│       ├── __init__.py          # Public API exports
│       ├── hardware.py          # HardwareProfile definitions & presets
│       ├── optimizer.py         # Model optimization pipeline
│       ├── benchmarker.py       # Performance benchmarking
│       ├── agent.py             # Edge deployment agent
│       ├── vertex_source.py     # Vertex AI Model Registry integration
│       ├── exporters/
│       │   ├── tflite.py        # TFLite export & quantization
│       │   ├── onnx.py          # ONNX export
│       │   └── tensorrt.py      # TensorRT optimization
│       └── utils/
│           ├── profiler.py      # Memory & compute profiling
│           └── telemetry.py     # Inference telemetry & monitoring
├── examples/
│   ├── optimize_for_jetson.py
│   ├── optimize_for_raspberry_pi.py
│   ├── deploy_anomaly_detector.py
│   └── industrial_iot_pipeline.py
├── hardware_profiles/
│   └── presets.yaml             # Pre-built profiles for common devices
├── tests/
│   ├── test_hardware.py
│   ├── test_optimizer.py
│   └── test_benchmarker.py
├── docs/
│   ├── getting_started.md
│   ├── hardware_profiles.md
│   └── optimization_strategies.md
├── pyproject.toml
├── LICENSE
└── README.md
```

## Hardware Profiles (Presets Included)

| Device | Memory | Compute | GPU/NPU | Best Format |
|--------|--------|---------|---------|-------------|
| Raspberry Pi 4 | 2–8 GB | 0.013 TFLOPS | No | TFLite |
| Raspberry Pi 5 | 4–8 GB | 0.032 TFLOPS | No | TFLite |
| NVIDIA Jetson Nano | 4 GB | 0.472 TFLOPS | GPU | TensorRT |
| NVIDIA Jetson Orin Nano | 8 GB | 40 TOPS | GPU | TensorRT |
| Google Coral Dev Board | 1 GB | 4 TOPS | Edge TPU | TFLite (EdgeTPU) |
| ESP32-S3 (MCU) | 0.5 MB | Minimal | No | TFLite Micro |
| Intel NUC (i7) | 16–64 GB | ~1 TFLOPS | No | ONNX / OpenVINO |
| Industrial Gateway (ARM) | 2–4 GB | 0.1 TFLOPS | Varies | TFLite / ONNX |

## Optimization Strategies

- **`latency`** — Prioritizes inference speed. Aggressive quantization (int8/int4), operator fusion, and hardware-specific optimizations.
- **`size`** — Prioritizes model size reduction. Pruning + quantization + weight sharing for deployment on memory-constrained devices.
- **`balanced`** — Default. Finds the best trade-off between latency, size, and accuracy retention.

## Roadmap

- [x] Hardware profiling and constraint modeling
- [x] TFLite export with quantization (int8, float16)
- [x] Vertex AI Model Registry integration
- [ ] ONNX export pipeline
- [ ] TensorRT optimization for Jetson
- [ ] Edge TPU compilation for Coral
- [ ] Over-the-air model update agent
- [ ] Power consumption estimation model
- [ ] Integration with Cloud IoT Core / Pub/Sub for telemetry
- [ ] Kubernetes-based fleet deployment for edge clusters

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Areas where help is especially appreciated:
- Adding new hardware profiles for devices you've tested
- Improving quantization accuracy for specific model architectures
- Edge TPU and NPU-specific optimizations
- Real-world deployment case studies

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.

## Author

**Emmanuel Nathaniel Agyekum-Asante**
Electrical Engineer → Cloud AI | Google Cloud GEAR '26 | GDG Nürnberg

- LinkedIn: [linkedin.com/in/theemmanuel](https://linkedin.com/in/theemmanuel)
- GitHub: [github.com/emmilnath](https://github.com/emmilnath)

---

*Built with lessons from carrier-grade infrastructure at Telefonica Germany and Google Cloud GEAR '26. If you find this useful, give it a star and share it with someone deploying AI at the edge.*
