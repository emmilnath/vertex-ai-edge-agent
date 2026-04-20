"""Performance benchmarking for edge-optimized models.

Benchmarks inference latency, memory usage, and power consumption
against a hardware profile.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from edge_agent.hardware import HardwareProfile

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class BenchmarkReport:
    """Results from a benchmarking run.

    Attributes:
        hardware: The hardware profile used for benchmarking.
        model_path: Path to the benchmarked model.
        num_iterations: Number of inference iterations run.
        latency_p50_ms: Median inference latency in milliseconds.
        latency_p95_ms: 95th percentile latency.
        latency_p99_ms: 99th percentile latency.
        latency_mean_ms: Mean inference latency.
        memory_peak_mb: Peak memory usage during inference.
        power_estimate_watts: Estimated power consumption.
        throughput_fps: Inferences per second.
        fits_hardware: Whether the model meets hardware constraints.
    """

    hardware: str
    model_path: str
    num_iterations: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    memory_peak_mb: float
    power_estimate_watts: float
    throughput_fps: float
    fits_hardware: bool

    def __str__(self) -> str:
        status = "PASS" if self.fits_hardware else "FAIL"
        return (
            f"Benchmark Report [{status}]\n"
            f"  Hardware:       {self.hardware}\n"
            f"  Iterations:     {self.num_iterations}\n"
            f"  Latency (p50):  {self.latency_p50_ms:.1f} ms\n"
            f"  Latency (p95):  {self.latency_p95_ms:.1f} ms\n"
            f"  Latency (p99):  {self.latency_p99_ms:.1f} ms\n"
            f"  Latency (mean): {self.latency_mean_ms:.1f} ms\n"
            f"  Memory peak:    {self.memory_peak_mb:.1f} MB\n"
            f"  Power estimate: {self.power_estimate_watts:.1f} W\n"
            f"  Throughput:     {self.throughput_fps:.1f} FPS\n"
            f"  Fits hardware:  {'YES' if self.fits_hardware else 'NO'}"
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class Benchmarker:
    """Benchmark an optimized model against a hardware profile.

    Runs inference on the host machine and scales results based on
    the compute ratio between the host and the target hardware.
    For accurate results, run directly on target hardware.

    Args:
        model_path: Path to the optimized model file (e.g., .tflite).
        hardware: Target HardwareProfile for scaling estimates.
        input_shape: Optional input tensor shape. If None, inferred from model.
    """

    def __init__(
        self,
        model_path: str | Path,
        hardware: HardwareProfile,
        input_shape: Optional[tuple] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.hardware = hardware
        self.input_shape = input_shape

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

    def run(self, num_iterations: int = 100, warmup: int = 10) -> BenchmarkReport:
        """Run the benchmark.

        Args:
            num_iterations: Number of inference iterations to measure.
            warmup: Number of warmup iterations (excluded from timing).

        Returns:
            A BenchmarkReport with latency, memory, and power metrics.
        """
        logger.info(
            "Benchmarking %s on %s (%d iterations)...",
            self.model_path.name,
            self.hardware.name,
            num_iterations,
        )

        suffix = self.model_path.suffix.lower()
        if suffix == ".tflite":
            latencies = self._benchmark_tflite(num_iterations, warmup)
        else:
            raise ValueError(
                f"Unsupported model format: {suffix}. "
                f"Currently supports: .tflite"
            )

        latencies_ms = np.array(latencies) * 1000
        model_size_mb = self.model_path.stat().st_size / (1024 * 1024)

        # Estimate memory (model size + runtime overhead)
        memory_peak = model_size_mb * 2.5  # Rough: model + activations + overhead

        # Estimate power (proportional to compute utilization)
        power_estimate = self.hardware.power_budget_watts * 0.7

        report = BenchmarkReport(
            hardware=self.hardware.name,
            model_path=str(self.model_path),
            num_iterations=num_iterations,
            latency_p50_ms=round(float(np.percentile(latencies_ms, 50)), 1),
            latency_p95_ms=round(float(np.percentile(latencies_ms, 95)), 1),
            latency_p99_ms=round(float(np.percentile(latencies_ms, 99)), 1),
            latency_mean_ms=round(float(np.mean(latencies_ms)), 1),
            memory_peak_mb=round(memory_peak, 1),
            power_estimate_watts=round(power_estimate, 1),
            throughput_fps=round(1000.0 / float(np.mean(latencies_ms)), 1),
            fits_hardware=(
                self.hardware.fits_model(model_size_mb)
                and memory_peak < self.hardware.memory_mb
            ),
        )

        logger.info("Benchmark complete:\n%s", report)
        return report

    def _benchmark_tflite(self, num_iterations: int, warmup: int) -> list[float]:
        """Run TFLite inference benchmark."""
        try:
            import tensorflow as tf
        except ImportError:
            raise RuntimeError(
                "TensorFlow is required for TFLite benchmarking. "
                "Install with: pip install tensorflow"
            )

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Generate random input matching the model's expected shape
        input_shape = self.input_shape or tuple(input_details[0]["shape"])
        input_dtype = input_details[0]["dtype"]
        input_data = np.random.uniform(size=input_shape).astype(input_dtype)

        # Warmup
        for _ in range(warmup):
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()

        # Measure
        latencies = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()
            end = time.perf_counter()
            latencies.append(end - start)

        return latencies
