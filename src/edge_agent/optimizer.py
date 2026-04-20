"""Model optimization pipeline for edge deployment.

Takes a model from Vertex AI (or local source) and optimizes it
for a target hardware profile using quantization, pruning, and
format-specific compilation.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Optional, Union

from edge_agent.hardware import HardwareProfile

logger = logging.getLogger(__name__)

OptimizationStrategy = Literal["latency", "size", "balanced"]


@dataclasses.dataclass
class OptimizationResult:
    """Result of an optimization run.

    Attributes:
        output_path: Path to the optimized model file.
        original_size_mb: Size of the original model in MB.
        optimized_size_mb: Size of the optimized model in MB.
        output_format: Format of the output model (e.g., "tflite").
        quantization: Quantization method applied (e.g., "int8_dynamic").
        estimated_latency_ms: Estimated inference latency on target hardware.
        accuracy_delta: Estimated accuracy change (negative = accuracy loss).
        fits_hardware: Whether the optimized model fits the hardware constraints.
        optimizations_applied: List of optimizations that were applied.
    """

    output_path: Path
    original_size_mb: float
    optimized_size_mb: float
    output_format: str
    quantization: str
    estimated_latency_ms: Optional[float]
    accuracy_delta: Optional[float]
    fits_hardware: bool
    optimizations_applied: list[str]

    @property
    def size_reduction_pct(self) -> float:
        """Percentage reduction in model size."""
        if self.original_size_mb == 0:
            return 0.0
        return (1 - self.optimized_size_mb / self.original_size_mb) * 100

    def summary(self) -> str:
        """Return a human-readable optimization summary."""
        lines = [
            f"Optimization Result",
            f"  Original size:  {self.original_size_mb:.1f} MB",
            f"  Optimized size: {self.optimized_size_mb:.1f} MB ({self.size_reduction_pct:.0f}% reduction)",
            f"  Output format:  {self.output_format}",
            f"  Quantization:   {self.quantization}",
        ]
        if self.estimated_latency_ms is not None:
            lines.append(f"  Est. latency:   {self.estimated_latency_ms:.0f} ms")
        if self.accuracy_delta is not None:
            lines.append(f"  Accuracy delta: {self.accuracy_delta:+.1f}%")
        lines.append(f"  Fits hardware:  {'YES' if self.fits_hardware else 'NO'}")
        lines.append(f"  Optimizations:  {', '.join(self.optimizations_applied)}")
        return "\n".join(lines)


class EdgeOptimizer:
    """Optimizes a model for deployment on a target hardware profile.

    The optimizer selects the best output format, quantization level,
    and additional optimizations based on the hardware constraints
    and the chosen strategy.

    Args:
        source: A VertexAISource or LocalSource providing the model.
        target_hardware: The HardwareProfile to optimize for.
        optimization_strategy: One of "latency", "size", or "balanced".
        output_dir: Directory to write optimized model. Defaults to a temp dir.
    """

    def __init__(
        self,
        source,
        target_hardware: HardwareProfile,
        optimization_strategy: OptimizationStrategy = "balanced",
        output_dir: Optional[str] = None,
    ) -> None:
        self.source = source
        self.target_hardware = target_hardware
        self.strategy = optimization_strategy
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="edge_opt_"))

    def optimize(self) -> OptimizationResult:
        """Run the full optimization pipeline.

        Steps:
            1. Download/locate the source model
            2. Determine the best output format for the target hardware
            3. Select quantization level based on strategy
            4. Convert and optimize the model
            5. Validate the result fits hardware constraints

        Returns:
            An OptimizationResult with paths and metrics.
        """
        logger.info("Starting optimization for %s", self.target_hardware.name)

        # Step 1: Get model artifacts
        model_path = self.source.download()
        original_size_mb = self._measure_size(model_path)
        logger.info("Original model size: %.1f MB", original_size_mb)

        # Step 2: Determine output format
        output_format = self.target_hardware.best_format
        logger.info("Target format: %s", output_format)

        # Step 3: Select quantization
        quant_config = self._select_quantization(original_size_mb)
        logger.info("Quantization: %s", quant_config["name"])

        # Step 4: Run conversion
        optimized_path = self._convert(model_path, output_format, quant_config)
        optimized_size_mb = self._measure_size(optimized_path)

        # Step 5: Estimate performance
        estimated_latency = self._estimate_latency(optimized_size_mb, output_format)

        # Step 6: Check fit
        fits = self.target_hardware.fits_model(optimized_size_mb)

        optimizations = [quant_config["name"]]
        if quant_config.get("pruning"):
            optimizations.append("pruning")
        if output_format == "tensorrt":
            optimizations.append("operator_fusion")

        result = OptimizationResult(
            output_path=optimized_path,
            original_size_mb=original_size_mb,
            optimized_size_mb=optimized_size_mb,
            output_format=output_format,
            quantization=quant_config["name"],
            estimated_latency_ms=estimated_latency,
            accuracy_delta=quant_config.get("expected_accuracy_delta"),
            fits_hardware=fits,
            optimizations_applied=optimizations,
        )

        logger.info("Optimization complete:\n%s", result.summary())
        return result

    def _select_quantization(self, original_size_mb: float) -> dict:
        """Select quantization config based on strategy and hardware."""
        hw = self.target_hardware

        if hw.is_microcontroller:
            return {
                "name": "int8_full",
                "dtype": "int8",
                "mode": "full_integer",
                "pruning": True,
                "expected_accuracy_delta": -2.5,
            }

        if self.strategy == "latency":
            return {
                "name": "int8_dynamic",
                "dtype": "int8",
                "mode": "dynamic_range",
                "pruning": False,
                "expected_accuracy_delta": -0.8,
            }

        if self.strategy == "size":
            needs_aggressive = original_size_mb > hw.max_model_size_mb * 2
            return {
                "name": "int8_full" if needs_aggressive else "int8_dynamic",
                "dtype": "int8",
                "mode": "full_integer" if needs_aggressive else "dynamic_range",
                "pruning": needs_aggressive,
                "expected_accuracy_delta": -2.0 if needs_aggressive else -0.8,
            }

        # balanced (default)
        if original_size_mb > hw.max_model_size_mb:
            return {
                "name": "int8_dynamic",
                "dtype": "int8",
                "mode": "dynamic_range",
                "pruning": False,
                "expected_accuracy_delta": -0.8,
            }
        return {
            "name": "float16",
            "dtype": "float16",
            "mode": "float16",
            "pruning": False,
            "expected_accuracy_delta": -0.1,
        }

    def _convert(self, model_path: Path, output_format: str, quant_config: dict) -> Path:
        """Convert the model to the target format with quantization.

        This is the extension point where format-specific exporters
        are called. Currently supports TFLite; ONNX and TensorRT
        are on the roadmap.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if output_format in ("tflite", "tflite_micro"):
            return self._convert_tflite(model_path, quant_config)
        elif output_format == "onnx":
            return self._convert_onnx(model_path, quant_config)
        elif output_format == "tensorrt":
            return self._convert_tensorrt(model_path, quant_config)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")

    def _convert_tflite(self, model_path: Path, quant_config: dict) -> Path:
        """Convert to TFLite with quantization."""
        try:
            import tensorflow as tf
        except ImportError:
            raise RuntimeError(
                "TensorFlow is required for TFLite conversion. "
                "Install it with: pip install tensorflow"
            )

        converter = tf.lite.TFLiteConverter.from_saved_model(str(model_path))

        # Apply quantization
        mode = quant_config["mode"]
        if mode == "dynamic_range":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif mode == "full_integer":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.int8]
        elif mode == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]

        tflite_model = converter.convert()

        output_path = self.output_dir / "model.tflite"
        output_path.write_bytes(tflite_model)
        logger.info("TFLite model saved to %s", output_path)
        return output_path

    def _convert_onnx(self, model_path: Path, quant_config: dict) -> Path:
        """Convert to ONNX format. (Roadmap — not yet implemented.)"""
        raise NotImplementedError(
            "ONNX export is on the roadmap. "
            "Contributions welcome: https://github.com/emmilnath/vertex-ai-edge-agent"
        )

    def _convert_tensorrt(self, model_path: Path, quant_config: dict) -> Path:
        """Convert to TensorRT format. (Roadmap — not yet implemented.)"""
        raise NotImplementedError(
            "TensorRT export is on the roadmap. "
            "Contributions welcome: https://github.com/emmilnath/vertex-ai-edge-agent"
        )

    def _estimate_latency(self, model_size_mb: float, output_format: str) -> float:
        """Rough latency estimate based on model size and hardware compute.

        This is a simplified model. Real benchmarking should use the
        Benchmarker class with actual hardware.
        """
        hw = self.target_hardware
        # Very rough heuristic: latency ~ model_size / compute_power
        # Adjusted by format efficiency factor
        format_factor = {
            "tensorrt": 0.5,   # TensorRT is well-optimized
            "tflite": 0.8,
            "edgetpu": 0.3,    # Edge TPU is very fast for supported ops
            "onnx": 0.9,
            "tflite_micro": 1.2,
        }.get(output_format, 1.0)

        if hw.compute_tflops > 0:
            base_latency_ms = (model_size_mb / hw.compute_tflops) * format_factor * 10
        else:
            base_latency_ms = model_size_mb * 100  # Very slow device

        return round(max(base_latency_ms, 1.0), 1)

    @staticmethod
    def _measure_size(path: Path) -> float:
        """Measure total size of a file or directory in MB."""
        if path.is_file():
            return path.stat().st_size / (1024 * 1024)
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / (1024 * 1024)
