"""Hardware profiling and constraint modeling for edge devices.

Defines hardware profiles that capture the constraints of target
deployment devices: memory, compute, power, and supported formats.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Optional

import yaml


@dataclasses.dataclass
class HardwareProfile:
    """Describes the constraints of a target edge device.

    Attributes:
        name: Human-readable device name (e.g., "Raspberry Pi 4").
        memory_mb: Available RAM in megabytes.
        compute_tflops: Peak compute capacity in TFLOPS (or TOPS / 1000).
        power_budget_watts: Maximum power consumption allowed for inference.
        supported_formats: List of model formats the device can run
            (e.g., ["tflite", "onnx", "tensorrt"]).
        has_gpu: Whether the device has a GPU available for inference.
        has_npu: Whether the device has a dedicated neural processing unit.
        max_model_size_mb: Optional hard limit on model file size in MB.
            If None, derived from memory_mb.
        notes: Optional free-text notes about the device.
    """

    name: str
    memory_mb: float
    compute_tflops: float
    power_budget_watts: float
    supported_formats: list[str]
    has_gpu: bool = False
    has_npu: bool = False
    max_model_size_mb: Optional[float] = None
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if self.max_model_size_mb is None:
            # Rule of thumb: model should not exceed 25% of available RAM
            self.max_model_size_mb = self.memory_mb * 0.25

        # Normalize format names
        self.supported_formats = [f.lower().strip() for f in self.supported_formats]

    @property
    def is_microcontroller(self) -> bool:
        """Returns True if the device has MCU-level resources (< 10 MB RAM)."""
        return self.memory_mb < 10

    @property
    def best_format(self) -> str:
        """Returns the recommended model format for this hardware.

        Priority: tensorrt (GPU) > edgetpu (NPU) > tflite > onnx > tflite_micro
        """
        if self.has_gpu and "tensorrt" in self.supported_formats:
            return "tensorrt"
        if self.has_npu and "edgetpu" in self.supported_formats:
            return "edgetpu"
        if "tflite" in self.supported_formats:
            if self.is_microcontroller:
                return "tflite_micro"
            return "tflite"
        if "onnx" in self.supported_formats:
            return "onnx"
        return self.supported_formats[0] if self.supported_formats else "tflite"

    def fits_model(self, model_size_mb: float) -> bool:
        """Check whether a model of the given size fits this hardware."""
        return model_size_mb <= self.max_model_size_mb

    def summary(self) -> str:
        """Return a human-readable summary of the hardware profile."""
        gpu_npu = []
        if self.has_gpu:
            gpu_npu.append("GPU")
        if self.has_npu:
            gpu_npu.append("NPU")
        accelerator = ", ".join(gpu_npu) if gpu_npu else "None"

        lines = [
            f"Hardware Profile: {self.name}",
            f"  Memory: {self.memory_mb} MB",
            f"  Compute: {self.compute_tflops} TFLOPS",
            f"  Power budget: {self.power_budget_watts} W",
            f"  Accelerator: {accelerator}",
            f"  Supported formats: {', '.join(self.supported_formats)}",
            f"  Recommended format: {self.best_format}",
            f"  Max model size: {self.max_model_size_mb:.1f} MB",
        ]
        if self.notes:
            lines.append(f"  Notes: {self.notes}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize to a dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> HardwareProfile:
        """Create a HardwareProfile from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k in {f.name for f in dataclasses.fields(cls)}})


# ── Built-in presets ──

RASPBERRY_PI_4 = HardwareProfile(
    name="Raspberry Pi 4 (4 GB)",
    memory_mb=4096,
    compute_tflops=0.013,
    power_budget_watts=5,
    supported_formats=["tflite"],
    has_gpu=False,
    has_npu=False,
    notes="ARM Cortex-A72, quad-core 1.5 GHz. Best with int8 TFLite models.",
)

RASPBERRY_PI_5 = HardwareProfile(
    name="Raspberry Pi 5 (8 GB)",
    memory_mb=8192,
    compute_tflops=0.032,
    power_budget_watts=8,
    supported_formats=["tflite"],
    has_gpu=False,
    has_npu=False,
    notes="ARM Cortex-A76, quad-core 2.4 GHz.",
)

JETSON_NANO = HardwareProfile(
    name="NVIDIA Jetson Nano",
    memory_mb=4096,
    compute_tflops=0.472,
    power_budget_watts=10,
    supported_formats=["tflite", "tensorrt", "onnx"],
    has_gpu=True,
    has_npu=False,
    notes="128-core Maxwell GPU. Use TensorRT for best performance.",
)

JETSON_ORIN_NANO = HardwareProfile(
    name="NVIDIA Jetson Orin Nano (8 GB)",
    memory_mb=8192,
    compute_tflops=40.0,
    power_budget_watts=15,
    supported_formats=["tflite", "tensorrt", "onnx"],
    has_gpu=True,
    has_npu=False,
    notes="Ampere GPU with 1024 CUDA + 32 Tensor cores.",
)

CORAL_DEV_BOARD = HardwareProfile(
    name="Google Coral Dev Board",
    memory_mb=1024,
    compute_tflops=4.0,
    power_budget_watts=5,
    supported_formats=["tflite", "edgetpu"],
    has_gpu=False,
    has_npu=True,
    notes="Edge TPU coprocessor. Requires EdgeTPU-compiled TFLite models.",
)

ESP32_S3 = HardwareProfile(
    name="ESP32-S3 (Microcontroller)",
    memory_mb=0.5,
    compute_tflops=0.0001,
    power_budget_watts=0.5,
    supported_formats=["tflite_micro"],
    has_gpu=False,
    has_npu=False,
    notes="MCU-class device. Only TFLite Micro models < 300 KB.",
)

INTEL_NUC = HardwareProfile(
    name="Intel NUC (i7)",
    memory_mb=16384,
    compute_tflops=1.0,
    power_budget_watts=28,
    supported_formats=["onnx", "openvino", "tflite"],
    has_gpu=False,
    has_npu=False,
    notes="x86 edge server. Use ONNX Runtime or OpenVINO for best performance.",
)

INDUSTRIAL_GATEWAY_ARM = HardwareProfile(
    name="Industrial Gateway (ARM Cortex-A53)",
    memory_mb=2048,
    compute_tflops=0.05,
    power_budget_watts=10,
    supported_formats=["tflite", "onnx"],
    has_gpu=False,
    has_npu=False,
    notes="Typical industrial IoT gateway. Power and thermal constrained.",
)

_PRESETS: dict[str, HardwareProfile] = {
    "raspberry_pi_4": RASPBERRY_PI_4,
    "raspberry_pi_5": RASPBERRY_PI_5,
    "jetson_nano": JETSON_NANO,
    "jetson_orin_nano": JETSON_ORIN_NANO,
    "coral_dev_board": CORAL_DEV_BOARD,
    "esp32_s3": ESP32_S3,
    "intel_nuc": INTEL_NUC,
    "industrial_gateway_arm": INDUSTRIAL_GATEWAY_ARM,
}


def load_presets(yaml_path: Optional[str] = None) -> dict[str, HardwareProfile]:
    """Load hardware presets.

    If *yaml_path* is provided, loads custom profiles from a YAML file
    and merges them with the built-in presets (custom profiles override
    built-ins with the same key).

    Returns:
        Dictionary mapping profile keys to HardwareProfile instances.
    """
    profiles = dict(_PRESETS)

    if yaml_path is not None:
        path = pathlib.Path(yaml_path)
        if path.exists():
            with open(path) as f:
                custom = yaml.safe_load(f) or {}
            for key, data in custom.items():
                profiles[key] = HardwareProfile.from_dict(data)

    return profiles
