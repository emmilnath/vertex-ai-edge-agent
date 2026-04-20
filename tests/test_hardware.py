"""Tests for hardware profiling module."""

import pytest
from edge_agent.hardware import (
    HardwareProfile,
    RASPBERRY_PI_4,
    JETSON_NANO,
    CORAL_DEV_BOARD,
    ESP32_S3,
    load_presets,
)


class TestHardwareProfile:
    """Tests for HardwareProfile dataclass."""

    def test_create_basic_profile(self):
        profile = HardwareProfile(
            name="Test Device",
            memory_mb=2048,
            compute_tflops=0.1,
            power_budget_watts=5,
            supported_formats=["tflite"],
        )
        assert profile.name == "Test Device"
        assert profile.memory_mb == 2048
        assert profile.max_model_size_mb == 512.0  # 25% of 2048

    def test_max_model_size_default(self):
        profile = HardwareProfile(
            name="Test",
            memory_mb=4096,
            compute_tflops=0.1,
            power_budget_watts=5,
            supported_formats=["tflite"],
        )
        assert profile.max_model_size_mb == 1024.0

    def test_max_model_size_override(self):
        profile = HardwareProfile(
            name="Test",
            memory_mb=4096,
            compute_tflops=0.1,
            power_budget_watts=5,
            supported_formats=["tflite"],
            max_model_size_mb=200,
        )
        assert profile.max_model_size_mb == 200

    def test_format_normalization(self):
        profile = HardwareProfile(
            name="Test",
            memory_mb=1024,
            compute_tflops=0.1,
            power_budget_watts=5,
            supported_formats=["TFLite", " ONNX ", "TensorRT"],
        )
        assert profile.supported_formats == ["tflite", "onnx", "tensorrt"]

    def test_is_microcontroller(self):
        assert ESP32_S3.is_microcontroller is True
        assert RASPBERRY_PI_4.is_microcontroller is False

    def test_best_format_gpu(self):
        assert JETSON_NANO.best_format == "tensorrt"

    def test_best_format_npu(self):
        assert CORAL_DEV_BOARD.best_format == "edgetpu"

    def test_best_format_cpu_only(self):
        assert RASPBERRY_PI_4.best_format == "tflite"

    def test_best_format_microcontroller(self):
        assert ESP32_S3.best_format == "tflite_micro"

    def test_fits_model(self):
        assert RASPBERRY_PI_4.fits_model(500) is True
        assert RASPBERRY_PI_4.fits_model(2000) is False

    def test_summary(self):
        summary = JETSON_NANO.summary()
        assert "NVIDIA Jetson Nano" in summary
        assert "GPU" in summary
        assert "tensorrt" in summary

    def test_to_dict_roundtrip(self):
        original = RASPBERRY_PI_4
        data = original.to_dict()
        restored = HardwareProfile.from_dict(data)
        assert restored.name == original.name
        assert restored.memory_mb == original.memory_mb
        assert restored.supported_formats == original.supported_formats


class TestLoadPresets:
    """Tests for loading preset hardware profiles."""

    def test_load_builtin_presets(self):
        presets = load_presets()
        assert "raspberry_pi_4" in presets
        assert "jetson_nano" in presets
        assert "coral_dev_board" in presets
        assert "esp32_s3" in presets
        assert len(presets) >= 8

    def test_preset_types(self):
        presets = load_presets()
        for key, profile in presets.items():
            assert isinstance(profile, HardwareProfile), f"{key} is not a HardwareProfile"

    def test_load_nonexistent_yaml(self):
        # Should return built-in presets without error
        presets = load_presets("/nonexistent/path.yaml")
        assert len(presets) >= 8
