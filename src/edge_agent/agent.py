"""Lightweight edge deployment agent.

Manages model lifecycle on edge devices: loads optimized models,
runs inference, handles offline operation, syncs with Vertex AI
for model updates, and reports telemetry.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from edge_agent.hardware import HardwareProfile

logger = logging.getLogger(__name__)


class EdgeAgent:
    """An inference agent that runs on edge hardware.

    Handles:
    - Loading and running optimized models
    - Offline-first inference (works without internet)
    - Periodic sync with Vertex AI for model updates
    - Inference telemetry collection

    Args:
        model_path: Path to the optimized model file (e.g., .tflite).
        hardware: HardwareProfile describing the deployment target.
        sync_interval_minutes: How often to check for model updates.
            Set to 0 to disable sync.
        offline_mode: If True, continue inference when disconnected.
        telemetry_endpoint: Optional URL to send telemetry data.
        model_version: Human-readable version string for tracking.
    """

    def __init__(
        self,
        model_path: str | Path,
        hardware: HardwareProfile,
        sync_interval_minutes: int = 60,
        offline_mode: bool = True,
        telemetry_endpoint: Optional[str] = None,
        model_version: str = "v1",
    ) -> None:
        self.model_path = Path(model_path)
        self.hardware = hardware
        self.sync_interval_minutes = sync_interval_minutes
        self.offline_mode = offline_mode
        self.telemetry_endpoint = telemetry_endpoint
        self.model_version = model_version

        # State
        self._interpreter = None
        self._inference_count = 0
        self._total_latency_ms = 0.0
        self._last_sync: Optional[datetime] = None
        self._started_at = datetime.now(timezone.utc)
        self._is_online = True

        # Load model
        self._load_model()

    def _load_model(self) -> None:
        """Load the model into the inference runtime."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        suffix = self.model_path.suffix.lower()
        if suffix == ".tflite":
            self._load_tflite()
        else:
            raise ValueError(f"Unsupported model format: {suffix}")

        logger.info(
            "Model loaded: %s (version %s) on %s",
            self.model_path.name,
            self.model_version,
            self.hardware.name,
        )

    def _load_tflite(self) -> None:
        """Load a TFLite model."""
        try:
            import tensorflow as tf
        except ImportError:
            raise RuntimeError(
                "TensorFlow is required for TFLite inference. "
                "Install with: pip install tensorflow"
            )

        self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        self._interpreter.allocate_tensors()

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Run inference on the input data.

        Args:
            input_data: Input tensor matching the model's expected shape.

        Returns:
            Model output as a numpy array.

        Raises:
            RuntimeError: If the model is not loaded.
        """
        if self._interpreter is None:
            raise RuntimeError("Model not loaded. Call _load_model() first.")

        input_details = self._interpreter.get_input_details()
        output_details = self._interpreter.get_output_details()

        # Ensure input matches expected shape
        expected_shape = tuple(input_details[0]["shape"])
        if input_data.shape != expected_shape:
            raise ValueError(
                f"Input shape {input_data.shape} does not match "
                f"expected shape {expected_shape}"
            )

        start = time.perf_counter()
        self._interpreter.set_tensor(input_details[0]["index"], input_data)
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(output_details[0]["index"])
        elapsed_ms = (time.perf_counter() - start) * 1000

        self._inference_count += 1
        self._total_latency_ms += elapsed_ms

        return output.copy()

    def status(self) -> dict[str, Any]:
        """Return the current agent status.

        Returns:
            Dictionary with model version, inference stats,
            sync status, and hardware info.
        """
        avg_latency = (
            self._total_latency_ms / self._inference_count
            if self._inference_count > 0
            else 0.0
        )

        uptime_seconds = (datetime.now(timezone.utc) - self._started_at).total_seconds()

        return {
            "model_version": self.model_version,
            "model_path": str(self.model_path),
            "hardware": self.hardware.name,
            "inference_count": self._inference_count,
            "avg_latency_ms": round(avg_latency, 1),
            "uptime_seconds": round(uptime_seconds, 0),
            "last_sync": self._last_sync.isoformat() if self._last_sync else None,
            "is_online": self._is_online,
            "offline_mode": self.offline_mode,
            "sync_interval_minutes": self.sync_interval_minutes,
        }

    def status_summary(self) -> str:
        """Return a human-readable status string."""
        s = self.status()
        sync_ago = ""
        if s["last_sync"]:
            delta = datetime.now(timezone.utc) - self._last_sync
            sync_ago = f" (synced {int(delta.total_seconds() / 60)} min ago)"
        else:
            sync_ago = " (never synced)"

        connection = "online" if s["is_online"] else "offline"

        return (
            f"Model version: {s['model_version']}{sync_ago}\n"
            f"Inference count: {s['inference_count']:,}\n"
            f"Avg latency: {s['avg_latency_ms']:.1f} ms\n"
            f"Connection: {connection}"
        )

    def check_for_updates(self, vertex_source=None) -> bool:
        """Check Vertex AI for a newer model version.

        Args:
            vertex_source: A VertexAISource to check for updates.
                If None, skips the check.

        Returns:
            True if a new model version is available.
        """
        if vertex_source is None:
            logger.debug("No Vertex AI source configured; skipping update check.")
            return False

        try:
            metadata = vertex_source.get_metadata()
            remote_version = metadata.get("version_id")
            self._last_sync = datetime.now(timezone.utc)
            self._is_online = True

            if remote_version and remote_version != self.model_version:
                logger.info(
                    "New model version available: %s (current: %s)",
                    remote_version,
                    self.model_version,
                )
                return True

            logger.debug("Model is up to date (version %s).", self.model_version)
            return False

        except Exception as e:
            logger.warning("Update check failed: %s", e)
            self._is_online = False
            if self.offline_mode:
                logger.info("Continuing in offline mode.")
            return False

    def get_telemetry(self) -> dict[str, Any]:
        """Collect telemetry data for reporting.

        Returns:
            Dictionary with inference metrics suitable for
            sending to a monitoring endpoint.
        """
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "device": self.hardware.name,
            "model_version": self.model_version,
            "inference_count": self._inference_count,
            "avg_latency_ms": round(
                self._total_latency_ms / max(self._inference_count, 1), 1
            ),
            "is_online": self._is_online,
            "uptime_seconds": round(
                (datetime.now(timezone.utc) - self._started_at).total_seconds(), 0
            ),
        }
