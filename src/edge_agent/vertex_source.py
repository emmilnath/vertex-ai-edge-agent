"""Vertex AI Model Registry integration.

Handles pulling models from the Vertex AI Model Registry for
optimization and edge deployment.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class VertexAISource:
    """A reference to a model in the Vertex AI Model Registry.

    Attributes:
        project: Google Cloud project ID.
        location: GCP region (e.g., "europe-west3", "us-central1").
        model_id: The Vertex AI model resource name or ID.
        version: Optional model version. Defaults to the latest version.
    """

    def __init__(
        self,
        project: str,
        location: str,
        model_id: str,
        version: Optional[str] = None,
    ) -> None:
        self.project = project
        self.location = location
        self.model_id = model_id
        self.version = version
        self._local_path: Optional[Path] = None

    @property
    def resource_name(self) -> str:
        """Full Vertex AI resource name."""
        base = f"projects/{self.project}/locations/{self.location}/models/{self.model_id}"
        if self.version:
            base += f"@{self.version}"
        return base

    def download(self, destination: Optional[str] = None) -> Path:
        """Download the model artifacts from Vertex AI.

        Args:
            destination: Local directory to download to. If None, uses
                a temporary directory.

        Returns:
            Path to the downloaded model artifacts directory.

        Raises:
            RuntimeError: If the Google Cloud SDK is not available or
                the model cannot be found.
        """
        if self._local_path and self._local_path.exists():
            logger.info("Using cached model at %s", self._local_path)
            return self._local_path

        try:
            from google.cloud import aiplatform
        except ImportError:
            raise RuntimeError(
                "google-cloud-aiplatform is required. "
                "Install it with: pip install google-cloud-aiplatform"
            )

        aiplatform.init(project=self.project, location=self.location)

        logger.info("Fetching model %s from Vertex AI...", self.resource_name)
        model = aiplatform.Model(self.resource_name)

        if destination is None:
            destination = tempfile.mkdtemp(prefix="vertex_model_")

        dest_path = Path(destination)
        dest_path.mkdir(parents=True, exist_ok=True)

        # Export model artifacts
        logger.info("Downloading model artifacts to %s", dest_path)
        model.export_model(
            export_format_id="tf-saved-model",
            artifact_destination=str(dest_path),
        )

        self._local_path = dest_path
        logger.info("Model downloaded successfully to %s", dest_path)
        return dest_path

    def get_metadata(self) -> dict:
        """Fetch model metadata from Vertex AI.

        Returns:
            Dictionary with model metadata including framework,
            input/output specs, and labels.
        """
        try:
            from google.cloud import aiplatform
        except ImportError:
            raise RuntimeError(
                "google-cloud-aiplatform is required. "
                "Install it with: pip install google-cloud-aiplatform"
            )

        aiplatform.init(project=self.project, location=self.location)
        model = aiplatform.Model(self.resource_name)

        return {
            "display_name": model.display_name,
            "resource_name": model.resource_name,
            "create_time": str(model.create_time),
            "update_time": str(model.update_time),
            "labels": dict(model.labels) if model.labels else {},
            "description": model.description or "",
            "version_id": model.version_id if hasattr(model, "version_id") else None,
        }

    def __repr__(self) -> str:
        return f"VertexAISource(project={self.project!r}, model_id={self.model_id!r})"


class LocalSource:
    """A reference to a locally stored model.

    Use this when you already have model artifacts on disk
    (e.g., a SavedModel directory or .h5 file).
    """

    def __init__(self, path: str, framework: str = "tensorflow") -> None:
        """
        Args:
            path: Path to the model artifacts (directory or file).
            framework: Model framework ("tensorflow", "pytorch", "onnx").
        """
        self.path = Path(path)
        self.framework = framework.lower()

        if not self.path.exists():
            raise FileNotFoundError(f"Model path does not exist: {self.path}")

    def download(self, destination: Optional[str] = None) -> Path:
        """Returns the local path (no download needed)."""
        return self.path

    def get_metadata(self) -> dict:
        """Return basic metadata from the local model."""
        size_bytes = sum(
            f.stat().st_size for f in self.path.rglob("*") if f.is_file()
        ) if self.path.is_dir() else self.path.stat().st_size

        return {
            "path": str(self.path),
            "framework": self.framework,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "is_directory": self.path.is_dir(),
        }

    def __repr__(self) -> str:
        return f"LocalSource(path={self.path!r}, framework={self.framework!r})"
