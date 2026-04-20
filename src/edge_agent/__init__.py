"""Vertex AI Edge Agent Toolkit.

Build, optimize, and deploy hardware-aware AI agents from
Google Cloud Vertex AI to resource-constrained edge devices.
"""

__version__ = "0.1.0"

from edge_agent.hardware import HardwareProfile, load_presets
from edge_agent.optimizer import EdgeOptimizer, OptimizationResult
from edge_agent.benchmarker import Benchmarker, BenchmarkReport
from edge_agent.agent import EdgeAgent
from edge_agent.vertex_source import VertexAISource

__all__ = [
    "HardwareProfile",
    "load_presets",
    "EdgeOptimizer",
    "OptimizationResult",
    "Benchmarker",
    "BenchmarkReport",
    "EdgeAgent",
    "VertexAISource",
]
