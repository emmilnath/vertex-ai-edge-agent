# Contributing to Vertex AI Edge Agent Toolkit

Thank you for your interest in contributing! This project bridges cloud AI and edge hardware, and contributions from both communities are welcome.

## How to Contribute

### Reporting Issues

- Use GitHub Issues for bug reports and feature requests.
- Include your Python version, OS, and hardware (if relevant).
- For bugs, include a minimal reproduction if possible.

### Pull Requests

1. Fork the repository and create your branch from `main`.
2. Install dev dependencies: `pip install -e ".[dev]"`
3. Write tests for any new functionality.
4. Run tests: `pytest`
5. Run linting: `ruff check src/ tests/`
6. Submit your PR with a clear description.

### Areas Where Help Is Especially Welcome

- **New hardware profiles** — Tested profiles for devices you use.
- **ONNX export pipeline** — Implementing `optimizer._convert_onnx()`.
- **TensorRT optimization** — Implementing `optimizer._convert_tensorrt()`.
- **Edge TPU compilation** — Google Coral support.
- **Real-world benchmarks** — Results from actual edge hardware.
- **Documentation** — Tutorials, how-to guides, architecture docs.

### Code Style

- Python 3.9+ compatible.
- Type hints on all public functions.
- Docstrings (Google style) on all public classes and methods.
- 100-character line length.
- Ruff for linting.

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.
