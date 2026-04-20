"""Example: Optimize a Vertex AI model for Raspberry Pi 4.

This example demonstrates the full workflow:
1. Define the target hardware constraints
2. Pull a model from Vertex AI
3. Optimize for the Raspberry Pi
4. Review the optimization results

Usage:
    python examples/optimize_for_raspberry_pi.py \
        --project my-gcp-project \
        --model my-model-id \
        --region europe-west3
"""

import argparse
import logging

from edge_agent import (
    EdgeOptimizer,
    HardwareProfile,
    VertexAISource,
    load_presets,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Optimize a model for Raspberry Pi 4")
    parser.add_argument("--project", required=True, help="GCP project ID")
    parser.add_argument("--model", required=True, help="Vertex AI model ID")
    parser.add_argument("--region", default="europe-west3", help="GCP region")
    parser.add_argument("--strategy", default="balanced", choices=["latency", "size", "balanced"])
    parser.add_argument("--output-dir", default="./optimized_models")
    args = parser.parse_args()

    # Load the Raspberry Pi 4 preset
    presets = load_presets()
    target = presets["raspberry_pi_4"]
    print(f"\nTarget hardware:\n{target.summary()}\n")

    # Connect to Vertex AI
    source = VertexAISource(
        project=args.project,
        location=args.region,
        model_id=args.model,
    )

    # Optimize
    optimizer = EdgeOptimizer(
        source=source,
        target_hardware=target,
        optimization_strategy=args.strategy,
        output_dir=args.output_dir,
    )

    result = optimizer.optimize()
    print(f"\n{result.summary()}")

    if result.fits_hardware:
        print(f"\nOptimized model saved to: {result.output_path}")
        print("Ready for deployment to Raspberry Pi 4.")
    else:
        print("\nWARNING: Optimized model does not fit hardware constraints.")
        print("Try using --strategy size for more aggressive optimization.")


if __name__ == "__main__":
    main()
