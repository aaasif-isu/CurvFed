"""Single unified CLI entry point for CurvFed experiments.

Usage:
    ./curvfed/bin/python run.py
    ./curvfed/bin/python run.py --config config.yaml --dry-run
"""

import argparse

from src.training import execute_config_file


def main() -> None:
    parser = argparse.ArgumentParser(description="CurvFed Unified Experiment Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML experiment configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, expand sweeps, and preview skip/resume/run plan without executing training.",
    )
    args = parser.parse_args()
    execute_config_file(config_path=args.config, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()

