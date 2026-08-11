"""Command-line entry point for the unified physics CVAE."""

import argparse
import multiprocessing
import os
from pathlib import Path
from typing import Sequence

from pipeline import PipelineConfig, run_pipeline


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _run_pipeline_process(config: PipelineConfig) -> None:
    raise SystemExit(run_pipeline(config))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="generate physics context and train the CVAE")
    train.add_argument("--input-dir", type=Path, default=Path("data"))
    train.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    train.add_argument("--field-notes-csv", type=Path, required=True)
    train.add_argument("--modes-csv", type=Path, required=True)
    train.add_argument("--physics-config", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--epochs", type=_positive_int, default=10)
    train.add_argument("--latent-dim", type=_positive_int, default=16)
    train.add_argument("--hidden-channels", type=_positive_int, default=32)
    train.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if not arguments.input_dir.is_dir():
        parser.error(f"input directory does not exist: {arguments.input_dir}")
    if arguments.output_dir.exists() and not arguments.output_dir.is_dir():
        parser.error(f"output path is not a directory: {arguments.output_dir}")
    try:
        config = PipelineConfig(
            database_url=arguments.database_url, input_dir=arguments.input_dir,
            field_notes_csv=arguments.field_notes_csv, modes_csv=arguments.modes_csv,
            physics_config=arguments.physics_config, output_dir=arguments.output_dir,
            epochs=arguments.epochs, latent_dim=arguments.latent_dim,
            hidden_channels=arguments.hidden_channels, seed=arguments.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    process = multiprocessing.Process(target=_run_pipeline_process, args=(config,))
    process.start()
    process.join()
    return process.exitcode if process.exitcode is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
