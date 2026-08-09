"""Command-line entry point for the audio training framework."""

import argparse
import multiprocessing
import os
from pathlib import Path
from typing import Sequence

from pipeline import CVAEPipelineConfig, PipelineConfig, run_cvae_pipeline, run_pipeline


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _run_pipeline_process(config: PipelineConfig) -> None:
    """Translate the worker return value into a child-process exit status."""
    raise SystemExit(run_pipeline(config))


def _run_cvae_pipeline_process(config: CVAEPipelineConfig) -> None:
    raise SystemExit(run_cvae_pipeline(config))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="ingest WAVs, train, and cluster")
    train.add_argument("--input-dir", type=Path, default=Path("data"))
    train.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--epochs", type=_positive_int, default=10)
    train.add_argument("--batch-size", type=_positive_int, default=32)
    train.add_argument("--latent-dim", type=_positive_int, default=8)
    train.add_argument("--clusters", type=_positive_int, default=4)
    train.add_argument(
        "--frames", "--frame-count", dest="frames", type=_positive_int, default=44_100
    )
    cvae = commands.add_parser("cvae-tune", help="tune the metadata-conditioned cVAE")
    cvae.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    cvae.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    cvae.add_argument("--study-name", default="cvae-defect-detection")
    cvae.add_argument("--trials", type=_positive_int, default=30)
    cvae.add_argument("--epochs", type=_positive_int, default=10)
    cvae.add_argument("--batch-size", type=_positive_int, default=16)
    cvae.add_argument(
        "--condition-names", required=True,
        help="comma-separated names matching stored condition values; include tof_seconds",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate CLI input, run one child process, and return its exit code."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "cvae-tune":
        try:
            config = CVAEPipelineConfig(
                database_url=arguments.database_url,
                output_dir=arguments.output_dir,
                condition_names=tuple(name.strip() for name in arguments.condition_names.split(",") if name.strip()),
                study_name=arguments.study_name,
                trials=arguments.trials,
                epochs=arguments.epochs,
                batch_size=arguments.batch_size,
            )
        except ValueError as error:
            parser.error(str(error))
        process = multiprocessing.Process(target=_run_cvae_pipeline_process, args=(config,))
        process.start()
        process.join()
        return process.exitcode if process.exitcode is not None else 1
    if not arguments.input_dir.is_dir():
        parser.error(f"input directory does not exist: {arguments.input_dir}")
    if arguments.output_dir.exists() and not arguments.output_dir.is_dir():
        parser.error(f"output path is not a directory: {arguments.output_dir}")
    try:
        config = PipelineConfig(
            database_url=arguments.database_url,
            input_dir=arguments.input_dir,
            output_dir=arguments.output_dir,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            latent_dim=arguments.latent_dim,
            clusters=arguments.clusters,
            frames=arguments.frames,
        )
    except ValueError as error:
        parser.error(str(error))

    process = multiprocessing.Process(target=_run_pipeline_process, args=(config,))
    process.start()
    process.join()
    return process.exitcode if process.exitcode is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
