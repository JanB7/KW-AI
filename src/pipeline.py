"""Ordered WAV ingestion, VAE training, and latent clustering worker."""

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
from sqlalchemy.engine import make_url

from data_manip import AudioPreprocessor, WavReader
from data_manip.conditioned_windows import ConditionedSource
from database.repository import TrainingRepository
from database.session import create_session_factory, initialize_schema
from ml import ClusterTrainer
from nn import TrainerConfig, VAETrainer
from nn.cvae_trainer import CVAEObjective, CVAETrainerConfig, run_hyperparameter_study


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Serializable configuration passed from the CLI to its worker process."""

    database_url: str
    input_dir: Path = Path("data")
    output_dir: Path = Path("artifacts")
    epochs: int = 10
    batch_size: int = 32
    latent_dim: int = 8
    clusters: int = 4
    frames: int = 44_100
    hidden_dim: int = 128

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_dir", Path(self.input_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if not self.database_url:
            raise ValueError("DATABASE_URL or --database-url is required")
        try:
            backend = make_url(self.database_url).get_backend_name()
        except Exception as error:
            raise ValueError("database URL is invalid") from error
        if backend != "postgresql":
            raise ValueError("database URL must use PostgreSQL")
        if min(
            self.epochs,
            self.batch_size,
            self.latent_dim,
            self.clusters,
            self.frames,
            self.hidden_dim,
        ) < 1:
            raise ValueError("training values must be positive")

    def as_record(self) -> dict[str, object]:
        """Return a JSON-compatible snapshot for the TrainingRun record."""
        record = asdict(self)
        record.pop("database_url")
        record["input_dir"] = str(self.input_dir)
        record["output_dir"] = str(self.output_dir)
        return record


def run_pipeline(config: PipelineConfig) -> int:
    """Run every training stage sequentially inside the CLI child process."""
    try:
        session_factory = create_session_factory(config.database_url)
        initialize_schema(session_factory.kw["bind"])
    except Exception as error:
        print(f"Pipeline setup failed: {error}", file=sys.stderr)
        return 1

    with session_factory() as session:
        repository = TrainingRepository(session)
        run = None
        try:
            run = repository.start_run(config.as_record())
            reader = WavReader(AudioPreprocessor(config.frames))
            samples = []
            audio_ids: list[int] = []
            for path in reader.discover(config.input_dir):
                try:
                    sample = reader.read(path)
                except Exception as error:
                    repository.record_ingestion_failure(path, str(error))
                    continue
                audio = repository.upsert_audio(sample, status="ingested")
                samples.append(sample.samples)
                audio_ids.append(audio.id)

            if not samples:
                raise ValueError("no valid stereo PCM16 WAV files were found")
            if len(samples) < config.clusters:
                raise ValueError(
                    "valid audio samples must be at least the requested cluster count"
                )

            batch = np.stack(samples).astype(np.float32, copy=False)
            checkpoint_path = config.output_dir / f"vae-{run.id}.pt"
            trainer = VAETrainer(
                TrainerConfig(
                    latent_dim=config.latent_dim,
                    hidden_dim=config.hidden_dim,
                    epochs=config.epochs,
                    batch_size=config.batch_size,
                    checkpoint_path=checkpoint_path,
                )
            )
            result = trainer.train(batch)
            repository.save_model_artifact(
                run,
                str(result.checkpoint_path),
                {
                    "epochs": result.epochs,
                    "final_loss": result.final_loss,
                    "device": result.device,
                },
            )
            embeddings = trainer.extract_embeddings(batch)
            labels = ClusterTrainer(config.clusters).fit_predict(embeddings)
            repository.save_assignments(
                run,
                {
                    audio_file_id: int(cluster_id)
                    for audio_file_id, cluster_id in zip(audio_ids, labels, strict=True)
                },
            )
            repository.complete_run(run, str(result.checkpoint_path))
            return 0
        except Exception as error:
            session.rollback()
            if run is not None:
                repository.fail_run(run, str(error))
            print(f"Pipeline failed: {error}", file=sys.stderr)
            return 1


@dataclass(frozen=True, slots=True)
class CVAEPipelineConfig:
    """Serializable cVAE study configuration passed to the CLI child process."""

    database_url: str
    output_dir: Path = Path("artifacts")
    condition_names: tuple[str, ...] = ()
    study_name: str = "cvae-defect-detection"
    trials: int = 30
    epochs: int = 10
    batch_size: int = 16

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if not self.database_url or make_url(self.database_url).get_backend_name() != "postgresql":
            raise ValueError("database URL must use PostgreSQL")
        if self.trials < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("trials, epochs, and batch size must be positive")
        if not self.condition_names or len(set(self.condition_names)) != len(self.condition_names):
            raise ValueError("condition names must be nonempty and unique")
        if "tof_seconds" not in self.condition_names:
            raise ValueError("condition names must include tof_seconds")

    def as_record(self) -> dict[str, object]:
        return {
            "output_dir": str(self.output_dir),
            "condition_names": list(self.condition_names),
            "study_name": self.study_name,
            "trials": self.trials,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
        }


def load_conditioned_sources(
    rows: list[tuple[object, object]], condition_names: tuple[str, ...]
) -> list[ConditionedSource]:
    """Decode persisted labelled rows into full 48 kHz sources for the cVAE."""
    sources: list[ConditionedSource] = []
    for audio_file, metadata in rows:
        values = getattr(metadata, "condition_values")
        if len(values) != len(condition_names):
            raise ValueError(f"condition length does not match names for {audio_file.path}")
        sources.append(
            ConditionedSource(
                source_id=str(audio_file.id),
                audio=WavReader.read_full_48khz(Path(audio_file.path)),
                condition=dict(zip(condition_names, values, strict=True)),
                label=metadata.defect_type,
            )
        )
    return sources


def run_cvae_pipeline(config: CVAEPipelineConfig) -> int:
    """Run the metadata-conditioned study from persisted PostgreSQL rows."""
    try:
        session_factory = create_session_factory(config.database_url)
        initialize_schema(session_factory.kw["bind"])
    except Exception as error:
        print(f"cVAE setup failed: {error}", file=sys.stderr)
        return 1

    with session_factory() as session:
        repository = TrainingRepository(session)
        run = None
        try:
            run = repository.start_run(config.as_record())
            sources = load_conditioned_sources(
                repository.conditioned_audio_files(), config.condition_names
            )
            if not sources:
                raise ValueError("no ingested audio files have condition metadata")
            objective = CVAEObjective(
                sources=sources,
                base_config=CVAETrainerConfig(
                    epochs=config.epochs,
                    batch_size=config.batch_size,
                    checkpoint_path=config.output_dir / "unused.pt",
                ),
                output_directory=config.output_dir,
            )
            study = run_hyperparameter_study(
                objective, study_name=config.study_name, storage=config.database_url,
                n_trials=config.trials,
            )
            artifact_path = study.best_trial.user_attrs["checkpoint_path"]
            repository.save_model_artifact(
                run, artifact_path,
                {"macro_file_f1": study.best_value, "trial": study.best_trial.number, "params": study.best_trial.params},
            )
            repository.complete_run(run, artifact_path)
            return 0
        except Exception as error:
            session.rollback()
            if run is not None:
                repository.fail_run(run, str(error))
            print(f"cVAE pipeline failed: {error}", file=sys.stderr)
            return 1
