"""One physics-context generation and unsupervised CVAE training pipeline."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Sequence, TypeVar

import torch
from sqlalchemy.engine import make_url

from data_manip import AudioPreprocessor, WavReader
from database.repository import TrainingRepository
from database.session import create_session_factory, initialize_schema
from nn.unified_trainer import UnifiedSource, UnifiedTrainer, UnifiedTrainerConfig
from physics import PhysicsConfig, PhysicsContextGenerator, load_field_notes, load_modal_bands


FIVE_SECONDS_48KHZ = 5 * 48_000
Source = TypeVar("Source")


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """All inputs required for one reproducible physics CVAE run."""

    database_url: str
    input_dir: Path = Path("data")
    field_notes_csv: Path = Path("field_notes.csv")
    modes_csv: Path = Path("modes.csv")
    physics_config: Path = Path("physics.json")
    output_dir: Path = Path("artifacts")
    epochs: int = 10
    latent_dim: int = 16
    hidden_channels: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("input_dir", "field_notes_csv", "modes_csv", "physics_config", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        if not self.database_url:
            raise ValueError("DATABASE_URL or --database-url is required")
        try:
            if make_url(self.database_url).get_backend_name() != "postgresql":
                raise ValueError
        except Exception as error:
            raise ValueError("database URL must use PostgreSQL") from error
        if min(self.epochs, self.latent_dim, self.hidden_channels) < 1:
            raise ValueError("training dimensions must be positive")

    def as_record(self) -> dict[str, object]:
        record = asdict(self)
        record.pop("database_url")
        return {name: str(value) if isinstance(value, Path) else value for name, value in record.items()}


def split_sources(sources: Sequence[Source], *, seed: int) -> tuple[list[Source], list[Source]]:
    """Create the mandated file-level 80/20 split without window leakage."""
    if len(sources) < 3:
        raise ValueError("at least three complete files are required for an 80/20 split")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(sources), generator=generator).tolist()
    test_count = max(1, round(len(sources) * 0.2))
    test_indices = set(order[:test_count])
    return (
        [source for index, source in enumerate(sources) if index not in test_indices],
        [source for index, source in enumerate(sources) if index in test_indices],
    )


def run_pipeline(config: PipelineConfig) -> int:
    """Generate persisted context, fit the CVAE, then attach downstream stages."""
    try:
        session_factory = create_session_factory(config.database_url)
        initialize_schema(session_factory.kw["bind"])
        physics = _load_physics_config(config.physics_config)
        field_notes = load_field_notes(config.field_notes_csv)
    except Exception as error:
        print(f"Pipeline setup failed: {error}", file=sys.stderr)
        return 1

    with session_factory() as session:
        repository = TrainingRepository(session)
        run = None
        try:
            run = repository.start_run(config.as_record())
            reader = WavReader(AudioPreprocessor(FIVE_SECONDS_48KHZ))
            generator = PhysicsContextGenerator(physics)
            sources: list[UnifiedSource] = []
            for path in reader.discover(config.input_dir):
                try:
                    sample = reader.read(path)
                    audio_file = repository.upsert_audio(sample, status="ingested")
                    waveform = torch.from_numpy(WavReader.read_full_48khz(path))
                    if waveform.shape != (2, FIVE_SECONDS_48KHZ):
                        raise ValueError("each source must be a complete five-second 48 kHz stereo acquisition")
                    metadata = field_notes[path.stem]
                    context = generator.generate(waveform, metadata, load_modal_bands(config.modes_csv, metadata))
                    repository.upsert_physics_context(audio_file, context)
                    sources.append(UnifiedSource(str(audio_file.id), waveform, context))
                except Exception as error:
                    repository.record_ingestion_failure(path, str(error))
            training, test = split_sources(sources, seed=config.seed)
            checkpoint = config.output_dir / f"cvae-{run.id}.pt"
            result = UnifiedTrainer(
                UnifiedTrainerConfig(
                    epochs=config.epochs, latent_dim=config.latent_dim,
                    hidden_channels=config.hidden_channels, max_modes=physics.max_modes,
                    checkpoint_path=checkpoint, log_dir=config.output_dir / "tensorboard" / str(run.id),
                    seed=config.seed,
                )
            ).fit(training, test)
            repository.save_model_artifact(
                run, str(result.checkpoint_path),
                {"train_windows": result.train_windows, "test_windows": result.test_windows,
                 "test_anomaly_mean": result.test_anomaly_mean,
                 "classifier_test_agreement": result.classifier_test_agreement},
            )
            repository.complete_run(run, str(result.checkpoint_path))
            return 0
        except Exception as error:
            session.rollback()
            if run is not None:
                repository.fail_run(run, str(error))
            print(f"Pipeline failed: {error}", file=sys.stderr)
            return 1


def _load_physics_config(path: Path) -> PhysicsConfig:
    values = json.loads(path.read_text(encoding="utf-8"))
    required = {"min_wave_velocity", "max_wave_velocity", "gcc_tolerance_seconds"}
    if not required <= values.keys():
        raise ValueError("physics config requires calibrated velocity bounds and GCC tolerance")
    return PhysicsConfig(**values)
