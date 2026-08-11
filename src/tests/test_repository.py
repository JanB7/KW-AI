"""Integration-boundary tests for retained run and artifact persistence."""

from pathlib import Path

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data_manip.models import AudioSample


def test_repository_persists_source_run_and_checkpoint() -> None:
    """The unified pipeline retains provenance without file-level cluster tables."""
    from database.models import Base
    from database.repository import TrainingRepository

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        repository = TrainingRepository(session)
        sample = AudioSample(Path("data/example.wav"), np.zeros((2, 4), np.float32), 48_000, 2, 5.0, "a" * 64)
        audio = repository.upsert_audio(sample, status="ingested")
        run = repository.start_run({"epochs": 1})
        artifact = repository.save_model_artifact(run, "artifacts/cvae.pt", {"test_windows": 9})
        repository.complete_run(run, artifact.checkpoint_path)

        assert audio.status == "ingested"
        assert run.status == "completed"
        assert run.model_artifacts == [artifact]
    engine.dispose()
