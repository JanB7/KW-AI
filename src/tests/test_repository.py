"""Integration-boundary tests for training metadata persistence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data_manip.models import AudioSample


@pytest.fixture
def session() -> Session:
    """Provide a disposable database without requiring PostgreSQL in tests."""
    from database.models import Base

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as database_session:
        yield database_session
    engine.dispose()


@pytest.fixture
def sample() -> AudioSample:
    return AudioSample(
        path=Path("data/example.wav"),
        samples=np.zeros((2, 4), dtype=np.float32),
        sample_rate=8_000,
        channels=2,
        duration_seconds=0.0005,
        sha256="a" * 64,
    )


def test_upsert_audio_is_idempotent(session: Session, sample: AudioSample) -> None:
    """A re-ingested source updates one metadata record rather than duplicating it."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)

    first = repository.upsert_audio(sample, status="ingested")
    second = repository.upsert_audio(
        replace(sample, duration_seconds=0.001), status="ingested"
    )

    assert first.id == second.id
    assert session.query(type(first)).count() == 1
    assert second.duration_seconds == 0.001


def test_identical_content_at_distinct_paths_has_distinct_records_and_assignments(
    session: Session, sample: AudioSample
) -> None:
    """Path is part of source identity, even when two WAV byte streams match."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    first = repository.upsert_audio(sample, status="ingested")
    second = repository.upsert_audio(
        replace(sample, path=Path("data/copy.wav")), status="ingested"
    )
    run = repository.start_run({"latent_dim": 2})
    repository.save_assignments(run, {first.id: 0, second.id: 1})

    assert first.id != second.id
    assert session.query(type(first)).count() == 2
    assert {(item.audio_file_id, item.cluster_id) for item in run.cluster_assignments} == {
        (first.id, 0),
        (second.id, 1),
    }


def test_assignments_are_attached_to_a_run(
    session: Session, sample: AudioSample
) -> None:
    """A cluster result belongs to both its training run and source audio record."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    audio = repository.upsert_audio(sample, status="ingested")
    run = repository.start_run({"latent_dim": 2})

    repository.save_assignments(run, {audio.id: 0})

    assert run.cluster_assignments[0].cluster_id == 0
    assert run.cluster_assignments[0].audio_file_id == audio.id


def test_session_factory_requires_postgresql_url() -> None:
    """Production construction cannot silently use a disposable SQLite database."""
    from database.session import create_session_factory

    with pytest.raises(ValueError, match="PostgreSQL"):
        create_session_factory("sqlite+pysqlite:///:memory:")


def test_save_model_artifact_attaches_checkpoint_to_run(session: Session) -> None:
    """A checkpoint and its descriptive metadata are retained on its run."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    run = repository.start_run({"latent_dim": 2})

    artifact = repository.save_model_artifact(
        run, "artifacts/vae.pt", {"epoch": 5, "loss": 0.25}
    )

    assert artifact.training_run_id == run.id
    assert artifact.checkpoint_path == "artifacts/vae.pt"
    assert artifact.metadata_json == {"epoch": 5, "loss": 0.25}
    assert run.model_artifacts == [artifact]


def test_complete_run_marks_status_and_artifact_path(session: Session) -> None:
    """A successful training run records completion and its primary output path."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    run = repository.start_run({"latent_dim": 2})

    repository.complete_run(run, "artifacts/vae.pt")

    assert run.status == "completed"
    assert run.artifact_path == "artifacts/vae.pt"
    assert run.completed_at is not None


def test_fail_run_records_error(session: Session) -> None:
    """A failed training run remains queryable with its error message."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    run = repository.start_run({"latent_dim": 2})

    repository.fail_run(run, "CUDA unavailable")

    assert run.status == "failed"
    assert run.error == "CUDA unavailable"
    assert run.completed_at is not None


def test_save_assignments_updates_existing_cluster_label(
    session: Session, sample: AudioSample
) -> None:
    """Saving a rerun label replaces the prior label instead of adding a duplicate."""
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    audio = repository.upsert_audio(sample, status="ingested")
    run = repository.start_run({"latent_dim": 2})
    repository.save_assignments(run, {audio.id: 0})

    repository.save_assignments(run, {audio.id: 1})

    assert len(run.cluster_assignments) == 1
    assert run.cluster_assignments[0].cluster_id == 1


def test_record_ingestion_failure_persists_path_and_error(
    session: Session, tmp_path: Path
) -> None:
    """Malformed WAVs remain traceable without fabricated decoded audio arrays."""
    from database.repository import TrainingRepository

    path = tmp_path / "bad.wav"
    path.write_bytes(b"not a WAV")

    audio = TrainingRepository(session).record_ingestion_failure(
        path, "only stereo WAV files are supported"
    )

    assert audio.path == str(path)
    assert audio.status == "failed"
    assert audio.error == "only stereo WAV files are supported"
    assert audio.sample_rate == 0
    assert audio.channels == 0
    assert audio.duration_seconds == 0
