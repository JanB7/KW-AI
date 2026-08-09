"""Tests for per-file conditioning metadata used by the cVAE."""

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data_manip.models import AudioSample


@pytest.fixture
def session() -> Session:
    from database.models import Base

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as database_session:
        yield database_session
    engine.dispose()


@pytest.fixture
def audio_file(session: Session):
    from database.repository import TrainingRepository

    sample = AudioSample(
        path=Path("data/example.wav"),
        samples=np.zeros((2, 4), dtype=np.float32),
        sample_rate=8_000,
        channels=2,
        duration_seconds=0.0005,
        sha256="a" * 64,
    )
    return TrainingRepository(session).upsert_audio(sample, status="ingested")


def test_condition_metadata_preserves_order_and_is_retrievable(
    session: Session, audio_file
) -> None:
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    saved = repository.upsert_condition_metadata(audio_file, [3, 1.5, -2], "defect")

    loaded = repository.get_condition_metadata(audio_file)

    assert loaded is saved
    assert loaded.condition_values == [3.0, 1.5, -2.0]
    assert loaded.defect_type == "defect"
    assert loaded.audio_file_id == audio_file.id


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")], ["x"]])
def test_condition_metadata_rejects_empty_or_non_finite_values(
    session: Session, audio_file, values: list[object]
) -> None:
    from database.repository import TrainingRepository

    with pytest.raises(ValueError, match="condition"):
        TrainingRepository(session).upsert_condition_metadata(audio_file, values, "normal")


@pytest.mark.parametrize("defect_type", ["", "   "])
def test_condition_metadata_rejects_blank_defect_type(
    session: Session, audio_file, defect_type: str
) -> None:
    from database.repository import TrainingRepository

    with pytest.raises(ValueError, match="defect"):
        TrainingRepository(session).upsert_condition_metadata(audio_file, [1.0], defect_type)


def test_condition_metadata_upserts_by_audio_file_identity(
    session: Session, audio_file
) -> None:
    from database.models import ConditionMetadata
    from database.repository import TrainingRepository

    repository = TrainingRepository(session)
    first = repository.upsert_condition_metadata(audio_file, [1.0], "normal")
    second = repository.upsert_condition_metadata(audio_file, [2.0, 3.0], "wear")

    assert first.id == second.id
    assert session.query(ConditionMetadata).count() == 1
    assert second.condition_values == [2.0, 3.0]
    assert second.defect_type == "wear"


def test_condition_metadata_does_not_store_raw_audio(
    session: Session, audio_file
) -> None:
    from database.models import ConditionMetadata
    from database.repository import TrainingRepository

    metadata = TrainingRepository(session).upsert_condition_metadata(
        audio_file, [1.0, 2.0], "normal"
    )

    assert "samples" not in ConditionMetadata.__table__.columns
    assert not hasattr(metadata, "samples")
