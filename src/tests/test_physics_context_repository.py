"""Behavior tests for persisted physics contexts."""

from pathlib import Path

import numpy as np
import pytest
import torch
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data_manip.models import AudioSample
from physics.context import PhysicsContext, SegmentMetadata


def test_repository_upserts_one_physics_context_per_audio_file() -> None:
    """Regeneration replaces a file's derived context instead of adding labels."""
    from database.models import Base, PhysicsContext as PhysicsContextRecord
    from database.repository import TrainingRepository

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        repository = TrainingRepository(session)
        audio = repository.upsert_audio(
            AudioSample(Path("recording-1.wav"), np.zeros((2, 4), np.float32), 48_000, 2, 5.0, "a" * 64),
            "ingested",
        )
        context = PhysicsContext(
            250.0,
            500.0,
            10.0,
            0.002,
            torch.tensor([[100.0, 1_000.0, -2.0, 0.8], [0.0, 0.0, 0.0, 0.0]]),
            torch.tensor([True, False]),
        )

        saved = repository.upsert_physics_context(audio, context)

        assert session.query(PhysicsContextRecord).count() == 1
        assert saved.audio_file_id == audio.id
        assert saved.modal_bands_hz == [[100.0, 1000.0]]
        assert saved.modal_delta_a_db == [-2.0]
        assert saved.modal_coherence == pytest.approx([0.8])
        assert "samples" not in PhysicsContextRecord.__table__.columns
    engine.dispose()
