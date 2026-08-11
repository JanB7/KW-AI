"""Repository operations for audio metadata and training results."""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Mapping

from sqlalchemy import select
from sqlalchemy.orm import Session

from data_manip.models import AudioSample

from .models import (
    AudioFile,
    ModelArtifact,
    PhysicsContext,
    TrainingRun,
)
from physics.context import PhysicsContext as GeneratedPhysicsContext


class TrainingRepository:
    """Persist pipeline metadata without storing audio tensors."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_audio(
        self, sample: AudioSample, status: str, error: str | None = None
    ) -> AudioFile:
        """Create or refresh metadata for one source path and file hash."""
        audio = self.session.scalar(
            select(AudioFile).where(
                AudioFile.path == str(sample.path), AudioFile.sha256 == sample.sha256
            )
        )
        if audio is None:
            audio = AudioFile(path=str(sample.path), sha256=sample.sha256)
            self.session.add(audio)
        audio.path = str(sample.path)
        audio.sample_rate = sample.sample_rate
        audio.channels = sample.channels
        audio.duration_seconds = sample.duration_seconds
        audio.status = status
        audio.error = error
        self.session.commit()
        return audio

    def record_ingestion_failure(self, path: Path, error: str) -> AudioFile:
        """Persist an undecodable file without inventing decoded audio metadata."""
        try:
            digest = sha256(path.read_bytes()).hexdigest()
        except OSError:
            digest = sha256(str(path.resolve()).encode()).hexdigest()
        audio = self.session.scalar(
            select(AudioFile).where(
                AudioFile.path == str(path), AudioFile.sha256 == digest
            )
        )
        if audio is None:
            audio = AudioFile(path=str(path), sha256=digest)
            self.session.add(audio)
        audio.path = str(path)
        audio.sample_rate = 0
        audio.channels = 0
        audio.duration_seconds = 0
        audio.status = "failed"
        audio.error = error
        self.session.commit()
        return audio

    def upsert_physics_context(
        self, audio_file: AudioFile, context: GeneratedPhysicsContext
    ) -> PhysicsContext:
        """Store one derived, label-free physics context per source file."""
        metadata = self.get_physics_context(audio_file)
        if metadata is None:
            metadata = PhysicsContext(audio_file_id=audio_file.id)
            self.session.add(metadata)
        count = int(context.modal_mask.sum().item())
        active = context.modal_features[:count].detach().cpu().tolist()
        metadata.sensor_distance_m = context.sensor_distance_m
        metadata.diameter_mm = context.diameter_mm
        metadata.thickness_mm = context.thickness_mm
        metadata.tau_hat_seconds = context.tau_hat_seconds
        metadata.modal_bands_hz = [[float(row[0]), float(row[1])] for row in active]
        metadata.modal_delta_a_db = [float(row[2]) for row in active]
        metadata.modal_coherence = [float(row[3]) for row in active]
        self.session.commit()
        return metadata

    def get_physics_context(self, audio_file: AudioFile) -> PhysicsContext | None:
        """Retrieve the derived context associated with one source audio file."""
        return self.session.scalar(
            select(PhysicsContext).where(PhysicsContext.audio_file_id == audio_file.id)
        )

    def physics_audio_files(self) -> list[tuple[AudioFile, PhysicsContext]]:
        """Return only ingested sources with deterministic physics contexts."""
        return list(
            self.session.execute(
                select(AudioFile, PhysicsContext)
                .join(PhysicsContext, PhysicsContext.audio_file_id == AudioFile.id)
                .where(AudioFile.status == "ingested")
                .order_by(AudioFile.id)
            ).tuples()
        )

    def start_run(self, config: dict[str, object]) -> TrainingRun:
        """Record a running training attempt."""
        run = TrainingRun(config=config)
        self.session.add(run)
        self.session.commit()
        return run

    def complete_run(self, run: TrainingRun, artifact_path: str) -> None:
        """Mark a run complete and retain its model artifact location."""
        run.status = "completed"
        run.artifact_path = artifact_path
        run.completed_at = datetime.now(timezone.utc)
        self.session.commit()

    def fail_run(self, run: TrainingRun, error: str) -> None:
        """Mark a run failed with its pipeline error message."""
        run.status = "failed"
        run.error = error
        run.completed_at = datetime.now(timezone.utc)
        self.session.commit()

    def save_model_artifact(
        self,
        run: TrainingRun,
        checkpoint_path: str,
        metadata: Mapping[str, object],
    ) -> ModelArtifact:
        """Attach a saved checkpoint and its JSON metadata to a training run."""
        artifact = ModelArtifact(
            training_run_id=run.id,
            checkpoint_path=checkpoint_path,
            metadata_json=dict(metadata),
        )
        self.session.add(artifact)
        self.session.commit()
        return artifact
