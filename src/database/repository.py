"""Repository operations for audio metadata and training results."""

from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Iterable, Mapping

from sqlalchemy import select
from sqlalchemy.orm import Session

from data_manip.models import AudioSample

from .models import (
    AudioFile,
    ClusterAssignment,
    ConditionMetadata,
    ModelArtifact,
    TrainingRun,
)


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

    def upsert_condition_metadata(
        self,
        audio_file: AudioFile,
        condition_values: Iterable[Real],
        defect_type: str,
    ) -> ConditionMetadata:
        """Store ordered cVAE conditions and a file-level defect label."""
        values = list(condition_values)
        if not values or any(
            isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            for value in values
        ):
            raise ValueError("condition values must be non-empty finite numbers")
        if not isinstance(defect_type, str) or not defect_type.strip():
            raise ValueError("defect type must be nonblank")

        metadata = self.get_condition_metadata(audio_file)
        if metadata is None:
            metadata = ConditionMetadata(audio_file_id=audio_file.id)
            self.session.add(metadata)
        metadata.condition_values = [float(value) for value in values]
        metadata.defect_type = defect_type.strip()
        self.session.commit()
        return metadata

    def get_condition_metadata(self, audio_file: AudioFile) -> ConditionMetadata | None:
        """Retrieve cVAE metadata associated with one source audio file."""
        return self.session.scalar(
            select(ConditionMetadata).where(ConditionMetadata.audio_file_id == audio_file.id)
        )

    def conditioned_audio_files(self) -> list[tuple[AudioFile, ConditionMetadata]]:
        """Return only persisted sources that are ready for conditioned training."""
        return list(
            self.session.execute(
                select(AudioFile, ConditionMetadata)
                .join(ConditionMetadata, ConditionMetadata.audio_file_id == AudioFile.id)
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

    def save_assignments(
        self, run: TrainingRun, assignments: Mapping[int, int]
    ) -> None:
        """Persist one cluster label per audio file for this training run."""
        for audio_file_id, cluster_id in assignments.items():
            assignment = self.session.scalar(
                select(ClusterAssignment).where(
                    ClusterAssignment.training_run_id == run.id,
                    ClusterAssignment.audio_file_id == audio_file_id,
                )
            )
            if assignment is None:
                assignment = ClusterAssignment(
                    training_run_id=run.id,
                    audio_file_id=audio_file_id,
                    cluster_id=cluster_id,
                )
                self.session.add(assignment)
            else:
                assignment.cluster_id = cluster_id
        self.session.commit()
