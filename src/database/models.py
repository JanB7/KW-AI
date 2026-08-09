"""Minimal SQLAlchemy mappings for audio training metadata."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Base for the database schema."""


class AudioFile(Base):
    """Source audio metadata; raw sample arrays are deliberately excluded."""

    __tablename__ = "audio_files"
    __table_args__ = (UniqueConstraint("path", "sha256"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    cluster_assignments: Mapped[list["ClusterAssignment"]] = relationship(
        back_populates="audio_file"
    )
    condition_metadata: Mapped["ConditionMetadata | None"] = relationship(
        back_populates="audio_file", cascade="all, delete-orphan", uselist=False
    )


class ConditionMetadata(Base):
    """Ordered numeric conditioning values and one file-level defect label."""

    __tablename__ = "condition_metadata"

    id: Mapped[int] = mapped_column(primary_key=True)
    audio_file_id: Mapped[int] = mapped_column(
        ForeignKey("audio_files.id"), nullable=False, unique=True
    )
    condition_values: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    defect_type: Mapped[str] = mapped_column(String(255), nullable=False)
    audio_file: Mapped[AudioFile] = relationship(back_populates="condition_metadata")


class TrainingRun(Base):
    """One VAE training attempt and its configuration."""

    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="running")
    config: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(String(1024))
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cluster_assignments: Mapped[list["ClusterAssignment"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    model_artifacts: Mapped[list["ModelArtifact"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class ModelArtifact(Base):
    """A saved model checkpoint produced by one training run."""

    __tablename__ = "model_artifacts"

    id: Mapped[int] = mapped_column(primary_key=True)
    training_run_id: Mapped[int] = mapped_column(ForeignKey("training_runs.id"), nullable=False)
    checkpoint_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    metadata_json: Mapped[dict[str, object]] = mapped_column("metadata", JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    run: Mapped[TrainingRun] = relationship(back_populates="model_artifacts")


class ClusterAssignment(Base):
    """An unsupervised cluster ID assigned to a file for a given run."""

    __tablename__ = "cluster_assignments"
    __table_args__ = (UniqueConstraint("training_run_id", "audio_file_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    training_run_id: Mapped[int] = mapped_column(ForeignKey("training_runs.id"), nullable=False)
    audio_file_id: Mapped[int] = mapped_column(ForeignKey("audio_files.id"), nullable=False)
    cluster_id: Mapped[int] = mapped_column(Integer, nullable=False)
    run: Mapped[TrainingRun] = relationship(back_populates="cluster_assignments")
    audio_file: Mapped[AudioFile] = relationship(back_populates="cluster_assignments")
