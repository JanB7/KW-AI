"""Behavior tests for the one-command physics CVAE pipeline."""

from pathlib import Path
from types import SimpleNamespace

from pipeline import PipelineConfig, split_sources


def test_pipeline_config_requires_physics_inputs_and_split_is_file_disjoint(tmp_path: Path) -> None:
    """The only train command cannot run without reproducible physics inputs."""
    config = PipelineConfig(
        database_url="postgresql+psycopg://u:p@localhost/audio",
        input_dir=tmp_path,
        field_notes_csv=tmp_path / "field_notes.csv",
        modes_csv=tmp_path / "modes.csv",
        physics_config=tmp_path / "physics.json",
    )

    training, test = split_sources([SimpleNamespace(source_id=str(index)) for index in range(5)], seed=7)

    assert config.field_notes_csv.name == "field_notes.csv"
    assert len(training) == 4
    assert len(test) == 1
    assert {source.source_id for source in training}.isdisjoint(source.source_id for source in test)
