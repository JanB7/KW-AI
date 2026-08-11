"""Behavior tests for physics CSV metadata."""

from pathlib import Path

import pytest

from physics.context import SegmentMetadata
from physics.metadata import load_field_notes, load_modal_bands


def test_csv_metadata_selects_explicit_bands_by_geometry(tmp_path: Path) -> None:
    """A recording gets its geometry and only its diameter/thickness modal row."""
    notes = tmp_path / "field_notes.csv"
    notes.write_text(
        "meas_id,distance_1_2,diameter_mm,thickness_mm\nrecording-1,250,500,10\n",
        encoding="utf-8",
    )
    modes = tmp_path / "modes.csv"
    modes.write_text(
        "diameter_mm,thickness_mm,mode_1_start_hz,mode_1_end_hz,mode_2_start_hz,mode_2_end_hz\n"
        "500,10,100,1000,1000,3000\n"
        "600,12,200,1200,1200,3200\n",
        encoding="utf-8",
    )

    metadata = load_field_notes(notes)["recording-1"]

    assert metadata.sensor_distance_m == 250.0
    assert load_modal_bands(modes, metadata) == ((100.0, 1000.0), (1000.0, 3000.0))


def test_modal_csv_rejects_an_incomplete_frequency_pair(tmp_path: Path) -> None:
    """Every modal start column must have a corresponding end column."""
    modes = tmp_path / "modes.csv"
    modes.write_text("diameter_mm,thickness_mm,mode_1_start_hz\n500,10,100\n", encoding="utf-8")

    with pytest.raises(ValueError, match="start/end"):
        load_modal_bands(modes, SegmentMetadata("recording-1", 250.0, 500.0, 10.0))
