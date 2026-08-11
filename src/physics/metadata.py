"""CSV loaders for geometry and explicit modal frequency bands."""

import csv
from pathlib import Path

from .context import SegmentMetadata


def load_field_notes(path: Path) -> dict[str, SegmentMetadata]:
    """Load one geometry record per measurement identifier."""
    rows = _rows(path, ("meas_id", "distance_1_2", "diameter_mm", "thickness_mm"))
    records: dict[str, SegmentMetadata] = {}
    for row in rows:
        metadata = SegmentMetadata(
            row["meas_id"].strip(),
            float(row["distance_1_2"]),
            float(row["diameter_mm"]),
            float(row["thickness_mm"]),
        )
        if metadata.meas_id in records:
            raise ValueError(f"duplicate meas_id: {metadata.meas_id}")
        records[metadata.meas_id] = metadata
    return records


def load_modal_bands(path: Path, metadata: SegmentMetadata) -> tuple[tuple[float, float], ...]:
    """Return the explicit mode ranges matching a recording's geometry."""
    rows = _rows(path, ("diameter_mm", "thickness_mm"))
    selected = [
        row
        for row in rows
        if float(row["diameter_mm"]) == metadata.diameter_mm
        and float(row["thickness_mm"]) == metadata.thickness_mm
    ]
    if len(selected) != 1:
        raise ValueError("modal CSV must have exactly one row for recording geometry")
    row = selected[0]
    indices = sorted(
        {
            int(name.removeprefix("mode_").removesuffix("_start_hz"))
            for name in row
            if name.startswith("mode_") and name.endswith("_start_hz") and name != "mode__start_hz"
        }
    )
    end_indices = {
        int(name.removeprefix("mode_").removesuffix("_end_hz"))
        for name in row
        if name.startswith("mode_") and name.endswith("_end_hz") and name != "mode__end_hz"
    }
    if set(indices) != end_indices:
        raise ValueError("modal CSV requires one start/end pair per mode")
    bands = tuple(
        (float(row[f"mode_{index}_start_hz"]), float(row[f"mode_{index}_end_hz"]))
        for index in indices
        if row[f"mode_{index}_start_hz"].strip() or row.get(f"mode_{index}_end_hz", "").strip()
    )
    if not bands or any(end <= start for start, end in bands):
        raise ValueError("modal bands must be non-empty ordered frequency pairs")
    return bands


def _rows(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in required):
            raise ValueError(f"{path} is missing required columns")
        return list(reader)
