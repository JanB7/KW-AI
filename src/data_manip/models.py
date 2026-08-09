"""Data structures shared by WAV ingestion components."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AudioSample:
    """A fixed-length, normalized audio sample and its source metadata."""

    path: Path
    samples: NDArray[np.float32]
    sample_rate: int
    channels: int
    duration_seconds: float
    sha256: str

    def __post_init__(self) -> None:
        """Detach stored samples from the caller and prevent later mutation."""
        samples = np.asarray(self.samples, dtype=np.float32).copy()
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)
