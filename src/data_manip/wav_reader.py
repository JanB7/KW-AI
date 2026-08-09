"""Deterministic discovery and first-pair decoding for PCM16 WAV input."""

from hashlib import sha256
from pathlib import Path
import subprocess
import wave

import numpy as np

from .models import AudioSample
from .preprocessor import AudioPreprocessor


class WavReader:
    """Read PCM16 WAV files as their first channel pair, channel-first."""

    def __init__(self, preprocessor: AudioPreprocessor) -> None:
        self.preprocessor = preprocessor

    @staticmethod
    def discover(input_dir: Path) -> list[Path]:
        """Return WAV files beneath ``input_dir`` in deterministic order."""
        return sorted(
            path
            for path in input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )

    def read(self, path: Path) -> AudioSample:
        """Decode a PCM16 stereo WAV through FFmpeg."""
        sample_rate, frames = self._header(path)
        decoded = self._decode(path, sample_rate)
        return AudioSample(
            path=path,
            samples=self.preprocessor.transform(decoded),
            sample_rate=sample_rate,
            channels=2,
            duration_seconds=frames / sample_rate,
            sha256=sha256(path.read_bytes()).hexdigest(),
        )

    @staticmethod
    def read_full_48khz(path: Path) -> np.ndarray:
        """Decode one validated stereo PCM16 source at the cVAE's 48 kHz rate."""
        WavReader._header(path)
        return WavReader._decode(path, 48_000)

    @staticmethod
    def _header(path: Path) -> tuple[int, int]:
        with wave.open(str(path), "rb") as source:
            channels = source.getnchannels()
            sample_width = source.getsampwidth()
            sample_rate = source.getframerate()
            frames = source.getnframes()
            compression = source.getcomptype()
        if compression != "NONE":
            raise ValueError("only uncompressed PCM WAV files are supported")
        if channels < 2:
            raise ValueError("at least two audio channels are required")
        if sample_width != 2:
            raise ValueError("only PCM16 WAV files are supported")
        return sample_rate, frames

    @staticmethod
    def _decode(path: Path, sample_rate: int) -> np.ndarray:
        try:
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-filter:a", "pan=stereo|c0=c0|c1=c1", "-ar", str(sample_rate), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
                capture_output=True,
                check=False,
            )

        except FileNotFoundError as error:
            raise RuntimeError(f"FFmpeg was not found while decoding {path}") from error
        if result.returncode:
            raise RuntimeError(f"FFmpeg failed to decode {path}: {result.stderr.decode(errors='replace')}")

        decoded = np.frombuffer(result.stdout, dtype="<f4")
        if decoded.size % 2:
            raise RuntimeError("FFmpeg returned incomplete stereo samples")

        return decoded.reshape(-1, 2).T.copy()
