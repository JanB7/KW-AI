"""Behavior tests for deterministic stereo WAV ingestion."""

from pathlib import Path
from subprocess import CompletedProcess
import wave

import numpy as np
import pytest

from data_manip.preprocessor import AudioPreprocessor
from data_manip.wav_reader import WavReader


def write_stereo_wav(path: Path, samples: list[list[int]]) -> Path:
    """Write frame-major stereo PCM data and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(8_000)
        output.writeframes(np.array(samples, dtype="<i2").tobytes())
    return path


@pytest.fixture
def reader() -> WavReader:
    return WavReader(AudioPreprocessor(target_samples=4))


def test_discover_is_recursive_and_sorted(reader: WavReader, tmp_path: Path) -> None:
    """Discovery returns nested WAV files in deterministic path order."""
    write_stereo_wav(tmp_path / "z.wav", [[0, 1]])
    write_stereo_wav(tmp_path / "nested" / "a.wav", [[0, 1]])

    paths = reader.discover(tmp_path)

    assert [path.relative_to(tmp_path).as_posix() for path in paths] == [
        "nested/a.wav",
        "z.wav",
    ]


def test_read_decodes_pcm16_stereo_with_ffmpeg(reader: WavReader, tmp_path: Path) -> None:
    """PCM16 stereo is decoded to channel-first float32 samples by FFmpeg."""
    path = write_stereo_wav(tmp_path / "sample.wav", [[1, 3], [3, 1]])

    sample = reader.read(path)

    assert sample.channels == 2
    assert sample.sample_rate == 8_000
    assert sample.duration_seconds == pytest.approx(2 / 8_000)
    assert sample.samples.shape == (2, 4)
    assert sample.samples.dtype == np.float32
    np.testing.assert_allclose(
        sample.samples,
        np.array(
            [[1 / 32768, 3 / 32768, 0.0, 0.0], [3 / 32768, 1 / 32768, 0.0, 0.0]],
            dtype=np.float32,
        ),
        rtol=1e-5,
        atol=1e-8,
    )
    assert len(sample.sha256) == 64


def test_read_rejects_mono_wav(reader: WavReader, tmp_path: Path) -> None:
    """This stereo-only VAE foundation refuses single-channel sources."""
    path = tmp_path / "mono.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8_000)
        output.writeframes(np.array([1, 3], dtype="<i2").tobytes())

    with pytest.raises(ValueError, match="at least two"):
        reader.read(path)


def test_read_drops_extra_channels_and_keeps_the_first_stereo_pair(
    reader: WavReader, tmp_path: Path
) -> None:
    """Multichannel input preserves sensors one/two without a downmix."""
    path = tmp_path / "three-channel.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(3)
        output.setsampwidth(2)
        output.setframerate(8_000)
        output.writeframes(np.array([[1, 2, 30], [3, 4, 40]], dtype="<i2").tobytes())

    sample = reader.read(path)

    np.testing.assert_allclose(
        sample.samples[:, :2],
        np.array([[1, 3], [2, 4]], dtype=np.float32) / 32768,
        rtol=1e-5,
        atol=1e-8,
    )


def test_read_rejects_compressed_wav_header(
    reader: WavReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compressed WAV headers are rejected before FFmpeg is invoked."""
    class CompressedWave:
        def __enter__(self) -> "CompressedWave":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def getnchannels(self) -> int:
            return 2

        def getsampwidth(self) -> int:
            return 2

        def getframerate(self) -> int:
            return 8_000

        def getnframes(self) -> int:
            return 1

        def getcomptype(self) -> str:
            return "ULAW"

    monkeypatch.setattr(
        "data_manip.wav_reader.wave.open", lambda *args: CompressedWave()
    )

    with pytest.raises(ValueError, match="uncompressed PCM"):
        reader.read(Path("compressed.wav"))


def test_read_reports_ffmpeg_decoding_failure(
    reader: WavReader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FFmpeg errors are exposed as a clear reader-level runtime error."""
    path = write_stereo_wav(tmp_path / "sample.wav", [[1, 3]])
    monkeypatch.setattr(
        "data_manip.wav_reader.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args=[], returncode=1, stdout=b"", stderr=b"bad PCM"),
    )

    with pytest.raises(RuntimeError, match="FFmpeg.*bad PCM"):
        reader.read(path)


def test_read_reports_missing_ffmpeg(
    reader: WavReader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing FFmpeg executable identifies both the tool and source file."""
    path = write_stereo_wav(tmp_path / "sample.wav", [[1, 3]])
    monkeypatch.setattr(
        "data_manip.wav_reader.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )

    with pytest.raises(RuntimeError, match="FFmpeg.*sample\\.wav"):
        reader.read(path)
