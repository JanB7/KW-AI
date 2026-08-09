import numpy as np
from pathlib import Path

from data_manip.models import AudioSample
from data_manip.preprocessor import AudioPreprocessor


def test_transform_normalizes_and_pads() -> None:
    """Integer WAV samples are normalized then zero-padded to the target length."""
    result = AudioPreprocessor(target_samples=5).transform(
        np.array([2, -1], dtype=np.int16)
    )

    np.testing.assert_allclose(
        result, np.array([1.0, -0.5, 0, 0, 0], dtype=np.float32)
    )


def test_transform_truncates_long_audio() -> None:
    """Audio longer than the target retains its first target-length samples."""
    result = AudioPreprocessor(target_samples=2).transform(
        np.array([0.2, 0.3, 0.4], dtype=np.float32)
    )

    np.testing.assert_allclose(result, np.array([0.2, 0.3], dtype=np.float32))


def test_transform_converts_uint8_silence_to_zero() -> None:
    """Unsigned PCM's midpoint represents silence rather than maximum amplitude."""
    result = AudioPreprocessor(target_samples=3).transform(
        np.array([128], dtype=np.uint8)
    )

    np.testing.assert_allclose(result, np.zeros(3, dtype=np.float32))


def test_transform_normalizes_and_pads_stereo_audio() -> None:
    """Stereo channels retain their shape and are normalized independently."""
    result = AudioPreprocessor(target_samples=4).transform(
        np.array([[2, -1], [1, -2]], dtype=np.int16)
    )

    np.testing.assert_allclose(
        result,
        np.array([[1.0, -0.5, 0, 0], [0.5, -1.0, 0, 0]], dtype=np.float32),
    )


def test_transform_rejects_non_stereo_multichannel_input() -> None:
    """Channel-first preprocessing supports exactly two audio channels."""
    for samples in (
        np.array([[0, 1]], dtype=np.int16),
        np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int16),
    ):
        try:
            AudioPreprocessor(target_samples=2).transform(samples)
        except ValueError:
            continue

        raise AssertionError("Expected non-stereo multichannel samples to be rejected")


def test_preprocessor_rejects_nonpositive_target_length() -> None:
    """A fixed input length must contain at least one sample."""
    for target_samples in (0, -1):
        try:
            AudioPreprocessor(target_samples=target_samples)
        except ValueError:
            continue

        raise AssertionError("Expected nonpositive target length to be rejected")


def test_audio_sample_keeps_a_read_only_copy_of_samples() -> None:
    """Caller mutations cannot alter audio stored in an immutable sample record."""
    source = np.array([0.25, -0.5], dtype=np.float32)
    sample = AudioSample(
        path=Path("sample.wav"),
        samples=source,
        sample_rate=44_100,
        channels=1,
        duration_seconds=2 / 44_100,
        sha256="a" * 64,
    )

    source[0] = 1.0
    np.testing.assert_allclose(sample.samples, np.array([0.25, -0.5], dtype=np.float32))
    assert not sample.samples.flags.writeable
