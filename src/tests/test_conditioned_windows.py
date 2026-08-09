"""Behavior tests for sequential cVAE windows and paired augmentation."""

from collections import defaultdict

import numpy as np
import pytest

from data_manip.conditioned_windows import (
    AugmentationConfig,
    ConditionedSource,
    create_conditioned_windows,
    iter_conditioned_windows,
)


def test_window_count_and_coordinates_use_exact_48khz_frames() -> None:
    audio = np.zeros((2, 6 * 48_000), dtype=np.float32)

    windows = create_conditioned_windows(
        audio,
        {"tof_seconds": 0.001},
        source_id="source-a",
        label="normal",
        duration_ms=5_000,
        hop_ratio=0.25,
        training=False,
        seed=7,
        epoch=0,
        trial_id=2,
    )

    assert len(windows) == 1
    assert windows[0].audio.shape == (2, 240_000)
    assert (windows[0].window_index, windows[0].start_sample) == (0, 0)
    assert windows[0].end_sample == 240_000
    assert windows[0].center_seconds == pytest.approx(2.5)


def test_overlapping_windows_share_the_same_whole_file_augmentation() -> None:
    audio = np.ones((2, 7_200), dtype=np.float32)

    windows = create_conditioned_windows(
        audio,
        {"tof_seconds": 0.0},
        source_id="source-a",
        label="normal",
        duration_ms=100,
        hop_ratio=0.5,
        training=True,
        seed=11,
        epoch=3,
        trial_id=4,
        augmentation=AugmentationConfig(noise_snr_db=20.0),
    )

    assert len(windows) == 2
    np.testing.assert_array_equal(windows[0].audio[:, 2_400:], windows[1].audio[:, :2_400])
    np.testing.assert_array_equal(windows[0].audio[0], windows[0].audio[1])


def test_validation_windows_are_unmodified() -> None:
    audio = np.arange(9_600, dtype=np.float32).reshape(2, 4_800)

    window = create_conditioned_windows(
        audio,
        {"tof_seconds": 0.002},
        source_id="validation",
        label="defect",
        duration_ms=100,
        hop_ratio=0.5,
        training=False,
        seed=1,
        epoch=9,
        trial_id=8,
        augmentation=AugmentationConfig(
            noise_snr_db=20.0,
            stretch_rate=1.05,
            max_jitter_samples=8,
        ),
    )[0]

    np.testing.assert_array_equal(window.audio, audio)
    assert window.condition["tof_seconds"] == pytest.approx(0.002)


def test_differential_jitter_updates_time_of_flight_from_measured_delay() -> None:
    audio = np.zeros((2, 4_800), dtype=np.float32)
    audio[:, 2_400] = 1.0

    window = create_conditioned_windows(
        audio,
        {"tof_seconds": 0.001},
        source_id="jittered",
        label="normal",
        duration_ms=100,
        hop_ratio=0.5,
        training=True,
        seed=23,
        epoch=1,
        trial_id=5,
        augmentation=AugmentationConfig(max_jitter_samples=8),
    )[0]

    measured_delta = int(np.argmax(window.audio[1]) - np.argmax(window.audio[0]))
    assert measured_delta != 0
    assert window.condition["tof_seconds"] == pytest.approx(
        0.001 + measured_delta / 48_000
    )


def test_pitch_preserving_time_stretch_scales_time_of_flight() -> None:
    time = np.arange(9_600, dtype=np.float32) / 48_000
    tone = np.sin(2 * np.pi * 1_000 * time).astype(np.float32)

    windows = create_conditioned_windows(
        np.stack((tone, tone)),
        {"tof_seconds": 0.001},
        source_id="stretched",
        label="normal",
        duration_ms=100,
        hop_ratio=0.5,
        training=True,
        seed=2,
        epoch=0,
        trial_id=0,
        augmentation=AugmentationConfig(stretch_rate=1.05),
    )

    assert windows[0].condition["tof_seconds"] == pytest.approx(0.001 / 1.05)
    assert windows[0].audio.shape == (2, 4_800)


def test_seed_tuple_reproduces_augmentation_and_epoch_changes_it() -> None:
    source = np.ones((2, 4_800), dtype=np.float32)
    kwargs = dict(
        condition={"tof_seconds": 0.0},
        source_id="repeatable",
        label="normal",
        duration_ms=100,
        hop_ratio=0.5,
        training=True,
        seed=91,
        trial_id="trial-3",
        augmentation=AugmentationConfig(noise_snr_db=20.0),
    )

    first = create_conditioned_windows(source, epoch=2, **kwargs)[0].audio
    repeated = create_conditioned_windows(source, epoch=2, **kwargs)[0].audio
    next_epoch = create_conditioned_windows(source, epoch=3, **kwargs)[0].audio

    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, next_epoch)


def test_sampler_shuffles_files_but_keeps_each_files_windows_linear() -> None:
    sources = [
        ConditionedSource(
            source_id=name,
            audio=np.full((2, 7_200), index, dtype=np.float32),
            condition={"tof_seconds": 0.0},
            label="normal",
        )
        for index, name in enumerate(("a", "b", "c"))
    ]

    first = list(
        iter_conditioned_windows(
            sources,
            duration_ms=100,
            hop_ratio=0.5,
            training=False,
            seed=15,
            epoch=3,
            trial_id=1,
        )
    )
    repeated = list(
        iter_conditioned_windows(
            sources,
            duration_ms=100,
            hop_ratio=0.5,
            training=False,
            seed=15,
            epoch=3,
            trial_id=1,
        )
    )

    assert [window.source_id for window in first] == [
        window.source_id for window in repeated
    ]
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    source_order: list[str] = []
    for window in first:
        grouped_indices[window.source_id].append(window.window_index)
        if not source_order or source_order[-1] != window.source_id:
            source_order.append(window.source_id)

    assert source_order != ["a", "b", "c"]
    assert sorted(source_order) == ["a", "b", "c"]
    assert grouped_indices == {"a": [0, 1], "b": [0, 1], "c": [0, 1]}


def test_rejects_non_stereo_or_non_float32_sources() -> None:
    common = dict(
        condition={"tof_seconds": 0.0},
        source_id="bad",
        label="normal",
        duration_ms=100,
        hop_ratio=0.5,
        training=False,
        seed=0,
        epoch=0,
        trial_id=0,
    )

    with pytest.raises(ValueError, match="stereo"):
        create_conditioned_windows(np.zeros(4_800, dtype=np.float32), **common)
    with pytest.raises(ValueError, match="float32"):
        create_conditioned_windows(np.zeros((2, 4_800), dtype=np.int16), **common)
