"""Sequential stereo windows with reproducible whole-file augmentation."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from numpy.typing import NDArray
import torch
import torchaudio


SAMPLE_RATE = 48_000
WINDOW_DURATIONS_MS = frozenset((100, 200, 500, 1_000, 2_000, 5_000))
HOP_RATIOS = frozenset((0.25, 0.5, 0.75))


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Training-only whole-file augmentation settings."""

    noise_snr_db: float | None = None
    stretch_rate: float = 1.0
    max_jitter_samples: int = 0

    def __post_init__(self) -> None:
        if self.noise_snr_db is not None and self.noise_snr_db <= 0:
            raise ValueError("noise_snr_db must be positive")
        if self.stretch_rate <= 0:
            raise ValueError("stretch_rate must be positive")
        if self.max_jitter_samples < 0:
            raise ValueError("max_jitter_samples cannot be negative")


@dataclass(frozen=True, slots=True)
class ConditionedSource:
    """A full stereo source and its file-level conditioning data."""

    source_id: str
    audio: NDArray[np.float32]
    condition: Mapping[str, float]
    label: str


@dataclass(frozen=True, slots=True)
class ConditionedWindow:
    """One ordered cVAE window derived from a source file."""

    source_id: str
    label: str
    window_index: int
    start_sample: int
    end_sample: int
    center_sample: int
    center_seconds: float
    audio: NDArray[np.float32]
    condition: Mapping[str, float]


def _random_generator(
    seed: int, trial_id: int | str, epoch: int, source_id: str
) -> np.random.Generator:
    identity = f"{seed}|{trial_id}|{epoch}|{source_id}".encode()
    derived_seed = int.from_bytes(blake2b(identity, digest_size=8).digest(), "little")
    return np.random.default_rng(derived_seed)


def _shift_channel(audio: NDArray[np.float32], shift: int) -> NDArray[np.float32]:
    shifted = np.zeros_like(audio)
    if shift > 0:
        shifted[shift:] = audio[:-shift]
    elif shift < 0:
        shifted[:shift] = audio[-shift:]
    else:
        shifted[:] = audio
    return shifted


def _time_stretch(
    audio: NDArray[np.float32], rate: float
) -> NDArray[np.float32]:
    if rate == 1.0:
        return audio

    n_fft = 1_024
    hop_length = n_fft // 4
    tensor = torch.from_numpy(audio)
    window = torch.hann_window(n_fft, dtype=tensor.dtype, device=tensor.device)
    spectrum = torch.stft(
        tensor,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    stretched = torchaudio.transforms.TimeStretch(
        hop_length=hop_length, n_freq=n_fft // 2 + 1
    )(spectrum, rate)
    target_samples = max(1, round(audio.shape[1] / rate))
    result = torch.istft(
        stretched,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=target_samples,
    )
    return result.numpy().astype(np.float32, copy=False)


def _augment_source(
    audio: NDArray[np.float32],
    condition: Mapping[str, float],
    config: AugmentationConfig,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float32], dict[str, float]]:
    augmented = audio.copy()
    updated_condition = dict(condition)

    if config.noise_snr_db is not None:
        noise = rng.standard_normal(audio.shape[1]).astype(np.float32)
        noise /= max(float(np.sqrt(np.mean(noise**2))), np.finfo(np.float32).eps)
        signal_rms = float(np.sqrt(np.mean(augmented**2)))
        noise *= signal_rms / (10 ** (config.noise_snr_db / 20))
        augmented += noise[np.newaxis, :]

    left_shift, right_shift = (0, 0)
    if config.max_jitter_samples:
        left_shift, right_shift = rng.integers(
            -config.max_jitter_samples,
            config.max_jitter_samples + 1,
            size=2,
        )
        augmented = np.stack(
            (
                _shift_channel(augmented[0], int(left_shift)),
                _shift_channel(augmented[1], int(right_shift)),
            )
        )

    updated_condition["tof_seconds"] = (
        float(condition["tof_seconds"])
        + (int(right_shift) - int(left_shift)) / SAMPLE_RATE
    ) / config.stretch_rate
    return _time_stretch(augmented, config.stretch_rate), updated_condition


def create_conditioned_windows(
    audio: NDArray[np.float32],
    condition: Mapping[str, float],
    *,
    source_id: str,
    label: str,
    duration_ms: int,
    hop_ratio: float,
    training: bool,
    seed: int,
    epoch: int,
    trial_id: int | str,
    augmentation: AugmentationConfig | None = None,
) -> list[ConditionedWindow]:
    """Augment one full source, then return its windows in chronological order."""
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError("audio must be channel-first stereo shaped (2, samples)")
    if audio.dtype != np.float32:
        raise ValueError("audio must use float32 samples")
    if "tof_seconds" not in condition:
        raise ValueError("condition must include tof_seconds")
    if duration_ms not in WINDOW_DURATIONS_MS:
        raise ValueError(f"duration_ms must be one of {sorted(WINDOW_DURATIONS_MS)}")
    if hop_ratio not in HOP_RATIOS:
        raise ValueError(f"hop_ratio must be one of {sorted(HOP_RATIOS)}")

    processed = audio
    updated_condition = dict(condition)
    if training:
        processed, updated_condition = _augment_source(
            audio,
            condition,
            augmentation or AugmentationConfig(),
            _random_generator(seed, trial_id, epoch, source_id),
        )

    window_samples = duration_ms * SAMPLE_RATE // 1_000
    hop_samples = round(window_samples * hop_ratio)
    windows: list[ConditionedWindow] = []
    for index, start in enumerate(
        range(0, processed.shape[1] - window_samples + 1, hop_samples)
    ):
        end = start + window_samples
        center = start + window_samples // 2
        windows.append(
            ConditionedWindow(
                source_id=source_id,
                label=label,
                window_index=index,
                start_sample=start,
                end_sample=end,
                center_sample=center,
                center_seconds=center / SAMPLE_RATE,
                audio=processed[:, start:end].copy(),
                condition=dict(updated_condition),
            )
        )
    return windows


def iter_conditioned_windows(
    sources: Iterable[ConditionedSource],
    *,
    duration_ms: int,
    hop_ratio: float,
    training: bool,
    seed: int,
    epoch: int,
    trial_id: int | str,
    augmentation: AugmentationConfig | None = None,
) -> Iterator[ConditionedWindow]:
    """Shuffle source files reproducibly while keeping each file chronological."""
    source_list = list(sources)
    order_rng = _random_generator(seed, trial_id, epoch, "file-order")
    for source_index in order_rng.permutation(len(source_list)):
        source = source_list[int(source_index)]
        yield from create_conditioned_windows(
            source.audio,
            source.condition,
            source_id=source.source_id,
            label=source.label,
            duration_ms=duration_ms,
            hop_ratio=hop_ratio,
            training=training,
            seed=seed,
            epoch=epoch,
            trial_id=trial_id,
            augmentation=augmentation,
        )

