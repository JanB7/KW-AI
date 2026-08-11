"""Native-PyTorch propagation features for one stereo acquisition."""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class PhysicsConfig:
    sample_rate: int = 48_000
    max_modes: int = 10
    welch_length: int = 4_096
    welch_hop: int = 2_048
    min_wave_velocity: float = 1.0
    max_wave_velocity: float = 1.0
    gcc_tolerance_seconds: float = 0.0
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if min(self.sample_rate, self.max_modes, self.welch_length, self.welch_hop) < 1:
            raise ValueError("physics dimensions must be positive")
        if self.welch_hop > self.welch_length:
            raise ValueError("welch_hop cannot exceed welch_length")
        if self.min_wave_velocity <= 0 or self.max_wave_velocity < self.min_wave_velocity:
            raise ValueError("wave velocities must be positive and ordered")
        if self.gcc_tolerance_seconds < 0 or self.epsilon <= 0:
            raise ValueError("physics tolerances must be non-negative")


@dataclass(frozen=True, slots=True)
class SegmentMetadata:
    meas_id: str
    sensor_distance_m: float
    diameter_mm: float
    thickness_mm: float

    def __post_init__(self) -> None:
        if not self.meas_id:
            raise ValueError("meas_id is required")
        if min(self.sensor_distance_m, self.diameter_mm, self.thickness_mm) <= 0:
            raise ValueError("segment geometry must be positive")


@dataclass(frozen=True, slots=True)
class PhysicsContext:
    sensor_distance_m: float
    diameter_mm: float
    thickness_mm: float
    tau_hat_seconds: float
    modal_features: Tensor
    modal_mask: Tensor


class PhysicsContextGenerator:
    """Calculate one propagation context from a complete stereo acquisition."""

    def __init__(self, config: PhysicsConfig) -> None:
        self.config = config

    def generate(
        self,
        waveform: Tensor,
        metadata: SegmentMetadata,
        modal_bands_hz: Sequence[tuple[float, float]],
    ) -> PhysicsContext:
        self._validate_waveform(waveform)
        bands = self._validate_bands(modal_bands_hz, waveform.device, waveform.dtype)
        tau_hat = self._gcc_phat(waveform, metadata.sensor_distance_m, bands)
        attenuation = self._modal_attenuation(waveform, bands)
        coherence = self._modal_coherence(waveform, bands)
        features = torch.zeros((self.config.max_modes, 4), device=waveform.device, dtype=waveform.dtype)
        count = bands.shape[0]
        features[:count, :2] = bands
        features[:count, 2] = attenuation
        features[:count, 3] = coherence
        mask = torch.zeros(self.config.max_modes, device=waveform.device, dtype=torch.bool)
        mask[:count] = True
        return PhysicsContext(
            metadata.sensor_distance_m,
            metadata.diameter_mm,
            metadata.thickness_mm,
            float(tau_hat),
            features.cpu(),
            mask.cpu(),
        )

    def _gcc_phat(self, waveform: Tensor, distance_m: float, bands: Tensor) -> Tensor:
        frames = waveform.shape[-1]
        nfft = 1 << (2 * frames - 1).bit_length()
        left, right = torch.fft.rfft(waveform, n=nfft, dim=-1)
        frequencies = torch.fft.rfftfreq(nfft, 1 / self.config.sample_rate, device=waveform.device)
        modal_mask = self._frequency_mask(frequencies, bands)
        cross = left * right.conj()
        phat = modal_mask * cross / cross.abs().clamp_min(self.config.epsilon)
        correlation = torch.fft.irfft(phat, n=nfft)
        half = nfft // 2
        correlation = torch.cat((correlation[-half:], correlation[:half]))
        lags = torch.arange(-half, half, device=waveform.device)
        minimum = max(0.0, distance_m / self.config.max_wave_velocity - self.config.gcc_tolerance_seconds)
        maximum = distance_m / self.config.min_wave_velocity + self.config.gcc_tolerance_seconds
        search = lags.abs() / self.config.sample_rate
        allowed = (search >= minimum) & (search <= maximum)
        if not torch.any(allowed):
            raise ValueError("physics velocity bounds exclude every GCC lag")
        lag = lags[allowed][correlation[allowed].argmax()]
        return lag / self.config.sample_rate

    def _modal_attenuation(self, waveform: Tensor, bands: Tensor) -> Tensor:
        spectrum = torch.fft.rfft(waveform, dim=-1).abs().square()
        frequencies = torch.fft.rfftfreq(waveform.shape[-1], 1 / self.config.sample_rate, device=waveform.device)
        values = []
        for start, end in bands:
            mask = (frequencies >= start) & (frequencies <= end)
            values.append(10 * torch.log10((spectrum[0, mask].sum() + self.config.epsilon) / (spectrum[1, mask].sum() + self.config.epsilon)))
        return torch.stack(values)

    def _modal_coherence(self, waveform: Tensor, bands: Tensor) -> Tensor:
        if waveform.shape[-1] < self.config.welch_length:
            raise ValueError("waveform is shorter than the Welch window")
        frames = waveform.unfold(-1, self.config.welch_length, self.config.welch_hop)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        window = torch.hann_window(self.config.welch_length, device=waveform.device, dtype=waveform.dtype)
        spectra = torch.fft.rfft(frames * window, dim=-1)
        left, right = spectra[0], spectra[1]
        cross = (left * right.conj()).mean(dim=0)
        auto_left = left.abs().square().mean(dim=0)
        auto_right = right.abs().square().mean(dim=0)
        coherence = cross.abs().square() / (auto_left * auto_right + self.config.epsilon)
        frequencies = torch.fft.rfftfreq(self.config.welch_length, 1 / self.config.sample_rate, device=waveform.device)
        return torch.stack([coherence[(frequencies >= start) & (frequencies <= end)].mean() for start, end in bands])

    def _validate_bands(self, bands: Sequence[tuple[float, float]], device: torch.device, dtype: torch.dtype) -> Tensor:
        if not bands or len(bands) > self.config.max_modes:
            raise ValueError("modal bands must be non-empty and fit max_modes")
        result = torch.tensor(bands, device=device, dtype=dtype)
        if torch.any(result[:, 0] < 0) or torch.any(result[:, 1] <= result[:, 0]) or torch.any(result[:, 1] > self.config.sample_rate / 2):
            raise ValueError("modal bands must be ordered and below Nyquist")
        return result

    def _frequency_mask(self, frequencies: Tensor, bands: Tensor) -> Tensor:
        return torch.stack([(frequencies >= start) & (frequencies <= end) for start, end in bands]).any(dim=0)

    @staticmethod
    def _validate_waveform(waveform: Tensor) -> None:
        if waveform.ndim != 2 or waveform.shape[0] != 2 or waveform.shape[1] < 2:
            raise ValueError("waveform must have shape (2, frames)")
        if not waveform.is_floating_point():
            raise ValueError("waveform must be floating point")
