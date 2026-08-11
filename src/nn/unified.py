"""Label-free, physics-conditioned stereo variational autoencoder."""

from dataclasses import dataclass
from math import ceil

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _FiLMBlock(nn.Module):
    def __init__(self, channels: int, context_dim: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(channels, channels, 3, padding=1)
        self.second = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm_first = nn.GroupNorm(1, channels)
        self.norm_second = nn.GroupNorm(1, channels)
        self.film = nn.Linear(context_dim, channels * 2)

    def forward(self, inputs: Tensor, context: Tensor) -> Tensor:
        hidden = F.silu(self.norm_first(self.first(inputs)))
        hidden = self.norm_second(self.second(hidden))
        scale, shift = self.film(context).chunk(2, dim=1)
        return F.silu(inputs + hidden * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1))


class PhysicsContextEncoder(nn.Module):
    """Encode fixed scalar geometry and a masked set of physical modal rows."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.scalar = nn.Sequential(nn.Linear(4, context_dim), nn.SiLU())
        self.modal = nn.Sequential(nn.Linear(4, context_dim), nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(context_dim * 2, context_dim), nn.SiLU())

    def forward(self, scalar: Tensor, modal_features: Tensor, modal_mask: Tensor) -> Tensor:
        if scalar.ndim != 2 or scalar.shape[1] != 4:
            raise ValueError("scalar context must have shape (batch, 4)")
        if modal_features.ndim != 3 or modal_features.shape[:2] != modal_mask.shape or modal_features.shape[2] != 4:
            raise ValueError("modal context and mask shapes do not match")
        if modal_mask.dtype != torch.bool or not torch.all(modal_mask.any(dim=1)):
            raise ValueError("every source requires at least one modal row")
        modal = self.modal(modal_features)
        weights = modal_mask.unsqueeze(-1).to(modal.dtype)
        pooled = (modal * weights).sum(dim=1) / weights.sum(dim=1)
        return self.combine(torch.cat((self.scalar(scalar), pooled), dim=1))


@dataclass(frozen=True, slots=True)
class CVAEOutput:
    reconstruction: Tensor
    posterior_mean: Tensor
    posterior_log_variance: Tensor
    prior_mean: Tensor
    prior_log_variance: Tensor


@dataclass(frozen=True, slots=True)
class CVAELoss:
    total: Tensor
    reconstruction: Tensor
    kl: Tensor


class UnifiedCVAE(nn.Module):
    """One CVAE for ordered stereo windows from a physics-described file."""

    def __init__(
        self,
        *,
        max_modes: int = 10,
        latent_dim: int = 16,
        hidden_channels: int = 32,
        context_dim: int = 32,
        n_fft: int = 512,
        spectral_hop_length: int = 128,
    ) -> None:
        super().__init__()
        if min(max_modes, latent_dim, hidden_channels, context_dim, n_fft, spectral_hop_length) < 1:
            raise ValueError("model dimensions must be positive")
        self.max_modes = max_modes
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.context = PhysicsContextEncoder(context_dim)
        self.n_fft = n_fft
        self.spectral_hop_length = spectral_hop_length
        self.register_buffer("spectral_window", torch.hann_window(n_fft), persistent=False)
        self.raw_stem = nn.Conv1d(2, hidden_channels, 9, stride=4, padding=4)
        self.raw_block = _FiLMBlock(hidden_channels, context_dim)
        self.spectral = nn.Sequential(nn.Linear(4, hidden_channels), nn.SiLU())
        self.temporal = nn.GRU(hidden_channels * 2 + context_dim, hidden_channels, batch_first=True)
        self.posterior = nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.SiLU())
        self.posterior_mean = nn.Linear(hidden_channels, latent_dim)
        self.posterior_log_variance = nn.Linear(hidden_channels, latent_dim)
        self.prior = nn.Linear(context_dim, latent_dim * 2)
        self.decoder_seed = nn.Linear(latent_dim + context_dim, hidden_channels * 8)
        self.decoder_up = nn.ConvTranspose1d(hidden_channels, hidden_channels, 4, stride=4)
        self.decoder_block = _FiLMBlock(hidden_channels, context_dim)
        self.reconstruction = nn.Conv1d(hidden_channels, 2, 9, padding=4)

    def forward(
        self,
        audio: Tensor,
        scalar_context: Tensor,
        modal_features: Tensor,
        modal_mask: Tensor,
    ) -> tuple[CVAEOutput, Tensor]:
        if audio.ndim != 4 or audio.shape[2] != 2 or audio.shape[-1] <= self.n_fft // 2:
            raise ValueError("audio must have shape (batch, windows, 2, frames) and support the STFT")
        batch, windows, _, frames = audio.shape
        if scalar_context.shape[0] != batch or modal_features.shape != (batch, self.max_modes, 4) or modal_mask.shape != (batch, self.max_modes):
            raise ValueError("context must describe every source and configured modal row")
        context = self.context(scalar_context, modal_features, modal_mask)
        flat_context = context.repeat_interleave(windows, dim=0)
        flat_audio = audio.reshape(batch * windows, 2, frames)
        raw = self.raw_block(F.silu(self.raw_stem(flat_audio)), flat_context)
        raw = F.adaptive_avg_pool1d(raw, 1).squeeze(-1)
        spectral = self.spectral(self._spectral_summary(flat_audio))
        temporal_input = torch.cat((raw, spectral, flat_context), dim=1).reshape(batch, windows, -1)
        temporal, state = self.temporal(temporal_input)
        output = self._decode(temporal.reshape(batch * windows, -1), flat_context, frames)
        return (
            CVAEOutput(
                output.reconstruction.reshape(batch, windows, 2, frames),
                output.posterior_mean.reshape(batch, windows, -1),
                output.posterior_log_variance.reshape(batch, windows, -1),
                output.prior_mean.reshape(batch, windows, -1),
                output.prior_log_variance.reshape(batch, windows, -1),
            ),
            state,
        )

    def _spectral_summary(self, audio: Tensor) -> Tensor:
        batch, _, frames = audio.shape
        spectra = torch.stft(
            audio.reshape(batch * 2, frames), n_fft=self.n_fft,
            hop_length=self.spectral_hop_length, window=self.spectral_window,
            return_complex=True,
        ).reshape(batch, 2, self.n_fft // 2 + 1, -1)
        power = torch.log(spectra.abs().square().clamp_min(1e-8)).mean(dim=(2, 3))
        cross = spectra[:, 0] * spectra[:, 1].conj()
        denominator = (spectra[:, 0].abs() * spectra[:, 1].abs()).clamp_min(1e-8)
        coherence = cross / denominator
        return torch.stack((power[:, 0], power[:, 1], coherence.real.mean(dim=(1, 2)), coherence.imag.mean(dim=(1, 2))), dim=1)

    def _decode(self, temporal: Tensor, context: Tensor, frames: int) -> CVAEOutput:
        posterior = self.posterior(temporal)
        mean = self.posterior_mean(posterior)
        log_variance = self.posterior_log_variance(posterior)
        prior_mean, prior_log_variance = self.prior(context).chunk(2, dim=1)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        hidden = self.decoder_seed(torch.cat((latent, context), dim=1)).reshape(-1, self.hidden_channels, 8)
        hidden = F.interpolate(hidden, size=ceil(frames / 4), mode="linear", align_corners=False)
        hidden = self.decoder_block(F.silu(self.decoder_up(hidden)), context)
        return CVAEOutput(self.reconstruction(hidden)[..., :frames], mean, log_variance, prior_mean, prior_log_variance)


def conditional_vae_loss(output: CVAEOutput, target: Tensor, *, beta: float) -> CVAELoss:
    """Return the reconstruction plus weighted diagonal conditional KL objective."""
    if beta < 0:
        raise ValueError("beta must be non-negative")
    reconstruction = F.mse_loss(output.reconstruction, target)
    posterior_variance = output.posterior_log_variance.exp()
    prior_variance = output.prior_log_variance.exp()
    kl = 0.5 * (
        output.prior_log_variance
        - output.posterior_log_variance
        + (posterior_variance + (output.posterior_mean - output.prior_mean).square()) / prior_variance
        - 1
    ).sum(dim=-1).mean()
    return CVAELoss(reconstruction + beta * kl, reconstruction, kl)
