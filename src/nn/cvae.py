"""Metadata-conditioned dual-stream variational autoencoder components."""

from dataclasses import dataclass

import torch
import torchaudio
from torch import nn, Tensor
from torch.nn import functional as F


class SpectralFeatureExtractor(nn.Module):
    """Derive stereo log-mel and complex-coherence feature channels."""

    def __init__(
            self,
            sample_rate: int = 48_000,
            n_fft: int = 512,
            hop_length: int = 128,
            n_mels: int = 64,
            epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        if sample_rate != 48_000:
            raise ValueError("spectral features require 48 kHz audio")
        if n_fft < 2 or hop_length < 1 or n_mels < 1:
            raise ValueError("spectral dimensions must be positive")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.epsilon = epsilon
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer(
                "mel_filterbank",
                torchaudio.functional.melscale_fbanks(
                        n_freqs=n_fft // 2 + 1,
                        f_min=0.0,
                        f_max=float(sample_rate // 2),
                        n_mels=n_mels,
                        sample_rate=sample_rate,
                        norm="slaney",
                        mel_scale="slaney",
                ),
                persistent=False,
        )

    def forward(self, raw_stereo: Tensor) -> Tensor:
        """Return ``(N, 4, mel, time)`` log-mel/coherence features."""
        _validate_raw_stereo(raw_stereo)
        batch_size, _, frame_count = raw_stereo.shape
        if frame_count <= self.n_fft // 2:
            raise ValueError("raw stereo windows are too short for the configured FFT")

        spectra = torch.stft(
                raw_stereo.reshape(batch_size * 2, frame_count),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                center=True,
                return_complex=True,
        ).reshape(batch_size, 2, self.n_fft // 2 + 1, -1)

        power = spectra.abs().square()
        mel_power = torch.einsum("ncft,fm->ncmt", power, self.mel_filterbank)
        log_mel = torch.log(mel_power.clamp_min(self.epsilon))

        cross_spectrum = spectra[:, 0] * spectra[:, 1].conj()
        mel_cross_real = torch.einsum(
                "nft,fm->nmt", cross_spectrum.real, self.mel_filterbank
        )
        mel_cross_imag = torch.einsum(
                "nft,fm->nmt", cross_spectrum.imag, self.mel_filterbank
        )
        coherence_denominator = torch.sqrt(
                mel_power[:, 0] * mel_power[:, 1]
        ).clamp_min(self.epsilon)
        coherence_real = (mel_cross_real / coherence_denominator).clamp(-1.0, 1.0)
        coherence_imag = (mel_cross_imag / coherence_denominator).clamp(-1.0, 1.0)

        return torch.stack(
                (log_mel[:, 0], log_mel[:, 1], coherence_real, coherence_imag),
                dim=1,
        )


class FiLMResidualBlock(nn.Module):
    """One-dimensional residual block modulated by metadata features."""

    def __init__(self, channels: int, condition_dim: int) -> None:
        super().__init__()
        if channels < 1 or condition_dim < 1:
            raise ValueError("channels and condition_dim must be positive")
        self.convolution_1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.convolution_2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.normalization_1 = nn.GroupNorm(1, channels)
        self.normalization_2 = nn.GroupNorm(1, channels)
        self.film = nn.Linear(condition_dim, channels * 2)

    def forward(self, inputs: Tensor, condition: Tensor) -> Tensor:
        """Apply residual convolutions with condition-derived scale and shift."""
        _validate_condition(condition, inputs.shape[0], self.film.in_features)
        hidden = F.silu(self.normalization_1(self.convolution_1(inputs)))
        hidden = self.normalization_2(self.convolution_2(hidden))
        scale, shift = self.film(condition).chunk(2, dim=1)
        hidden = hidden * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        return F.silu(inputs + hidden)


class _FiLMResidualBlock2d(nn.Module):
    """Two-dimensional counterpart used by the spectral encoder."""

    def __init__(self, channels: int, condition_dim: int) -> None:
        super().__init__()
        self.convolution_1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.convolution_2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.normalization_1 = nn.GroupNorm(1, channels)
        self.normalization_2 = nn.GroupNorm(1, channels)
        self.film = nn.Linear(condition_dim, channels * 2)

    def forward(self, inputs: Tensor, condition: Tensor) -> Tensor:
        hidden = F.silu(self.normalization_1(self.convolution_1(inputs)))
        hidden = self.normalization_2(self.convolution_2(hidden))
        scale, shift = self.film(condition).chunk(2, dim=1)
        hidden = hidden * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.silu(inputs + hidden)


@dataclass(frozen=True, slots=True)
class CVAEOutput:
    """All tensors required by reconstruction, KL, and classification losses."""

    reconstruction: Tensor
    posterior_mean: Tensor
    posterior_log_variance: Tensor
    prior_mean: Tensor
    prior_log_variance: Tensor
    class_logits: Tensor


class ConditionalVAE(nn.Module):
    """Tunable cVAE whose decoder upsamples a learned temporal seed."""

    def __init__(
            self,
            condition_dim: int,
            num_classes: int,
            latent_dim: int = 16,
            hidden_channels: int = 32,
            sample_rate: int = 48_000,
            n_fft: int = 512,
            hop_length: int = 128,
            n_mels: int = 64,
            metadata_layers: int = 2,
            encoder_layers: int = 2,
            decoder_layers: int = 2,
        film_placement: str = "all",
        condition_balance: float = 1.0,
        fusion: str = "concat",
        gru_hidden_dim: int | None = None,
        gru_layers: int = 1,
    ) -> None:
        super().__init__()
        if min(condition_dim, num_classes, latent_dim, hidden_channels) < 1:
            raise ValueError("model dimensions and class count must be positive")
        if min(metadata_layers, encoder_layers, decoder_layers, gru_layers) < 1:
            raise ValueError("layer counts must be positive")
        if film_placement not in {"all", "encoder", "decoder"}:
            raise ValueError("film_placement must be all, encoder, or decoder")
        if fusion not in {"concat", "gated"} or condition_balance <= 0:
            raise ValueError("fusion and condition balance are invalid")
        self.condition_dim = condition_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.decoder_layers = decoder_layers
        self.film_placement = film_placement
        self.condition_balance = condition_balance
        self.fusion = fusion
        self.gru_hidden_dim = gru_hidden_dim or hidden_channels

        self.spectral_features = SpectralFeatureExtractor(sample_rate, n_fft, hop_length, n_mels)
        metadata: list[nn.Module] = []
        input_dim = condition_dim
        for _ in range(metadata_layers):
            metadata.extend((nn.Linear(input_dim, hidden_channels), nn.SiLU()))
            input_dim = hidden_channels
        self.metadata_encoder = nn.Sequential(*metadata)

        self.raw_stem = nn.Conv1d(2, hidden_channels, kernel_size=9, stride=4, padding=4)
        self.raw_blocks = nn.ModuleList(
                FiLMResidualBlock(hidden_channels, hidden_channels) for _ in range(encoder_layers)
        )
        self.raw_downsamples = nn.ModuleList(
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, stride=4, padding=2)
                for _ in range(encoder_layers - 1)
        )
        self.spectral_stem = nn.Conv2d(4, hidden_channels, kernel_size=3, stride=2, padding=1)
        self.spectral_blocks = nn.ModuleList(
                _FiLMResidualBlock2d(hidden_channels, hidden_channels) for _ in range(encoder_layers)
        )
        self.spectral_downsamples = nn.ModuleList(
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1)
                for _ in range(encoder_layers - 1)
        )
        self.fusion_gate = nn.Linear(hidden_channels, 2)
        joint_dim = hidden_channels * 3
        self.temporal_gru = nn.GRU(
            joint_dim, self.gru_hidden_dim, num_layers=gru_layers, batch_first=True
        )
        self.posterior_hidden = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, hidden_channels * 2), nn.SiLU()
        )
        self.posterior_mean = nn.Linear(hidden_channels * 2, latent_dim)
        self.posterior_log_variance = nn.Linear(hidden_channels * 2, latent_dim)
        self.prior = nn.Linear(hidden_channels, latent_dim * 2)

        self.decoder_seed_length = 8
        self.decoder_seed = nn.Linear(latent_dim + hidden_channels, hidden_channels * self.decoder_seed_length)
        self.decoder_upsamples = nn.ModuleList(
                nn.ConvTranspose1d(hidden_channels, hidden_channels, kernel_size=4, stride=4)
                for _ in range(decoder_layers)
        )
        self.decoder_blocks = nn.ModuleList(
                FiLMResidualBlock(hidden_channels, hidden_channels) for _ in range(decoder_layers)
        )
        self.reconstruction_head = nn.Conv1d(hidden_channels, 2, kernel_size=9, padding=4)
        self.defect_head = nn.Sequential(
                nn.Linear(latent_dim + hidden_channels, hidden_channels), nn.SiLU(), nn.Linear(hidden_channels, num_classes)
        )

    @staticmethod
    def reparameterize(mean: Tensor, log_variance: Tensor) -> Tensor:
        standard_deviation = torch.exp(0.5 * log_variance)
        return mean + torch.randn_like(standard_deviation) * standard_deviation

    def forward(self, raw_stereo: Tensor, condition: Tensor) -> CVAEOutput:
        """Infer ``q(z|x,c)``, ``p(z|c)``, reconstruction, and defect logits."""
        output, _ = self.forward_sequence(raw_stereo.unsqueeze(1), condition.unsqueeze(1))
        return CVAEOutput(
            reconstruction=output.reconstruction[:, 0],
            posterior_mean=output.posterior_mean[:, 0],
            posterior_log_variance=output.posterior_log_variance[:, 0],
            prior_mean=output.prior_mean[:, 0],
            prior_log_variance=output.prior_log_variance[:, 0],
            class_logits=output.class_logits[:, 0],
        )

    def forward_sequence(
        self, raw_stereo: Tensor, condition: Tensor, hidden_state: Tensor | None = None
    ) -> tuple[CVAEOutput, Tensor]:
        """Process chronological windows from one source through causal GRU state."""
        if raw_stereo.ndim != 4 or raw_stereo.shape[2] != 2:
            raise ValueError("raw_stereo must have shape (batch, windows, 2, frames)")
        batch_size, window_count, _, frame_count = raw_stereo.shape
        if window_count < 1:
            raise ValueError("raw_stereo must include at least one window")
        if condition.shape != (batch_size, window_count, self.condition_dim):
            raise ValueError("condition must match batch, windows, and condition dimension")
        if not raw_stereo.is_floating_point() or not condition.is_floating_point():
            raise ValueError("audio and condition tensors must be floating-point")
        flattened_audio = raw_stereo.reshape(batch_size * window_count, 2, frame_count)
        flattened_condition = condition.reshape(batch_size * window_count, self.condition_dim)
        joint, condition_features, decoder_condition = self._encode_windows(
            flattened_audio, flattened_condition
        )
        context, final_state = self.temporal_gru(
            joint.reshape(batch_size, window_count, -1), hidden_state
        )
        output = self._decode_context(
            context.reshape(batch_size * window_count, -1),
            condition_features,
            decoder_condition,
            frame_count,
        )
        return (
            CVAEOutput(
                reconstruction=output.reconstruction.reshape(batch_size, window_count, 2, frame_count),
                posterior_mean=output.posterior_mean.reshape(batch_size, window_count, -1),
                posterior_log_variance=output.posterior_log_variance.reshape(batch_size, window_count, -1),
                prior_mean=output.prior_mean.reshape(batch_size, window_count, -1),
                prior_log_variance=output.prior_log_variance.reshape(batch_size, window_count, -1),
                class_logits=output.class_logits.reshape(batch_size, window_count, -1),
            ),
            final_state,
        )

    def _encode_windows(
        self, raw_stereo: Tensor, condition: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        _validate_raw_stereo(raw_stereo)
        _validate_condition(condition, raw_stereo.shape[0], self.condition_dim)
        condition_features = self.metadata_encoder(condition) * self.condition_balance
        encoder_condition = condition_features if self.film_placement in {"all", "encoder"} else torch.zeros_like(condition_features)
        decoder_condition = condition_features if self.film_placement in {"all", "decoder"} else torch.zeros_like(condition_features)

        raw_features = F.silu(self.raw_stem(raw_stereo))
        for index, block in enumerate(self.raw_blocks):
            raw_features = block(raw_features, encoder_condition)
            if index < len(self.raw_downsamples):
                raw_features = F.silu(self.raw_downsamples[index](raw_features))
        raw_summary = F.adaptive_avg_pool1d(raw_features, 1).squeeze(-1)

        spectral_features = self.spectral_features(raw_stereo)
        spectral_hidden = F.silu(self.spectral_stem(spectral_features))
        for index, block in enumerate(self.spectral_blocks):
            spectral_hidden = block(spectral_hidden, encoder_condition)
            if index < len(self.spectral_downsamples):
                spectral_hidden = F.silu(self.spectral_downsamples[index](spectral_hidden))
        spectral_summary = F.adaptive_avg_pool2d(spectral_hidden, 1).flatten(1)

        if self.fusion == "gated":
            gate = self.fusion_gate(condition_features).softmax(dim=1)
            raw_summary = raw_summary * gate[:, :1]
            spectral_summary = spectral_summary * gate[:, 1:]
        return torch.cat((raw_summary, spectral_summary, condition_features), dim=1), condition_features, decoder_condition

    def _decode_context(
        self, context: Tensor, condition_features: Tensor, decoder_condition: Tensor, frame_count: int
    ) -> CVAEOutput:
        posterior_hidden = self.posterior_hidden(context)
        posterior_mean = self.posterior_mean(posterior_hidden)
        posterior_log_variance = self.posterior_log_variance(posterior_hidden)
        prior_mean, prior_log_variance = self.prior(condition_features).chunk(2, dim=1)
        latent = self.reparameterize(posterior_mean, posterior_log_variance)

        decoder_hidden = self.decoder_seed(torch.cat((latent, condition_features), dim=1)).reshape(
                context.shape[0], self.hidden_channels, self.decoder_seed_length
        )
        decoder_hidden = F.interpolate(
                decoder_hidden,
                size=max(1, -(-frame_count // (4 ** self.decoder_layers))),
                mode="linear",
                align_corners=False,
        )
        for upsample, block in zip(self.decoder_upsamples, self.decoder_blocks, strict=True):
            decoder_hidden = block(F.silu(upsample(decoder_hidden)), decoder_condition)
        reconstruction = self.reconstruction_head(decoder_hidden)[..., :frame_count]
        class_logits = self.defect_head(
                torch.cat((posterior_mean, condition_features), dim=1)
        )
        return CVAEOutput(
                reconstruction=reconstruction,
                posterior_mean=posterior_mean,
                posterior_log_variance=posterior_log_variance,
                prior_mean=prior_mean,
                prior_log_variance=prior_log_variance,
                class_logits=class_logits,
        )


def gaussian_kl_divergence(
        posterior_mean: Tensor,
        posterior_log_variance: Tensor,
        prior_mean: Tensor,
        prior_log_variance: Tensor,
) -> Tensor:
    """Return mean KL divergence from diagonal ``q`` to conditional ``p``."""
    posterior_variance = posterior_log_variance.exp()
    prior_variance = prior_log_variance.exp()
    per_dimension = (
            prior_log_variance
            - posterior_log_variance
            + (posterior_variance + (posterior_mean - prior_mean).square())
            / prior_variance
            - 1.0
    )
    return 0.5 * per_dimension.sum(dim=-1).mean()


@dataclass(frozen=True, slots=True)
class CVAELoss:
    """Named components of the combined cVAE objective."""

    total: Tensor
    reconstruction: Tensor
    kl: Tensor
    classification: Tensor


def conditional_vae_loss(
        output: CVAEOutput,
        target: Tensor,
        class_targets: Tensor | None = None,
        beta: float = 1.0,
        classification_weight: float = 1.0,
        class_weights: Tensor | None = None,
) -> CVAELoss:
    """Combine raw reconstruction, conditional KL, and optional defect loss."""
    if beta < 0 or classification_weight < 0:
        raise ValueError("loss weights cannot be negative")
    reconstruction = F.mse_loss(output.reconstruction, target)
    kl = gaussian_kl_divergence(
            output.posterior_mean,
            output.posterior_log_variance,
            output.prior_mean,
            output.prior_log_variance,
    )
    if class_targets is None:
        classification = output.class_logits.sum() * 0.0
    else:
        classification = F.cross_entropy(
            output.class_logits.movedim(-1, 1), class_targets, weight=class_weights
        )
    total = reconstruction + beta * kl + classification_weight * classification
    return CVAELoss(total, reconstruction, kl, classification)


@dataclass(frozen=True, slots=True)
class BetaWarmup:
    """Linearly schedule KL weight by completed optimizer update count."""

    warmup_steps: int
    max_beta: float = 1.0

    def __post_init__(self) -> None:
        if self.warmup_steps < 0 or self.max_beta < 0:
            raise ValueError("warmup_steps and max_beta cannot be negative")

    def __call__(self, optimizer_step: int) -> float:
        if optimizer_step < 0:
            raise ValueError("optimizer_step cannot be negative")
        if self.warmup_steps == 0:
            return self.max_beta
        progress = min(optimizer_step / self.warmup_steps, 1.0)
        return self.max_beta * progress


def _validate_raw_stereo(raw_stereo: Tensor) -> None:
    if raw_stereo.ndim != 3 or raw_stereo.shape[1] != 2:
        raise ValueError("raw_stereo must have shape (N, 2, frames)")
    if raw_stereo.shape[0] < 1 or raw_stereo.shape[2] < 1:
        raise ValueError("raw_stereo must contain at least one nonempty sample")
    if not raw_stereo.is_floating_point():
        raise ValueError("raw_stereo must contain floating-point samples")


def _validate_condition(
        condition: Tensor, batch_size: int, condition_dim: int
) -> None:
    if condition.ndim != 2 or condition.shape != (batch_size, condition_dim):
        raise ValueError(
                f"condition must have shape ({batch_size}, {condition_dim})"
        )
    if not condition.is_floating_point():
        raise ValueError("condition must contain floating-point values")
