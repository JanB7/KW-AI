"""Behavior tests for the metadata-conditioned dual-stream VAE core."""

import pytest
import torch

from src.nn.cvae import (
    BetaWarmup,
    ConditionalVAE,
    FiLMResidualBlock,
    SpectralFeatureExtractor,
    conditional_vae_loss,
    gaussian_kl_divergence,
)


def test_spectral_features_have_two_log_mel_and_two_coherence_channels() -> None:
    """Stereo waveforms produce the four-channel spectral representation."""
    extractor = SpectralFeatureExtractor(n_fft=128, hop_length=32, n_mels=16)
    raw_stereo = torch.randn((2, 2, 1_024), dtype=torch.float32)

    features = extractor(raw_stereo)

    assert features.shape == (2, 4, 16, 33)
    assert torch.isfinite(features).all()
    assert torch.max(torch.abs(features[:, 2:])) <= 1.0


def test_film_residual_output_depends_on_metadata_condition() -> None:
    """Changing metadata modulates an otherwise identical raw feature map."""
    torch.manual_seed(7)
    block = FiLMResidualBlock(channels=4, condition_dim=3)
    features = torch.ones((2, 4, 12))

    unconditioned_values = block(features, torch.zeros((2, 3)))
    conditioned_values = block(features, torch.ones((2, 3)))

    assert not torch.allclose(unconditioned_values, conditioned_values)


def test_cvae_preserves_stereo_shape_and_emits_defect_logits() -> None:
    """The dual-stream model reconstructs raw stereo and predicts each defect class."""
    model = ConditionalVAE(
        condition_dim=3,
        num_classes=5,
        latent_dim=4,
        hidden_channels=8,
        n_fft=128,
        hop_length=32,
        n_mels=16,
    )
    raw_stereo = torch.randn((2, 2, 1_024), dtype=torch.float32)
    condition = torch.randn((2, 3), dtype=torch.float32)

    output = model(raw_stereo, condition)

    assert output.reconstruction.shape == raw_stereo.shape
    assert output.posterior_mean.shape == (2, 4)
    assert output.posterior_log_variance.shape == (2, 4)
    assert output.prior_mean.shape == (2, 4)
    assert output.prior_log_variance.shape == (2, 4)
    assert output.class_logits.shape == (2, 5)


def test_cvae_decoder_uses_a_temporal_seed_not_a_repeated_constant() -> None:
    """A reconstruction must contain learnable temporal structure away from edges."""
    torch.manual_seed(3)
    model = ConditionalVAE(
        condition_dim=2,
        num_classes=2,
        latent_dim=3,
        hidden_channels=4,
        n_fft=64,
        hop_length=16,
        n_mels=8,
    )

    reconstruction = model(torch.randn(1, 2, 512), torch.zeros(1, 2)).reconstruction

    assert not torch.allclose(reconstruction[..., 100], reconstruction[..., 200])


def test_cvae_runs_paired_stereo_windows_through_unidirectional_gru() -> None:
    """Chronological stereo windows receive contextual, causal output features."""
    torch.manual_seed(11)
    model = ConditionalVAE(
        condition_dim=2,
        num_classes=3,
        latent_dim=2,
        hidden_channels=4,
        gru_hidden_dim=5,
        gru_layers=1,
        n_fft=64,
        hop_length=16,
        n_mels=8,
    )
    audio = torch.randn(1, 3, 2, 256)
    condition = torch.randn(1, 3, 2)

    output, state = model.forward_sequence(audio, condition)

    assert output.reconstruction.shape == (1, 3, 2, 256)
    assert output.class_logits.shape == (1, 3, 3)
    assert state.shape == (1, 1, 5)


def test_cvae_gru_state_continues_within_a_source_only_when_explicitly_passed() -> None:
    """The caller owns causal state and can reset it at every file boundary."""
    torch.manual_seed(13)
    model = ConditionalVAE(
        condition_dim=2,
        num_classes=2,
        latent_dim=2,
        hidden_channels=4,
        gru_hidden_dim=4,
        n_fft=64,
        hop_length=16,
        n_mels=8,
    )
    audio = torch.randn(1, 2, 2, 256)
    condition = torch.zeros(1, 2, 2)

    full, _ = model.forward_sequence(audio, condition)
    _, state = model.forward_sequence(audio[:, :1], condition[:, :1])
    continued, _ = model.forward_sequence(audio[:, 1:], condition[:, 1:], state)
    reset, _ = model.forward_sequence(audio[:, 1:], condition[:, 1:])

    torch.testing.assert_close(full.class_logits[:, 1:], continued.class_logits)
    assert not torch.allclose(continued.class_logits, reset.class_logits)


def test_gaussian_kl_compares_posterior_to_conditional_prior() -> None:
    """KL is zero for equal Gaussians and positive when posterior means differ."""
    zeros = torch.zeros((2, 3))

    equal_kl = gaussian_kl_divergence(zeros, zeros, zeros, zeros)
    shifted_kl = gaussian_kl_divergence(torch.ones_like(zeros), zeros, zeros, zeros)

    assert equal_kl.item() == pytest.approx(0.0)
    assert shifted_kl.item() == pytest.approx(1.5)


def test_combined_loss_includes_defect_classification() -> None:
    """Wrong defect logits contribute cross entropy to the trainable objective."""
    model = ConditionalVAE(
        condition_dim=2,
        num_classes=3,
        latent_dim=2,
        hidden_channels=4,
        n_fft=64,
        hop_length=16,
        n_mels=8,
    )
    raw_stereo = torch.randn((2, 2, 256), dtype=torch.float32)
    output = model(raw_stereo, torch.zeros((2, 2)))

    loss = conditional_vae_loss(
        output,
        raw_stereo,
        class_targets=torch.tensor([0, 2]),
        beta=0.25,
        classification_weight=2.0,
    )

    assert loss.total.requires_grad
    assert loss.classification.item() > 0
    assert loss.total.item() == pytest.approx(
        loss.reconstruction.item()
        + 0.25 * loss.kl.item()
        + 2.0 * loss.classification.item()
    )


def test_beta_warmup_tracks_optimizer_update_count() -> None:
    """KL beta reaches its maximum after the configured optimizer updates."""
    warmup = BetaWarmup(warmup_steps=10, max_beta=0.8)

    assert warmup(optimizer_step=0) == pytest.approx(0.0)
    assert warmup(optimizer_step=5) == pytest.approx(0.4)
    assert warmup(optimizer_step=10) == pytest.approx(0.8)
    assert warmup(optimizer_step=25) == pytest.approx(0.8)
