"""Behavior tests for the label-free physics-conditioned VAE."""

import torch

from nn.unified import UnifiedCVAE, conditional_vae_loss


def test_cvae_reconstructs_window_sequences_from_masked_physics_context() -> None:
    """The CVAE keeps stereo/time shape and has no classification output."""
    model = UnifiedCVAE(
        max_modes=3,
        latent_dim=4,
        hidden_channels=8,
        context_dim=8,
        n_fft=64,
        spectral_hop_length=16,
    )
    audio = torch.randn(2, 3, 2, 256)
    scalar_context = torch.tensor([[250.0, 0.002, 500.0, 10.0], [260.0, 0.003, 500.0, 10.0]])
    modal_features = torch.tensor(
        [
            [[100.0, 1000.0, -2.0, 0.8], [1000.0, 3000.0, 1.0, 0.7], [0.0, 0.0, 0.0, 0.0]],
            [[100.0, 1000.0, -1.0, 0.9], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )
    modal_mask = torch.tensor([[True, True, False], [True, False, False]])

    output, state = model(audio, scalar_context, modal_features, modal_mask)
    loss = conditional_vae_loss(output, audio, beta=0.1)

    assert output.reconstruction.shape == audio.shape
    assert output.posterior_mean.shape == (2, 3, 4)
    assert output.prior_mean.shape == (2, 3, 4)
    assert state.shape == (1, 2, 8)
    assert loss.total.requires_grad
    assert not hasattr(output, "class_logits")
