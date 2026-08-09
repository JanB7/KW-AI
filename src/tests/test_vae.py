"""Behavior tests for the baseline stereo variational autoencoder."""

from pathlib import Path

import numpy as np
import pytest
import torch

from nn.model import VAE, vae_loss
from nn.trainer import StereoAudioDataset, TrainerConfig, VAETrainer


def test_vae_returns_reconstruction_and_latent_statistics() -> None:
    """The fully connected VAE reconstructs each flattened stereo sample."""
    model = VAE(input_dim=8, latent_dim=3, hidden_dim=4)

    reconstruction, mean, log_variance = model(torch.zeros((2, 8)))

    assert reconstruction.shape == (2, 8)
    assert mean.shape == log_variance.shape == (2, 3)


def test_vae_loss_includes_reconstruction_and_kl_terms() -> None:
    """Loss penalizes both a wrong reconstruction and a non-unit latent posterior."""
    reconstruction = torch.tensor([[1.0, 0.0]])
    target = torch.zeros((1, 2))
    mean = torch.tensor([[1.0]])
    log_variance = torch.zeros((1, 1))

    loss = vae_loss(reconstruction, target, mean, log_variance)

    assert loss.item() == pytest.approx(1.5)


def test_stereo_dataset_preserves_channel_first_shape() -> None:
    """Data loading retains corresponding left/right channel frame positions."""
    samples = np.zeros((3, 2, 4), dtype=np.float32)

    dataset = StereoAudioDataset(samples)

    assert dataset[0].shape == (2, 4)


def test_trainer_saves_checkpoint_and_extracts_latent_means() -> None:
    """Training stereo arrays produces a reusable checkpoint and one embedding per file."""
    samples = np.array(
        [
            [[0.0, 0.1, 0.2, 0.3], [0.3, 0.2, 0.1, 0.0]],
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            [[-0.1, -0.2, -0.3, -0.4], [-0.4, -0.3, -0.2, -0.1]],
        ],
        dtype=np.float32,
    )
    checkpoint_path = Path("src/tests/.runtime/vae.pt")
    trainer = VAETrainer(
        TrainerConfig(
            latent_dim=2,
            hidden_dim=6,
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            checkpoint_path=checkpoint_path,
            device="cpu",
        )
    )

    try:
        result = trainer.train(samples)
        embeddings = trainer.extract_embeddings(samples)

        assert result.checkpoint_path == checkpoint_path
        assert result.epochs == 1
        assert np.isfinite(result.final_loss)
        assert checkpoint_path.is_file()
        assert trainer.model is not None
        assert trainer.model.input_dim == 8
        assert embeddings.shape == (3, 2)
        assert embeddings.dtype == np.float32
    finally:
        checkpoint_path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "samples",
    [
        np.zeros((2, 4), dtype=np.float32),
        np.zeros((2, 1, 4), dtype=np.float32),
        np.zeros((2, 3, 4), dtype=np.float32),
    ],
)
def test_trainer_rejects_arrays_that_are_not_batched_stereo(
    samples: np.ndarray,
) -> None:
    """A mono or ambiguously shaped batch cannot enter stereo VAE training."""
    trainer = VAETrainer(
        TrainerConfig(epochs=1, batch_size=1, checkpoint_path=Path("unused.pt"))
    )

    with pytest.raises(ValueError, match=r"\(N, 2, frames\)"):
        trainer.train(samples)


def test_extract_embeddings_requires_a_trained_model() -> None:
    """Embedding extraction reports misuse instead of constructing random latents."""
    trainer = VAETrainer(TrainerConfig())

    with pytest.raises(RuntimeError, match="train"):
        trainer.extract_embeddings(np.zeros((1, 2, 4), dtype=np.float32))
