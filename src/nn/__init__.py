"""PyTorch components for baseline variational autoencoder training."""

from .model import VAE, vae_loss
from .trainer import StereoAudioDataset, TrainerConfig, TrainingResult, VAETrainer
from .cvae import (
    BetaWarmup,
    CVAELoss,
    CVAEOutput,
    ConditionalVAE,
    FiLMResidualBlock,
    SpectralFeatureExtractor,
    conditional_vae_loss,
    gaussian_kl_divergence,
)

__all__ = [
    "StereoAudioDataset",
    "SpectralFeatureExtractor",
    "TrainerConfig",
    "TrainingResult",
    "VAE",
    "VAETrainer",
    "BetaWarmup",
    "CVAELoss",
    "CVAEOutput",
    "ConditionalVAE",
    "FiLMResidualBlock",
    "conditional_vae_loss",
    "gaussian_kl_divergence",
    "vae_loss",
]
