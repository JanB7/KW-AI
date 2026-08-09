"""Small fully connected variational autoencoder."""

import torch
from torch import nn, Tensor
from torch.nn import functional as F


class VAE(nn.Module):
    """A baseline VAE."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        if min(input_dim, latent_dim, hidden_dim) < 1:
            raise ValueError("VAE dimensions must be positive")

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mean_layer = nn.Linear(hidden_dim, latent_dim)
        self.log_variance_layer = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim), )

    def encode(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Return the Gaussian posterior parameters for flattened inputs."""
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError(f"inputs must have shape (N, {self.input_dim}) at the model boundary")
        hidden = self.encoder(inputs)
        return self.mean_layer(hidden), self.log_variance_layer(hidden)

    @staticmethod
    def reparameterize(mean: Tensor, log_variance: Tensor) -> Tensor:
        """Sample differentiably from the encoded Gaussian posterior."""
        standard_deviation = torch.exp(0.5 * log_variance)
        return mean + torch.randn_like(standard_deviation) * standard_deviation

    def decode(self, latent: Tensor) -> Tensor:
        """Decode latent samples into flattened stereo reconstructions."""
        return self.decoder(latent)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Reconstruct inputs and return their latent posterior statistics."""
        mean, log_variance = self.encode(inputs)
        latent = self.reparameterize(mean, log_variance)
        return self.decode(latent), mean, log_variance


def vae_loss(reconstruction: Tensor, target: Tensor, mean: Tensor, log_variance: Tensor) -> Tensor:
    """Return summed reconstruction error plus KL divergence for one batch."""
    reconstruction_loss = F.mse_loss(reconstruction, target, reduction="sum")
    kl_divergence = -0.5 * torch.sum(1 + log_variance - mean.pow(2) - log_variance.exp())
    return reconstruction_loss + kl_divergence
