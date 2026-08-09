"""Training, checkpointing, and embedding extraction for stereo WAV arrays."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

from .model import VAE, vae_loss


def _validate_stereo_batch(samples: NDArray[np.generic]) -> None:
    if samples.ndim != 3 or samples.shape[1] != 2 or samples.shape[2] < 1:
        raise ValueError("samples must have shape (N, 2, frames)")
    if samples.shape[0] < 1:
        raise ValueError("samples must contain at least one stereo item")


class StereoAudioDataset(Dataset[Tensor]):
    """Tensor dataset that retains channel-first stereo sample shape."""

    def __init__(self, samples: NDArray[np.generic]) -> None:
        array = np.asarray(samples)
        _validate_stereo_batch(array)
        self._samples = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())

    def __len__(self) -> int:
        return self._samples.shape[0]

    def __getitem__(self, index: int) -> Tensor:
        return self._samples[index]


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """Hyperparameters and runtime selection for one VAE training run."""

    latent_dim: int = 8
    hidden_dim: int = 128
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    checkpoint_path: Path = Path("artifacts/vae.pt")
    device: str | None = None

    def __post_init__(self) -> None:
        if min(self.latent_dim, self.hidden_dim, self.epochs, self.batch_size) < 1:
            raise ValueError("dimensions, epochs, and batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Summary of a completed VAE optimization run."""

    checkpoint_path: Path
    final_loss: float
    epochs: int
    device: str


class VAETrainer:
    """Train a fully connected VAE while preserving stereo arrays externally."""

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        requested_device = config.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = torch.device(requested_device)
        self.model: VAE | None = None

    @staticmethod
    def _flatten_for_model(batch: Tensor) -> Tensor:
        """Flatten channels only as a batch crosses the dense-model boundary."""
        return batch.flatten(start_dim=1)

    def train(self, samples: NDArray[np.float32]) -> TrainingResult:
        """Optimize a new VAE and save its state to the configured checkpoint."""
        dataset = StereoAudioDataset(samples)
        frames = dataset[0].shape[1]
        input_dim = 2 * frames
        self.model = VAE(
                input_dim=input_dim,
                latent_dim=self.config.latent_dim,
                hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        optimizer = Adam(self.model.parameters(), lr=self.config.learning_rate)
        loader = DataLoader(
                dataset, batch_size=self.config.batch_size, shuffle=True
        )

        final_loss = 0.0
        for _ in range(self.config.epochs):
            self.model.train()
            total_loss = 0.0
            for stereo_batch in loader:
                flattened = self._flatten_for_model(stereo_batch.to(self.device))
                optimizer.zero_grad()
                reconstruction, mean, log_variance = self.model(flattened)
                loss = vae_loss(
                        reconstruction, flattened, mean, log_variance
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.detach().item()
            final_loss = total_loss / len(dataset)

        checkpoint_path = self.config.checkpoint_path
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "input_dim"       : input_dim,
                    "latent_dim"      : self.config.latent_dim,
                    "hidden_dim"      : self.config.hidden_dim,
                    "trainer_config"  : {
                        **asdict(self.config),
                        "checkpoint_path": str(checkpoint_path),
                    },
                },
                checkpoint_path,
        )
        return TrainingResult(
                checkpoint_path=checkpoint_path,
                final_loss=final_loss,
                epochs=self.config.epochs,
                device=str(self.device),
        )

    def extract_embeddings(
            self, samples: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return deterministic latent means for channel-first stereo samples."""
        if self.model is None:
            raise RuntimeError("train the VAE before extracting embeddings")
        dataset = StereoAudioDataset(samples)
        if 2 * dataset[0].shape[1] != self.model.input_dim:
            raise ValueError("samples must use the frame count seen during training")

        loader = DataLoader(
                dataset, batch_size=self.config.batch_size, shuffle=False
        )
        embedding_batches: list[NDArray[np.float32]] = []
        self.model.eval()
        with torch.no_grad():
            for stereo_batch in loader:
                flattened = self._flatten_for_model(stereo_batch.to(self.device))
                mean, _ = self.model.encode(flattened)
                embedding_batches.append(
                        mean.cpu().numpy().astype(np.float32, copy=False)
                )
        return np.concatenate(embedding_batches, axis=0)
