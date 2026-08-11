"""Behavior tests for unsupervised downstream CVAE stages."""

from pathlib import Path

import torch

from nn.unified_trainer import (
    TorchKMeans,
    UnifiedSource,
    UnifiedTrainer,
    UnifiedTrainerConfig,
    orient_positive_cluster,
)
from physics.context import PhysicsContext


def test_torch_kmeans_orients_the_higher_anomaly_cluster_positive() -> None:
    """Pseudo-label polarity follows measured anomaly score, never centroid index."""
    embeddings = torch.tensor([[0.0, 0.0], [0.1, 0.0], [4.9, 5.0], [5.0, 5.1]])
    scores = torch.tensor([0.1, 0.2, 4.8, 5.0])
    kmeans = TorchKMeans(clusters=2, iterations=20).fit(embeddings)
    assignments = kmeans.predict(embeddings)

    positive = orient_positive_cluster(assignments, scores, clusters=2)

    assert assignments[0] == assignments[1]
    assert assignments[2] == assignments[3]
    assert assignments[0] != assignments[2]
    assert assignments[-1].item() == positive


def test_unified_trainer_saves_one_cvae_and_pseudo_label_artifact(tmp_path: Path) -> None:
    """The classifier is fitted only after the unsupervised CVAE has frozen."""
    def source(name: str, offset: float) -> UnifiedSource:
        torch.manual_seed(len(name))
        return UnifiedSource(
            name,
            torch.randn(2, 640) + offset,
            PhysicsContext(
                250.0, 500.0, 10.0, 0.002,
                torch.tensor([[100.0, 1_000.0, offset, 0.8], [0.0, 0.0, 0.0, 0.0]]),
                torch.tensor([True, False]),
            ),
        )

    checkpoint = tmp_path / "run.pt"
    result = UnifiedTrainer(
        UnifiedTrainerConfig(
            epochs=1,
            classifier_epochs=2,
            window_samples=128,
            hop_samples=64,
            latent_dim=2,
            hidden_channels=4,
            context_dim=4,
            max_modes=2,
            n_fft=32,
            spectral_hop_length=8,
            checkpoint_path=checkpoint,
            log_dir=tmp_path / "tensorboard",
            device="cpu",
        )
    ).fit([source("train-a", 0.0), source("train-b", 0.1)], [source("test-a", 1.0)])

    artifact = torch.load(checkpoint, weights_only=False)
    assert checkpoint.is_file()
    assert result.train_windows == 18
    assert result.test_windows == 9
    assert artifact["kmeans_centroids"].shape == (2, 2)
    assert artifact["classifier_state_dict"]
    assert list((tmp_path / "tensorboard").glob("events.out.tfevents.*"))
