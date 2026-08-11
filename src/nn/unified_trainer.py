"""Training for the one unsupervised CVAE and its downstream pseudo-label head."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter

from physics.context import PhysicsContext

from .unified import CVAEOutput, UnifiedCVAE, conditional_vae_loss


@dataclass(slots=True)
class TorchKMeans:
    """Small deterministic K-Means implementation for latent embeddings."""

    clusters: int = 2
    iterations: int = 50
    centroids: Tensor | None = None

    def fit(self, embeddings: Tensor) -> "TorchKMeans":
        if embeddings.ndim != 2 or embeddings.shape[0] < self.clusters:
            raise ValueError("embeddings must contain at least one row per cluster")
        if self.clusters < 2 or self.iterations < 1:
            raise ValueError("clusters and iterations must be positive")
        indices = torch.linspace(0, embeddings.shape[0] - 1, self.clusters, device=embeddings.device).long()
        centroids = embeddings[indices].clone()
        for _ in range(self.iterations):
            assignment = torch.cdist(embeddings, centroids).argmin(dim=1)
            updated = torch.stack(
                [embeddings[assignment == cluster].mean(dim=0) if torch.any(assignment == cluster) else centroids[cluster] for cluster in range(self.clusters)]
            )
            if torch.allclose(updated, centroids):
                break
            centroids = updated
        self.centroids = centroids
        return self

    def predict(self, embeddings: Tensor) -> Tensor:
        if self.centroids is None:
            raise RuntimeError("fit K-Means before prediction")
        return torch.cdist(embeddings, self.centroids).argmin(dim=1)


def orient_positive_cluster(assignments: Tensor, anomaly_scores: Tensor, *, clusters: int) -> int:
    """Choose the cluster with the highest mean anomaly score as BCE positive."""
    if assignments.ndim != 1 or assignments.shape != anomaly_scores.shape:
        raise ValueError("assignments and scores must have matching one-dimensional shapes")
    means = torch.stack(
        [anomaly_scores[assignments == cluster].mean() for cluster in range(clusters)]
    )
    if torch.any(torch.isnan(means)):
        raise ValueError("each cluster requires an assigned anomaly score")
    return int(means.argmax().item())


@dataclass(frozen=True, slots=True)
class UnifiedSource:
    source_id: str
    audio: Tensor
    context: PhysicsContext


@dataclass(frozen=True, slots=True)
class UnifiedTrainerConfig:
    epochs: int = 10
    classifier_epochs: int = 10
    learning_rate: float = 1e-3
    classifier_learning_rate: float = 1e-3
    window_samples: int = 4_800
    hop_samples: int = 1_200
    max_modes: int = 10
    latent_dim: int = 16
    hidden_channels: int = 32
    context_dim: int = 32
    n_fft: int = 512
    spectral_hop_length: int = 128
    beta_warmup_fraction: float = 0.2
    max_beta: float = 1.0
    checkpoint_path: Path = Path("artifacts/cvae.pt")
    log_dir: Path = Path("artifacts/tensorboard")
    device: str = "cpu"
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.epochs, self.classifier_epochs, self.window_samples, self.hop_samples, self.max_modes, self.latent_dim, self.hidden_channels, self.context_dim, self.n_fft, self.spectral_hop_length) < 1:
            raise ValueError("training dimensions must be positive")
        if self.hop_samples > self.window_samples or self.window_samples <= self.n_fft // 2:
            raise ValueError("window configuration cannot exceed or underflow spectral settings")
        if min(self.learning_rate, self.classifier_learning_rate) <= 0 or not 0 <= self.beta_warmup_fraction <= 1 or self.max_beta < 0:
            raise ValueError("training rates and beta configuration are invalid")
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        object.__setattr__(self, "log_dir", Path(self.log_dir))


@dataclass(frozen=True, slots=True)
class UnifiedTrainingResult:
    checkpoint_path: Path
    train_windows: int
    test_windows: int
    test_anomaly_mean: float
    classifier_test_agreement: float


@dataclass(frozen=True, slots=True)
class _Normalization:
    scalar_mean: Tensor
    scalar_std: Tensor
    modal_mean: Tensor
    modal_std: Tensor

    @classmethod
    def fit(cls, sources: Sequence[UnifiedSource]) -> "_Normalization":
        scalar = torch.tensor(
            [[s.context.sensor_distance_m, s.context.tau_hat_seconds, s.context.diameter_mm, s.context.thickness_mm] for s in sources],
            dtype=torch.float32,
        )
        active_modal = torch.cat(
            [s.context.modal_features[s.context.modal_mask] for s in sources], dim=0
        ).float()
        return cls(scalar.mean(0), _std(scalar), active_modal.mean(0), _std(active_modal))

    def tensors(self, context: PhysicsContext, max_modes: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        scalar = torch.tensor(
            [context.sensor_distance_m, context.tau_hat_seconds, context.diameter_mm, context.thickness_mm], dtype=torch.float32
        )
        count = int(context.modal_mask.sum().item())
        modal = torch.zeros((max_modes, 4), dtype=torch.float32)
        mask = torch.zeros(max_modes, dtype=torch.bool)
        modal[:count] = (context.modal_features[:count].float() - self.modal_mean) / self.modal_std
        mask[:count] = True
        return ((scalar - self.scalar_mean).to(device), modal.to(device), mask.to(device))

    def artifact(self) -> dict[str, list[float]]:
        return {
            "scalar_mean": self.scalar_mean.tolist(), "scalar_std": self.scalar_std.tolist(),
            "modal_mean": self.modal_mean.tolist(), "modal_std": self.modal_std.tolist(),
        }


@dataclass(frozen=True, slots=True)
class _Evaluation:
    embeddings: Tensor
    reconstruction: Tensor
    kl: Tensor


class UnifiedTrainer:
    """Fit the CVAE before attaching Torch K-Means and a frozen-encoder classifier."""

    def __init__(self, config: UnifiedTrainerConfig) -> None:
        self.config = config
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.device = torch.device(config.device)

    def fit(self, training_sources: Sequence[UnifiedSource], test_sources: Sequence[UnifiedSource]) -> UnifiedTrainingResult:
        if len(training_sources) < 2 or not test_sources:
            raise ValueError("the file-disjoint 80/20 split requires two training files and one test file")
        torch.manual_seed(self.config.seed)
        normalization = _Normalization.fit(training_sources)
        model = UnifiedCVAE(
            max_modes=self.config.max_modes, latent_dim=self.config.latent_dim,
            hidden_channels=self.config.hidden_channels, context_dim=self.config.context_dim,
            n_fft=self.config.n_fft, spectral_hop_length=self.config.spectral_hop_length,
        ).to(self.device)
        optimizer = Adam(model.parameters(), lr=self.config.learning_rate)
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(self.config.log_dir))
        steps = 0
        warmup_steps = max(1, round(self.config.epochs * len(training_sources) * self.config.beta_warmup_fraction))
        try:
            for epoch in range(self.config.epochs):
                model.train()
                total = reconstruction = kl = 0.0
                for source in training_sources:
                    audio, scalar, modal, mask = self._model_inputs(source, normalization)
                    optimizer.zero_grad()
                    output, _ = model(audio, scalar, modal, mask)
                    loss = conditional_vae_loss(output, audio, beta=min(self.config.max_beta, self.config.max_beta * steps / warmup_steps))
                    loss.total.backward()
                    optimizer.step()
                    total += loss.total.detach().item()
                    reconstruction += loss.reconstruction.detach().item()
                    kl += loss.kl.detach().item()
                    steps += 1
                writer.add_scalar("CVAE/train_loss", total / len(training_sources), epoch)
                writer.add_scalar("CVAE/train_reconstruction", reconstruction / len(training_sources), epoch)
                writer.add_scalar("CVAE/train_kl", kl / len(training_sources), epoch)

            train = self._evaluate(model, training_sources, normalization)
            test = self._evaluate(model, test_sources, normalization)
            anomaly = _AnomalyScore.fit(train)
            train_scores = anomaly.score(train)
            test_scores = anomaly.score(test)
            kmeans = TorchKMeans().fit(train.embeddings)
            train_clusters = kmeans.predict(train.embeddings)
            positive = orient_positive_cluster(train_clusters, train_scores, clusters=2)
            classifier, classifier_loss = self._fit_classifier(train.embeddings, train_clusters == positive)
            test_clusters = kmeans.predict(test.embeddings)
            expected = test_clusters == positive
            with torch.no_grad():
                predicted = classifier(test.embeddings.to(self.device)).squeeze(1).sigmoid().cpu() >= 0.5
            agreement = float((predicted == expected).float().mean().item())
            writer.add_histogram("Latent/train", train.embeddings, 0)
            writer.add_scalar("Anomaly/train_mean", train_scores.mean().item(), 0)
            writer.add_scalar("Anomaly/test_mean", test_scores.mean().item(), 0)
            writer.add_scalar("KMeans/positive_cluster", positive, 0)
            writer.add_scalar("Classifier/train_bce", classifier_loss, 0)
            writer.add_scalar("Classifier/test_agreement", agreement, 0)
            self._save(model, normalization, anomaly, kmeans, positive, classifier, train, test, agreement)
            return UnifiedTrainingResult(
                self.config.checkpoint_path, train.embeddings.shape[0], test.embeddings.shape[0],
                float(test_scores.mean().item()), agreement,
            )
        finally:
            writer.flush()
            writer.close()

    def _model_inputs(self, source: UnifiedSource, normalization: _Normalization) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        audio = _windows(source.audio, self.config.window_samples, self.config.hop_samples).to(self.device).unsqueeze(0)
        scalar, modal, mask = normalization.tensors(source.context, self.config.max_modes, self.device)
        return audio, scalar.unsqueeze(0), modal.unsqueeze(0), mask.unsqueeze(0)

    def _evaluate(self, model: UnifiedCVAE, sources: Sequence[UnifiedSource], normalization: _Normalization) -> _Evaluation:
        embeddings: list[Tensor] = []
        reconstruction: list[Tensor] = []
        kl: list[Tensor] = []
        model.eval()
        with torch.no_grad():
            for source in sources:
                audio, scalar, modal, mask = self._model_inputs(source, normalization)
                output, _ = model(audio, scalar, modal, mask)
                embeddings.append(output.posterior_mean[0].cpu())
                reconstruction.append((output.reconstruction[0] - audio[0]).square().mean(dim=(1, 2)).cpu())
                kl.append(_per_window_kl(output)[0].cpu())
        return _Evaluation(torch.cat(embeddings), torch.cat(reconstruction), torch.cat(kl))

    def _fit_classifier(self, embeddings: Tensor, targets: Tensor) -> tuple[torch.nn.Linear, float]:
        classifier = torch.nn.Linear(self.config.latent_dim, 1).to(self.device)
        optimizer = Adam(classifier.parameters(), lr=self.config.classifier_learning_rate)
        features = embeddings.to(self.device)
        labels = targets.float().to(self.device)
        loss = torch.tensor(0.0, device=self.device)
        for _ in range(self.config.classifier_epochs):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(classifier(features).squeeze(1), labels)
            loss.backward()
            optimizer.step()
        return classifier, float(loss.detach().item())

    def _save(self, model: UnifiedCVAE, normalization: _Normalization, anomaly: "_AnomalyScore", kmeans: TorchKMeans, positive: int, classifier: torch.nn.Linear, train: _Evaluation, test: _Evaluation, agreement: float) -> None:
        self.config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        config = asdict(self.config)
        config["checkpoint_path"] = str(self.config.checkpoint_path)
        config["log_dir"] = str(self.config.log_dir)
        torch.save({
            "model_state_dict": model.state_dict(), "config": config,
            "normalization": normalization.artifact(), "anomaly": anomaly.artifact(),
            "kmeans_centroids": kmeans.centroids.cpu(), "positive_cluster": positive,
            "classifier_state_dict": classifier.state_dict(),
            "train_windows": train.embeddings.shape[0], "test_windows": test.embeddings.shape[0],
            "classifier_test_agreement": agreement,
        }, self.config.checkpoint_path)


@dataclass(frozen=True, slots=True)
class _AnomalyScore:
    feature_mean: Tensor
    precision: Tensor
    score_mean: Tensor
    score_std: Tensor

    @classmethod
    def fit(cls, evaluation: _Evaluation) -> "_AnomalyScore":
        feature_mean = evaluation.embeddings.mean(0)
        centered = evaluation.embeddings - feature_mean
        covariance = centered.T @ centered / max(1, centered.shape[0] - 1)
        mahalanobis = (centered @ torch.linalg.pinv(covariance + torch.eye(covariance.shape[0]) * 1e-6) * centered).sum(1)
        raw = torch.stack((evaluation.reconstruction, evaluation.kl, mahalanobis), dim=1)
        return cls(feature_mean, torch.linalg.pinv(covariance + torch.eye(covariance.shape[0]) * 1e-6), raw.mean(0), _std(raw))

    def score(self, evaluation: _Evaluation) -> Tensor:
        centered = evaluation.embeddings - self.feature_mean
        mahalanobis = (centered @ self.precision * centered).sum(1)
        raw = torch.stack((evaluation.reconstruction, evaluation.kl, mahalanobis), dim=1)
        return ((raw - self.score_mean) / self.score_std).sum(1)

    def artifact(self) -> dict[str, list[float]]:
        return {"feature_mean": self.feature_mean.tolist(), "precision": self.precision.tolist(), "score_mean": self.score_mean.tolist(), "score_std": self.score_std.tolist()}


def _windows(audio: Tensor, window_samples: int, hop_samples: int) -> Tensor:
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < window_samples:
        raise ValueError("source audio must be stereo and at least one configured window long")
    return audio.float().unfold(1, window_samples, hop_samples).permute(1, 0, 2).contiguous()


def _per_window_kl(output: CVAEOutput) -> Tensor:
    posterior_variance = output.posterior_log_variance.exp()
    prior_variance = output.prior_log_variance.exp()
    return 0.5 * (
        output.prior_log_variance - output.posterior_log_variance
        + (posterior_variance + (output.posterior_mean - output.prior_mean).square()) / prior_variance - 1
    ).sum(dim=-1)


def _std(values: Tensor) -> Tensor:
    return values.std(dim=0, unbiased=False).clamp_min(1e-6)
