"""CPU-safe cVAE training, file-level evaluation, and Optuna orchestration."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import optuna
from sklearn.metrics import f1_score
import torch
from torch import Tensor
from torch.optim import Adam

from data_manip.conditioned_windows import (
    HOP_RATIOS,
    WINDOW_DURATIONS_MS,
    AugmentationConfig,
    ConditionedSource,
    ConditionedWindow,
    iter_conditioned_windows,
)
from nn.cvae import BetaWarmup, ConditionalVAE, conditional_vae_loss


def grouped_source_split(
    sources: Sequence[ConditionedSource],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[ConditionedSource], list[ConditionedSource]]:
    """Split source identities by class while keeping repeated rows together."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups: dict[str, list[ConditionedSource]] = defaultdict(list)
    for source in sources:
        groups[source.source_id].append(source)
    if len(groups) < 2:
        raise ValueError("at least two source identities are required")

    by_label: dict[str, list[str]] = defaultdict(list)
    for source_id, rows in groups.items():
        labels = {row.label for row in rows}
        if len(labels) != 1:
            raise ValueError("one source identity cannot have multiple labels")
        by_label[rows[0].label].append(source_id)

    rng = np.random.default_rng(seed)
    validation_ids: set[str] = set()
    for source_ids in by_label.values():
        shuffled = list(np.asarray(source_ids)[rng.permutation(len(source_ids))])
        if len(shuffled) > 1:
            validation_count = min(
                len(shuffled) - 1,
                max(1, round(len(shuffled) * validation_fraction)),
            )
            validation_ids.update(str(value) for value in shuffled[:validation_count])
    if not validation_ids:
        raise ValueError("validation split requires at least two sources in one class")

    training = [source for source in sources if source.source_id not in validation_ids]
    validation = [source for source in sources if source.source_id in validation_ids]
    return training, validation


def class_balanced_weights(
    labels: Sequence[str], label_map: Mapping[str, int]
) -> Tensor:
    """Return inverse-frequency weights with mean class weight equal to one."""
    counts = torch.zeros(len(label_map), dtype=torch.float32)
    for label in labels:
        if label not in label_map:
            raise ValueError(f"unknown label: {label}")
        counts[label_map[label]] += 1
    if not len(labels) or torch.any(counts == 0):
        raise ValueError("every label-map class must occur in labels")
    return len(labels) / (len(label_map) * counts)


def hann_aggregate_logits(
    window_logits: Tensor, source_ids: Sequence[str]
) -> dict[str, Tensor]:
    """Hann-taper ordered window logits into one score vector per source."""
    if window_logits.ndim != 2 or window_logits.shape[0] != len(source_ids):
        raise ValueError("window_logits and source_ids must describe the same windows")
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, source_id in enumerate(source_ids):
        grouped_indices[source_id].append(index)

    aggregated: dict[str, Tensor] = {}
    for source_id, indices in grouped_indices.items():
        file_logits = window_logits[indices]
        if len(indices) == 1:
            weights = torch.ones(1, device=file_logits.device, dtype=file_logits.dtype)
        else:
            weights = torch.hann_window(
                len(indices) + 2,
                periodic=False,
                device=file_logits.device,
                dtype=file_logits.dtype,
            )[1:-1]
        aggregated[source_id] = (file_logits * weights[:, None]).sum(0) / weights.sum()
    return aggregated


def macro_file_f1(
    file_logits: Mapping[str, Tensor],
    source_labels: Mapping[str, str],
    label_map: Mapping[str, int],
) -> float:
    """Compute macro F1 from exactly one aggregated prediction per file."""
    source_ids = list(file_logits)
    if set(source_ids) != set(source_labels):
        raise ValueError("file logits and source labels must cover the same sources")
    expected = [label_map[source_labels[source_id]] for source_id in source_ids]
    predicted = [int(file_logits[source_id].argmax().item()) for source_id in source_ids]
    return float(
        f1_score(
            expected,
            predicted,
            labels=list(range(len(label_map))),
            average="macro",
            zero_division=0,
        )
    )


@dataclass(frozen=True, slots=True)
class ConditionNormalization:
    """Training-split statistics for ordered numeric metadata."""

    names: tuple[str, ...]
    mean: NDArray[np.float32]
    standard_deviation: NDArray[np.float32]

    @classmethod
    def fit(cls, sources: Sequence[ConditionedSource]) -> "ConditionNormalization":
        if not sources:
            raise ValueError("training sources cannot be empty")
        names = tuple(sources[0].condition)
        if not names:
            raise ValueError("condition metadata cannot be empty")
        values = np.asarray(
            [[source.condition[name] for name in names] for source in sources],
            dtype=np.float32,
        )
        if not np.isfinite(values).all():
            raise ValueError("condition metadata must be finite")
        standard_deviation = values.std(axis=0)
        standard_deviation[standard_deviation == 0] = 1.0
        return cls(names, values.mean(axis=0), standard_deviation)

    def transform(self, condition: Mapping[str, float]) -> NDArray[np.float32]:
        values = np.asarray([condition[name] for name in self.names], dtype=np.float32)
        return (values - self.mean) / self.standard_deviation

    def artifact_dict(self) -> dict[str, object]:
        return {
            "names": list(self.names),
            "mean": self.mean.tolist(),
            "standard_deviation": self.standard_deviation.tolist(),
        }


@dataclass(frozen=True, slots=True)
class CVAETrainerConfig:
    """One cVAE trial's data, model, loss, and optimization settings."""

    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-3
    validation_fraction: float = 0.2
    duration_ms: int = 500
    hop_ratio: float = 0.5
    latent_dim: int = 16
    hidden_channels: int = 32
    n_fft: int = 512
    spectral_hop_length: int = 128
    n_mels: int = 64
    beta_warmup_fraction: float = 0.2
    max_beta: float = 1.0
    classification_weight: float = 1.0
    metadata_layers: int = 2
    encoder_layers: int = 2
    decoder_layers: int = 2
    film_placement: str = "all"
    condition_balance: float = 1.0
    fusion: str = "concat"
    gru_hidden_dim: int | None = None
    gru_layers: int = 1
    max_decoder_activations: int = 16_000_000
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    checkpoint_path: Path = Path("artifacts/cvae.pt")
    device: str = "cpu"
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.epochs, self.batch_size, self.latent_dim, self.hidden_channels) < 1:
            raise ValueError("epochs, batch size, and architecture dimensions must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.duration_ms not in WINDOW_DURATIONS_MS:
            raise ValueError("duration_ms is outside the declared candidate grid")
        if self.hop_ratio not in HOP_RATIOS:
            raise ValueError("hop_ratio is outside the declared candidate grid")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")
        if not 0 <= self.beta_warmup_fraction <= 1:
            raise ValueError("beta_warmup_fraction must be between zero and one")
        if min(self.metadata_layers, self.encoder_layers, self.decoder_layers, self.gru_layers) < 1:
            raise ValueError("cVAE layer counts must be positive")
        if self.gru_hidden_dim is not None and self.gru_hidden_dim < 1:
            raise ValueError("gru_hidden_dim must be positive")
        if self.max_decoder_activations < 1:
            raise ValueError("max_decoder_activations must be positive")
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))


@dataclass(frozen=True, slots=True)
class CVAETrainingResult:
    checkpoint_path: Path
    best_macro_f1: float
    trial_metrics: tuple[dict[str, object], ...]


class CVAETrainer:
    """Train and evaluate a cVAE using source-disjoint file-level metrics."""

    def __init__(self, config: CVAETrainerConfig) -> None:
        self.config = config
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = torch.device(config.device)

    def fit(
        self,
        sources: Sequence[ConditionedSource],
        trial: optuna.Trial | None = None,
    ) -> CVAETrainingResult:
        training_sources, validation_sources = grouped_source_split(
            sources,
            validation_fraction=self.config.validation_fraction,
            seed=self.config.seed,
        )
        normalization = ConditionNormalization.fit(training_sources)
        label_map = {
            label: index for index, label in enumerate(sorted({source.label for source in sources}))
        }
        class_weights = class_balanced_weights(
            [source.label for source in training_sources], label_map
        ).to(self.device)
        model = ConditionalVAE(
            condition_dim=len(normalization.names),
            num_classes=len(label_map),
            latent_dim=self.config.latent_dim,
            hidden_channels=self.config.hidden_channels,
            n_fft=self.config.n_fft,
            hop_length=self.config.spectral_hop_length,
            n_mels=self.config.n_mels,
            metadata_layers=self.config.metadata_layers,
            encoder_layers=self.config.encoder_layers,
            decoder_layers=self.config.decoder_layers,
            film_placement=self.config.film_placement,
            condition_balance=self.config.condition_balance,
            fusion=self.config.fusion,
            gru_hidden_dim=self.config.gru_hidden_dim,
            gru_layers=self.config.gru_layers,
        ).to(self.device)
        optimizer = Adam(model.parameters(), lr=self.config.learning_rate)
        first_epoch_windows = list(
            iter_conditioned_windows(
                training_sources,
                duration_ms=self.config.duration_ms,
                hop_ratio=self.config.hop_ratio,
                training=True,
                seed=self.config.seed,
                epoch=0,
                trial_id=trial.number if trial is not None else 0,
                augmentation=self.config.augmentation,
            )
        )
        if not first_epoch_windows:
            raise ValueError("training sources do not produce any configured windows")
        sequence_batch_size = self._effective_batch_size(
            first_epoch_windows[0].audio.shape[-1]
        )
        updates_per_epoch = sum(
            ceil(len(sequence) / sequence_batch_size)
            for sequence in self._source_sequences(first_epoch_windows)
        )
        warmup_steps = ceil(
            self.config.beta_warmup_fraction * self.config.epochs * updates_per_epoch
        )
        beta_warmup = BetaWarmup(warmup_steps, self.config.max_beta)
        optimizer_steps = 0
        best_score = -1.0
        best_state: dict[str, Tensor] | None = None
        metrics: list[dict[str, object]] = []

        for epoch in range(self.config.epochs):
            training_windows = first_epoch_windows if epoch == 0 else list(
                iter_conditioned_windows(
                    training_sources, duration_ms=self.config.duration_ms,
                    hop_ratio=self.config.hop_ratio, training=True, seed=self.config.seed,
                    epoch=epoch, trial_id=trial.number if trial is not None else 0,
                    augmentation=self.config.augmentation,
                )
            )
            effective_batch_size = self._effective_batch_size(training_windows[0].audio.shape[-1])
            model.train()
            for source_windows in self._source_sequences(training_windows):
                state = None
                for start in range(0, len(source_windows), effective_batch_size):
                    batch = source_windows[start : start + effective_batch_size]
                    audio, condition, targets = self._batch_tensors(
                        batch, normalization, label_map
                    )
                    optimizer.zero_grad()
                    output, state = model.forward_sequence(
                        audio.unsqueeze(0), condition.unsqueeze(0), state
                    )
                    loss = conditional_vae_loss(
                        output,
                        audio.unsqueeze(0),
                        targets.unsqueeze(0),
                        beta=beta_warmup(optimizer_steps),
                        classification_weight=self.config.classification_weight,
                        class_weights=class_weights,
                    )
                    loss.total.backward()
                    optimizer.step()
                    state = state.detach()
                    optimizer_steps += 1

            validation_windows = list(
                iter_conditioned_windows(
                    validation_sources,
                    duration_ms=self.config.duration_ms,
                    hop_ratio=self.config.hop_ratio,
                    training=False,
                    seed=self.config.seed,
                    epoch=epoch,
                    trial_id=trial.number if trial is not None else 0,
                )
            )
            score, ordered_scores = self._evaluate(
                model, validation_windows, normalization, label_map
            )
            epoch_metric: dict[str, object] = {
                "epoch": epoch,
                "macro_file_f1": score,
                "optimizer_steps": optimizer_steps,
                "warmup_steps": warmup_steps,
                "ordered_window_scores": ordered_scores,
            }
            metrics.append(epoch_metric)
            if score > best_score:
                best_score = score
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
            if trial is not None:
                trial.report(score, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        assert best_state is not None
        model.load_state_dict(best_state)
        self._save_artifact(model, normalization, label_map, metrics)
        return CVAETrainingResult(
            self.config.checkpoint_path, best_score, tuple(metrics)
        )

    def _effective_batch_size(self, frames: int) -> int:
        """Cap batches so a long-window decoder never expands a wide batch at once."""
        return max(
            1,
            min(
                self.config.batch_size,
                self.config.max_decoder_activations
                // (self.config.hidden_channels * frames),
            ),
        )

    @staticmethod
    def _source_sequences(
        windows: Sequence[ConditionedWindow],
    ) -> list[list[ConditionedWindow]]:
        """Split source-contiguous windows without ever reordering a source."""
        sequences: list[list[ConditionedWindow]] = []
        for window in windows:
            if not sequences or sequences[-1][0].source_id != window.source_id:
                sequences.append([])
            sequences[-1].append(window)
        for sequence in sequences:
            if [window.window_index for window in sequence] != sorted(
                window.window_index for window in sequence
            ):
                raise ValueError("source windows must be chronological")
        return sequences

    def _batch_tensors(
        self,
        windows: Sequence[ConditionedWindow],
        normalization: ConditionNormalization,
        label_map: Mapping[str, int],
    ) -> tuple[Tensor, Tensor, Tensor]:
        audio = torch.from_numpy(np.stack([window.audio for window in windows])).to(
            self.device
        )
        condition = torch.from_numpy(
            np.stack([normalization.transform(window.condition) for window in windows])
        ).to(self.device)
        targets = torch.tensor(
            [label_map[window.label] for window in windows],
            dtype=torch.long,
            device=self.device,
        )
        return audio, condition, targets

    def _evaluate(
        self,
        model: ConditionalVAE,
        windows: Sequence[ConditionedWindow],
        normalization: ConditionNormalization,
        label_map: Mapping[str, int],
    ) -> tuple[float, list[dict[str, object]]]:
        if not windows:
            raise ValueError("validation sources do not produce any configured windows")
        logits: list[Tensor] = []
        ordered_scores: list[dict[str, object]] = []
        model.eval()
        with torch.no_grad():
            batch_size = self._effective_batch_size(windows[0].audio.shape[-1])
            for source_windows in self._source_sequences(windows):
                state = None
                for start in range(0, len(source_windows), batch_size):
                    batch = source_windows[start : start + batch_size]
                    audio, condition, _ = self._batch_tensors(batch, normalization, label_map)
                    output, state = model.forward_sequence(
                        audio.unsqueeze(0), condition.unsqueeze(0), state
                    )
                    batch_logits = output.class_logits[0].cpu()
                    logits.append(batch_logits)
                    probabilities = batch_logits.softmax(dim=1)
                    ordered_scores.extend(
                        {
                            "source_id": window.source_id,
                            "window_index": window.window_index,
                            "probabilities": probabilities[index].tolist(),
                        }
                        for index, window in enumerate(batch)
                    )
        all_logits = torch.cat(logits)
        source_ids = [window.source_id for window in windows]
        file_logits = hann_aggregate_logits(all_logits, source_ids)
        source_labels = {window.source_id: window.label for window in windows}
        return macro_file_f1(file_logits, source_labels, label_map), ordered_scores

    def _save_artifact(
        self,
        model: ConditionalVAE,
        normalization: ConditionNormalization,
        label_map: Mapping[str, int],
        metrics: Sequence[dict[str, object]],
    ) -> None:
        config = asdict(self.config)
        config["checkpoint_path"] = str(self.config.checkpoint_path)
        self.config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config,
                "condition_normalization": normalization.artifact_dict(),
                "label_map": dict(label_map),
                "trial_metrics": list(metrics),
            },
            self.config.checkpoint_path,
        )


def run_hyperparameter_study(
    objective: Callable[[optuna.Trial], float],
    *,
    study_name: str,
    storage: str | optuna.storages.BaseStorage | None,
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Create or resume a median-pruned study until it reaches ``n_trials``."""
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    remaining = max(0, n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining)
    return study


def suggest_cvae_config(
    trial: optuna.Trial,
    base: CVAETrainerConfig,
    checkpoint_path: Path,
) -> CVAETrainerConfig:
    """Apply the declared data, architecture, loss, and augmentation search space."""
    augmentation = AugmentationConfig(
        noise_snr_db=trial.suggest_categorical(
            "noise_snr_db", [None, 20.0, 30.0, 40.0]
        ),
        stretch_rate=trial.suggest_categorical("stretch_rate", [0.9, 1.0, 1.1]),
        max_jitter_samples=trial.suggest_categorical(
            "max_jitter_samples", [0, 4, 16, 64]
        ),
    )
    return replace(
        base,
        duration_ms=trial.suggest_categorical(
            "duration_ms", sorted(WINDOW_DURATIONS_MS)
        ),
        hop_ratio=trial.suggest_categorical("hop_ratio", sorted(HOP_RATIOS)),
        latent_dim=trial.suggest_categorical("latent_dim", [8, 16, 32, 64]),
        hidden_channels=trial.suggest_categorical(
            "hidden_channels", [16, 32, 64]
        ),
        batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        max_beta=trial.suggest_float("max_beta", 0.1, 2.0, log=True),
        beta_warmup_fraction=trial.suggest_categorical(
            "beta_warmup_fraction", [0.1, 0.2, 0.3]
        ),
        classification_weight=trial.suggest_float(
            "classification_weight", 0.25, 4.0, log=True
        ),
        metadata_layers=trial.suggest_categorical("metadata_layers", [1, 2, 3]),
        encoder_layers=trial.suggest_categorical("encoder_layers", [1, 2, 3]),
        decoder_layers=trial.suggest_categorical("decoder_layers", [1, 2, 3]),
        film_placement=trial.suggest_categorical(
            "film_placement", ["all", "encoder", "decoder"]
        ),
        condition_balance=trial.suggest_categorical(
            "condition_balance", [0.5, 1.0, 2.0]
        ),
        fusion=trial.suggest_categorical("fusion", ["concat", "gated"]),
        gru_hidden_dim=trial.suggest_categorical("gru_hidden_dim", [16, 32, 64]),
        gru_layers=trial.suggest_categorical("gru_layers", [1, 2]),
        augmentation=augmentation,
        checkpoint_path=checkpoint_path,
    )


@dataclass(slots=True)
class CVAEObjective:
    """Optuna objective that turns one search suggestion into a saved cVAE trial."""

    sources: Sequence[ConditionedSource]
    base_config: CVAETrainerConfig
    output_directory: Path

    def __call__(self, trial: optuna.Trial) -> float:
        config = suggest_cvae_config(
            trial,
            self.base_config,
            self.output_directory / f"trial-{trial.number}.pt",
        )
        result = CVAETrainer(config).fit(self.sources, trial)
        trial.set_user_attr("checkpoint_path", str(result.checkpoint_path))
        return result.best_macro_f1
