"""Behavior tests for cVAE training, evaluation, and HPO orchestration."""

from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

from data_manip.conditioned_windows import AugmentationConfig, ConditionedSource
from data_manip.conditioned_windows import ConditionedWindow
from nn.cvae_trainer import (
    CVAETrainer,
    CVAETrainerConfig,
    class_balanced_weights,
    grouped_source_split,
    hann_aggregate_logits,
    macro_file_f1,
    run_hyperparameter_study,
    suggest_cvae_config,
)


def _source(source_id: str, label: str, value: float = 0.0) -> ConditionedSource:
    return ConditionedSource(
        source_id=source_id,
        audio=np.full((2, 4_800), value, dtype=np.float32),
        condition={"tof_seconds": value / 48_000, "temperature": 20.0 + value},
        label=label,
    )


def test_grouped_split_is_source_disjoint_and_keeps_repeated_source_rows_together() -> None:
    """No source identity can leak from training into validation."""
    sources = [
        _source("normal-a", "normal"),
        _source("normal-a", "normal", 0.1),
        _source("normal-b", "normal"),
        _source("normal-c", "normal"),
        _source("defect-a", "defect"),
        _source("defect-b", "defect"),
        _source("defect-c", "defect"),
    ]

    training, validation = grouped_source_split(
        sources, validation_fraction=0.34, seed=19
    )

    training_ids = {source.source_id for source in training}
    validation_ids = {source.source_id for source in validation}
    assert training_ids.isdisjoint(validation_ids)
    assert {source.source_id for source in training + validation} == {
        "normal-a",
        "normal-b",
        "normal-c",
        "defect-a",
        "defect-b",
        "defect-c",
    }
    assert {source.label for source in validation} == {"normal", "defect"}


def test_class_balanced_weights_use_inverse_observed_frequency() -> None:
    """The minority defect class receives proportionally greater CE weight."""
    weights = class_balanced_weights(
        ["normal", "normal", "normal", "defect"],
        {"defect": 0, "normal": 1},
    )

    torch.testing.assert_close(weights, torch.tensor([2.0, 2.0 / 3.0]))


def test_hann_aggregation_tapers_file_edges_without_mixing_sources() -> None:
    """Ordered window logits are tapered and reduced independently per file."""
    logits = torch.tensor(
        [
            [4.0, 0.0],
            [0.0, 4.0],
            [4.0, 0.0],
            [1.0, 3.0],
        ]
    )

    aggregated = hann_aggregate_logits(logits, ["a", "a", "a", "b"])

    torch.testing.assert_close(aggregated["a"], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(aggregated["b"], torch.tensor([1.0, 3.0]))


def test_macro_file_f1_scores_one_prediction_per_source() -> None:
    """Validation reports macro F1 after file aggregation, not per-window F1."""
    file_logits = {
        "a": torch.tensor([5.0, 0.0]),
        "b": torch.tensor([0.0, 5.0]),
        "c": torch.tensor([0.0, 4.0]),
    }
    source_labels = {"a": "normal", "b": "defect", "c": "defect"}

    score = macro_file_f1(
        file_logits, source_labels, {"defect": 0, "normal": 1}
    )

    assert score == pytest.approx(0.0)


def test_cpu_fit_saves_configuration_normalization_labels_and_metrics() -> None:
    """A real CPU training run writes every item needed to reproduce inference."""
    checkpoint_path = Path("src/tests/.runtime/cvae-trainer.pt")
    sources = [
        _source("normal-a", "normal", 0.01),
        _source("normal-b", "normal", 0.02),
        _source("normal-c", "normal", 0.03),
        _source("defect-a", "defect", -0.01),
        _source("defect-b", "defect", -0.02),
        _source("defect-c", "defect", -0.03),
    ]
    trainer = CVAETrainer(
        CVAETrainerConfig(
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            validation_fraction=0.34,
            duration_ms=100,
            hop_ratio=0.5,
            latent_dim=2,
            hidden_channels=4,
            n_fft=64,
            spectral_hop_length=16,
            n_mels=8,
            beta_warmup_fraction=1.0,
            checkpoint_path=checkpoint_path,
            device="cpu",
            seed=5,
        )
    )

    try:
        result = trainer.fit(sources)
        artifact = torch.load(checkpoint_path, map_location="cpu")

        assert result.checkpoint_path == checkpoint_path
        assert 0.0 <= result.best_macro_f1 <= 1.0
        assert artifact["config"]["duration_ms"] == 100
        assert artifact["condition_normalization"]["names"] == [
            "tof_seconds",
            "temperature",
        ]
        assert artifact["label_map"] == {"defect": 0, "normal": 1}
        assert len(artifact["trial_metrics"]) == 1
        assert artifact["trial_metrics"][0]["optimizer_steps"] == 4
        assert len(artifact["trial_metrics"][0]["ordered_window_scores"]) == 2
    finally:
        checkpoint_path.unlink(missing_ok=True)


def test_long_windows_reduce_effective_batch_size_before_decoder_expansion() -> None:
    """Five-second candidates never send a width-64 batch of 32 to the decoder."""
    trainer = CVAETrainer(
        CVAETrainerConfig(batch_size=32, hidden_channels=64, checkpoint_path=Path("x.pt"))
    )

    assert trainer._effective_batch_size(5 * 48_000) == 1


def test_source_sequences_keep_chronological_windows_and_reset_at_file_boundaries() -> None:
    """A source never shares recurrent state with the next shuffled source."""
    window = lambda source_id, index: ConditionedWindow(
        source_id=source_id, label="normal", window_index=index,
        start_sample=index, end_sample=index + 1, center_sample=index,
        center_seconds=0.0, audio=np.zeros((2, 4_800), dtype=np.float32),
        condition={"tof_seconds": 0.0, "temperature": 20.0},
    )
    trainer = CVAETrainer(CVAETrainerConfig(checkpoint_path=Path("x.pt")))

    sequences = trainer._source_sequences(
        [window("b", 0), window("b", 1), window("a", 0), window("a", 1)]
    )

    assert [[item.source_id for item in sequence] for sequence in sequences] == [["b", "b"], ["a", "a"]]
    assert [[item.window_index for item in sequence] for sequence in sequences] == [[0, 1], [0, 1]]


def test_optuna_study_defaults_to_thirty_trials_and_resumes_by_name() -> None:
    """Repeated study runs treat ``n_trials`` as a target, not an increment."""
    storage = optuna.storages.InMemoryStorage()

    first = run_hyperparameter_study(
        lambda trial: float(trial.suggest_int("value", 0, 1)),
        study_name="cvae-resume-test",
        storage=storage,
        seed=11,
    )
    resumed = run_hyperparameter_study(
        lambda trial: 1.0,
        study_name="cvae-resume-test",
        storage=storage,
        n_trials=30,
        seed=11,
    )

    assert len(first.trials) == 30
    assert len(resumed.trials) == 30
    assert isinstance(resumed.pruner, optuna.pruners.MedianPruner)


def test_declared_search_space_maps_to_a_trainable_configuration() -> None:
    """Every required window, architecture, loss, and augmentation choice is applied."""
    trial = optuna.trial.FixedTrial(
        {
            "duration_ms": 500,
            "hop_ratio": 0.25,
            "latent_dim": 16,
            "hidden_channels": 32,
            "batch_size": 8,
            "learning_rate": 2e-4,
            "max_beta": 0.5,
            "classification_weight": 3.0,
            "beta_warmup_fraction": 0.2,
            "metadata_layers": 3,
            "encoder_layers": 3,
            "decoder_layers": 2,
            "film_placement": "encoder",
            "condition_balance": 2.0,
            "fusion": "gated",
            "gru_hidden_dim": 32,
            "gru_layers": 2,
            "noise_snr_db": 30.0,
            "stretch_rate": 1.1,
            "max_jitter_samples": 16,
        }
    )
    base = CVAETrainerConfig(checkpoint_path=Path("base.pt"))

    configured = suggest_cvae_config(trial, base, Path("trial-4.pt"))

    assert configured.duration_ms == 500
    assert configured.hop_ratio == 0.25
    assert configured.latent_dim == 16
    assert configured.hidden_channels == 32
    assert configured.max_beta == 0.5
    assert configured.classification_weight == 3.0
    assert configured.beta_warmup_fraction == 0.2
    assert configured.metadata_layers == 3
    assert configured.encoder_layers == 3
    assert configured.decoder_layers == 2
    assert configured.film_placement == "encoder"
    assert configured.condition_balance == 2.0
    assert configured.fusion == "gated"
    assert configured.gru_hidden_dim == 32
    assert configured.gru_layers == 2
    assert configured.augmentation == AugmentationConfig(
        noise_snr_db=30.0,
        stretch_rate=1.1,
        max_jitter_samples=16,
    )
    assert configured.checkpoint_path == Path("trial-4.pt")
