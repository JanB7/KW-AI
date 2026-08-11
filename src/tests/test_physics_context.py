"""Behavior tests for deterministic, PyTorch-only physics context."""

import pytest
import torch

from physics.context import PhysicsConfig, PhysicsContextGenerator, SegmentMetadata


def test_context_preserves_modal_pairs_and_recovers_known_delay() -> None:
    """A delayed copy produces one masked row per physical modal band."""
    torch.manual_seed(3)
    left = torch.randn(4_096)
    right = torch.nn.functional.pad(left[:-12], (12, 0))
    waveform = torch.stack((left, right))
    generator = PhysicsContextGenerator(
        PhysicsConfig(
            sample_rate=48_000,
            max_modes=4,
            welch_length=256,
            welch_hop=128,
            min_wave_velocity=1_000.0,
            max_wave_velocity=6_000.0,
            gcc_tolerance_seconds=0.001,
        )
    )

    context = generator.generate(
        waveform,
        SegmentMetadata("recording-1", 1.0, 500.0, 10.0),
        ((100.0, 1_000.0), (1_000.0, 3_000.0)),
    )

    assert context.modal_features.shape == (4, 4)
    assert context.modal_mask.tolist() == [True, True, False, False]
    assert context.modal_features[:2, :2].tolist() == [[100.0, 1_000.0], [1_000.0, 3_000.0]]
    assert abs(context.tau_hat_seconds) == pytest.approx(12 / 48_000, abs=1 / 48_000)
    assert torch.allclose(context.modal_features[:2, 2], torch.zeros(2), atol=0.25)
    assert torch.all(context.modal_features[:2, 3] > 0.95)


def test_context_avoids_circular_aliasing_for_long_delays() -> None:
    """GCC-PHAT keeps delays outside a signal-length FFT's representable lag range."""
    torch.manual_seed(5)
    left = torch.randn(5_000)
    right = torch.nn.functional.pad(left[:-4_500], (4_500, 0))
    context = PhysicsContextGenerator(
        PhysicsConfig(
            sample_rate=48_000, max_modes=1, welch_length=256, welch_hop=128,
            min_wave_velocity=1.0, max_wave_velocity=100_000.0, gcc_tolerance_seconds=1.0,
        )
    ).generate(
        torch.stack((left, right)), SegmentMetadata("recording-2", 1.0, 500.0, 10.0), ((0.0, 24_000.0),)
    )

    assert abs(context.tau_hat_seconds) == pytest.approx(4_500 / 48_000, abs=1 / 48_000)
