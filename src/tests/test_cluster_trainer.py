"""Behavior tests for latent-space K-Means clustering."""

import numpy as np
import pytest

from ml.trainer import ClusterTrainer


def test_fit_predict_returns_deterministic_int64_label_per_embedding() -> None:
    """Fixed clustering settings yield one stable integer label for each input."""
    embeddings = np.array(
        [[0, 0], [0.1, 0], [9, 9], [9.1, 9]], dtype=np.float32
    )

    first = ClusterTrainer(clusters=2).fit_predict(embeddings)
    second = ClusterTrainer(clusters=2).fit_predict(embeddings)

    assert first.shape == (4,)
    assert first.dtype == np.int64
    assert len(np.unique(first)) == 2
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([], dtype=np.float32),
        np.array([1, 2], dtype=np.float32),
        np.array([[0, 0]], dtype=np.float32),
        np.array([["not", "numeric"], ["still", "not"]]),
    ],
)
def test_fit_predict_rejects_invalid_embedding_arrays(
    embeddings: np.ndarray,
) -> None:
    """Malformed data cannot silently enter the clustering stage."""
    with pytest.raises(ValueError):
        ClusterTrainer(clusters=2).fit_predict(embeddings)
