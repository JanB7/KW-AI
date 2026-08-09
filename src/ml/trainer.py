"""Deterministic K-Means clustering for VAE embeddings."""

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans


class ClusterTrainer:
    """Assign latent embeddings to deterministic K-Means clusters."""

    def __init__(self, clusters: int, random_state: int = 42) -> None:
        if clusters < 1:
            raise ValueError("clusters must be positive")
        self.clusters = clusters
        self.random_state = random_state

    def fit_predict(self, embeddings: NDArray[np.generic]) -> NDArray[np.int64]:
        """Fit K-Means to a numeric two-dimensional embedding array."""
        array = np.asarray(embeddings)
        if (
            array.ndim != 2
            or array.shape[0] < self.clusters
            or not np.issubdtype(array.dtype, np.number)
        ):
            raise ValueError(
                "embeddings must be a numeric 2-D array with at least as many samples as clusters"
            )
        return KMeans(
            n_clusters=self.clusters, random_state=self.random_state, n_init="auto"
        ).fit_predict(array).astype(np.int64, copy=False)
