"""Conversion of decoded audio arrays to a fixed VAE input length."""

import numpy as np
from numpy.typing import NDArray


class AudioPreprocessor:
    """Normalize mono or channel-first stereo audio to a fixed frame count."""

    def __init__(self, target_samples: int) -> None:
        if target_samples < 1:
            raise ValueError("target_samples must be positive")
        self.target_samples = target_samples

    def transform(self, samples: NDArray[np.generic]) -> NDArray[np.float32]:
        """Return mono or stereo float32 audio with ``target_samples`` frames.

        Stereo input must be shaped ``(2, frames)`` so both channels are
        normalized, padded, and truncated independently.
        """
        array = np.asarray(samples)
        if array.ndim == 2 and array.shape[0] != 2:
            raise ValueError("multichannel samples must be channel-first stereo")
        if array.ndim not in (1, 2):
            raise ValueError("samples must be mono or channel-first stereo")

        normalized = array.astype(np.float32, copy=True)
        if np.issubdtype(array.dtype, np.unsignedinteger):
            normalized -= (np.iinfo(array.dtype).max + 1) / 2

        if np.issubdtype(array.dtype, np.integer) and normalized.size:
            peak = np.max(np.abs(normalized), axis=-1, keepdims=True)
            np.divide(normalized, peak, out=normalized, where=peak != 0)

        result_shape = (
            (self.target_samples,)
            if array.ndim == 1
            else (2, self.target_samples)
        )
        result = np.zeros(result_shape, dtype=np.float32)
        length = min(normalized.shape[-1], self.target_samples)
        result[..., :length] = normalized[..., :length]
        return result
