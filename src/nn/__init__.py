"""PyTorch components for one physics-conditioned CVAE pipeline."""

from .unified import CVAELoss, CVAEOutput, PhysicsContextEncoder, UnifiedCVAE, conditional_vae_loss
from .unified_trainer import UnifiedSource, UnifiedTrainer, UnifiedTrainerConfig, UnifiedTrainingResult

__all__ = [
    "CVAELoss", "CVAEOutput", "PhysicsContextEncoder", "UnifiedCVAE",
    "UnifiedSource", "UnifiedTrainer", "UnifiedTrainerConfig", "UnifiedTrainingResult",
    "conditional_vae_loss",
]
