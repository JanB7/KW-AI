"""Deterministic physics context used to condition the CVAE."""

from .context import PhysicsConfig, PhysicsContext, PhysicsContextGenerator, SegmentMetadata
from .metadata import load_field_notes, load_modal_bands

__all__ = ["PhysicsConfig", "PhysicsContext", "PhysicsContextGenerator", "SegmentMetadata", "load_field_notes", "load_modal_bands"]
