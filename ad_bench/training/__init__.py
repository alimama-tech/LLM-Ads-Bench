"""
Training infrastructure for LLM-Ads Bench mechanisms.

Provides the unified launcher (``scripts/train.sh`` / ``ad_bench.training.launcher``),
trainer registry, process-isolated multi-GPU runtime primitives, and the built-in
LLM-Auction IRPO training pipeline.
"""

from .base import BaseTrainer
from .registry import (
    TRAINER_REGISTRY,
    TrainerSpec,
    build_trainer,
    get_trainer_spec,
    list_trainers,
    register_trainer,
)

__all__ = [
    "BaseTrainer",
    "TRAINER_REGISTRY",
    "TrainerSpec",
    "build_trainer",
    "get_trainer_spec",
    "list_trainers",
    "register_trainer",
]
