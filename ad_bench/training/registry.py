"""Central registry for trainable auction mechanisms."""

from typing import Dict, List, NamedTuple, Optional, Type

from .base import BaseTrainer
from .llm_auction.trainer import LLMAuctionTrainer


class TrainerSpec(NamedTuple):
    name: str
    trainer_cls: Type[BaseTrainer]
    default_config: str
    description: str


TRAINER_REGISTRY: Dict[str, TrainerSpec] = {}


def register_trainer(
    name: str,
    trainer_cls: Type[BaseTrainer],
    default_config: Optional[str] = None,
    description: Optional[str] = None,
) -> None:
    """Register a mechanism trainer so it can be launched via ``scripts/train.sh <name>``."""
    TRAINER_REGISTRY[name] = TrainerSpec(
        name=name,
        trainer_cls=trainer_cls,
        default_config=default_config or getattr(trainer_cls, "default_config", ""),
        description=description or getattr(trainer_cls, "description", ""),
    )


def get_trainer_spec(name: str) -> TrainerSpec:
    if name not in TRAINER_REGISTRY:
        raise KeyError(
            f"Unknown trainer {name!r}. Available trainers: {sorted(TRAINER_REGISTRY.keys())}"
        )
    return TRAINER_REGISTRY[name]


def build_trainer(name: str) -> BaseTrainer:
    return get_trainer_spec(name).trainer_cls()


def list_trainers() -> List[TrainerSpec]:
    return [TRAINER_REGISTRY[k] for k in sorted(TRAINER_REGISTRY.keys())]


# Built-in trainers
register_trainer("llm_auction", LLMAuctionTrainer)
