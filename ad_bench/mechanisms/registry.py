"""
Central mechanism registry mapping canonical mechanism identifiers to their
implementation classes, typed configuration classes, and paper display names.
"""

from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Type

from ..config import (
    LLMAuctionConfig,
    MECHANISM_CONFIG_CLASSES,
    MosaicConfig,
    PretrainedLLMConfig,
    RAGAuctionConfig,
)
from ..core.mechanism import BaseMechanism
from .llm_auction import LLMAuctionMechanism
from .mosaic import MosaicMechanism
from .pretrained_llm import PretrainedLLMMechanism
from .rag_auction import RAGAuctionMechanism


class MechanismSpec(NamedTuple):
    name: str
    display_name: str
    mechanism_cls: Type[BaseMechanism]
    config_cls: Optional[Type[Any]] = None


MECHANISM_REGISTRY: Dict[str, MechanismSpec] = {
    "pretrained_llm": MechanismSpec(
        name="pretrained_llm",
        display_name="Prompted LLM",
        mechanism_cls=PretrainedLLMMechanism,
        config_cls=PretrainedLLMConfig,
    ),
    "llm_auction": MechanismSpec(
        name="llm_auction",
        display_name="LLM-Auction",
        mechanism_cls=LLMAuctionMechanism,
        config_cls=LLMAuctionConfig,
    ),
    "rag_auction": MechanismSpec(
        name="rag_auction",
        display_name="RAG Auction",
        mechanism_cls=RAGAuctionMechanism,
        config_cls=RAGAuctionConfig,
    ),
    "mosaic": MechanismSpec(
        name="mosaic",
        display_name="MOSAIC",
        mechanism_cls=MosaicMechanism,
        config_cls=MosaicConfig,
    ),
}

DISPLAY_NAMES: Dict[str, str] = {
    spec.name: spec.display_name for spec in MECHANISM_REGISTRY.values()
}


def register_mechanism(
    name: str,
    display_name: str,
    mechanism_cls: Type[BaseMechanism],
    config_cls: Optional[Type[Any]] = None,
) -> None:
    """Register a custom auction mechanism so it works with configs, CLI, and Pareto ranking."""
    MECHANISM_REGISTRY[name] = MechanismSpec(name, display_name, mechanism_cls, config_cls)
    DISPLAY_NAMES[name] = display_name
    if config_cls is not None:
        MECHANISM_CONFIG_CLASSES[name] = config_cls


def get_mechanism_spec(name: str) -> MechanismSpec:
    if name not in MECHANISM_REGISTRY:
        raise KeyError(
            f"Unknown mechanism '{name}'. Available: {sorted(MECHANISM_REGISTRY.keys())}"
        )
    return MECHANISM_REGISTRY[name]


def list_mechanisms() -> List[str]:
    return list(MECHANISM_REGISTRY.keys())


def build_mechanism(name: str, config: Any = None, client: Any = None) -> BaseMechanism:
    """Instantiate a registered auction mechanism from its typed config or plain dict."""
    spec = get_mechanism_spec(name)
    if config is None:
        cfg = spec.config_cls() if spec.config_cls is not None else None
    elif isinstance(config, dict) and spec.config_cls is not None:
        cfg = spec.config_cls(**config)
    else:
        cfg = config

    kwargs: Dict[str, Any] = {}
    if client is not None:
        kwargs["client"] = client
    if cfg is not None and is_dataclass(cfg):
        return spec.mechanism_cls(config=cfg, **kwargs)
    if isinstance(cfg, dict):
        return spec.mechanism_cls(**cfg, **kwargs)
    return spec.mechanism_cls(**kwargs)
