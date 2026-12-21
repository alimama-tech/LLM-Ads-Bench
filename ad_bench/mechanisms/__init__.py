"""
Auction mechanism implementations and central registry.
"""

from .llm_auction import LLMAuctionMechanism
from .mosaic import MosaicMechanism
from .pretrained_llm import PretrainedLLMMechanism
from .rag_auction import RAGAuctionMechanism
from .registry import (
    DISPLAY_NAMES,
    MECHANISM_REGISTRY,
    MechanismSpec,
    build_mechanism,
    get_mechanism_spec,
    list_mechanisms,
    register_mechanism,
)

__all__ = [
    "LLMAuctionMechanism",
    "MosaicMechanism",
    "PretrainedLLMMechanism",
    "RAGAuctionMechanism",
    "DISPLAY_NAMES",
    "MECHANISM_REGISTRY",
    "MechanismSpec",
    "build_mechanism",
    "get_mechanism_spec",
    "list_mechanisms",
    "register_mechanism",
]
