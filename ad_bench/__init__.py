"""
LLM-Ads Bench: A unified benchmark framework for ad auctions in LLM-native advertising.
"""

from .config import (
    BenchmarkConfig,
    EvalConfig,
    LLMAuctionConfig,
    MosaicConfig,
    PretrainedLLMConfig,
    RAGAuctionConfig,
    UserLLMConfig,
)
from .constants import (
    AD_COUNT_LIMIT,
    Ad,
    EfficiencyMetrics,
    FusionAd,
    PropertyCase,
    PropertyMetrics,
    Query,
    Sample,
    UserBehavior,
    UserProfile,
)
from .core.dataset import DatasetModule
from .core.evaluator import EvaluatorModule
from .core.mechanism import BaseMechanism, MechanismModule
from .core.user_llm import BaseUserLLM, LLMUserSimulator, UserLLMModule
from .mechanisms import (
    LLMAuctionMechanism,
    MosaicMechanism,
    PretrainedLLMMechanism,
    RAGAuctionMechanism,
    build_mechanism,
    register_mechanism,
)
from .utils.leaderboard import LeaderboardModule
from .utils.logger import LoggerModule
from .utils.result_saver import ResultSaver

__version__ = "1.0.0"
__all__ = [
    "BenchmarkConfig",
    "EvalConfig",
    "LLMAuctionConfig",
    "MosaicConfig",
    "PretrainedLLMConfig",
    "RAGAuctionConfig",
    "UserLLMConfig",
    "AD_COUNT_LIMIT",
    "Ad",
    "EfficiencyMetrics",
    "FusionAd",
    "PropertyCase",
    "PropertyMetrics",
    "Query",
    "Sample",
    "UserBehavior",
    "UserProfile",
    "DatasetModule",
    "MechanismModule",
    "BaseMechanism",
    "UserLLMModule",
    "BaseUserLLM",
    "LLMUserSimulator",
    "EvaluatorModule",
    "LLMAuctionMechanism",
    "MosaicMechanism",
    "PretrainedLLMMechanism",
    "RAGAuctionMechanism",
    "build_mechanism",
    "register_mechanism",
    "LoggerModule",
    "LeaderboardModule",
    "ResultSaver",
]
