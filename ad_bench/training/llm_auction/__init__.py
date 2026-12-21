"""
LLM-Auction (IRPO) training pipeline.

Implements the paper's *Iterative Reward-Policy Optimization* (IRPO) loop for
the LLM-native ad-auction mechanism using PyTorch, HuggingFace Transformers,
TRL ``DPOTrainer`` (+LoRA), local JSONL files, and vLLM / OpenAI-compatible
inference backends.

The pipeline reuses the benchmark's data structures
(:mod:`ad_bench.constants`), dataset loader (:mod:`ad_bench.core.dataset`),
ad-format validator (:mod:`ad_bench.core.ad_validator`), and prompts
(:mod:`ad_bench.core.prompts`), so the training-time reward matches the
evaluation protocol.

Stage overview (one IRPO epoch):

    Phase 1 (pCTR update)
      1. simulate: Ad-LLM generates ad responses, User-LLM simulates clicks
      2. train_pctr: fit pCTR(query, full_response) -> click on accumulated data
    Phase 2 (policy update)
      3. build_dpo_pairs: sample M responses, score reward = Sum(bid*pCTR)
         - 10*N_ad^2 - 500*format_error, pair winner-vs-losers (gap >= delta)
      4. train_dpo: DPO (LoRA + rpo_alpha) fine-tune the Ad-LLM policy

Heavy dependencies (torch / transformers / trl / sentence-transformers / vllm)
are imported lazily so the reward / pairing / prompt / config / IO utilities can
be used and unit-tested without a GPU environment.
"""

from .config import IRPOConfig, PCTRConfig, DPOConfig, SimulationConfig
from .reward import compute_reward, compute_reward_batch, build_dpo_pairs, extract_shown_ads
from .trainer import LLMAuctionTrainer
from . import prompts

__all__ = [
    "IRPOConfig",
    "PCTRConfig",
    "DPOConfig",
    "SimulationConfig",
    "LLMAuctionTrainer",
    "compute_reward",
    "compute_reward_batch",
    "build_dpo_pairs",
    "extract_shown_ads",
    "prompts",
]
