"""
Prompt templates for the LLM-Auction IRPO pipeline.

Re-exports the single source of truth from :mod:`ad_bench.core.prompts` so
training and benchmark evaluation stay byte-for-byte identical.
"""

from ...core.prompts import (
    AD_LLM_SUFFIX,
    AD_LLM_SYSTEM_PROMPT,
    USER_LLM_SUFFIX,
    USER_LLM_SYSTEM_PROMPT,
    build_ad_candidates_json,
    build_ad_prompt,
    build_user_prompt,
)

__all__ = [
    "AD_LLM_SYSTEM_PROMPT",
    "AD_LLM_SUFFIX",
    "USER_LLM_SYSTEM_PROMPT",
    "USER_LLM_SUFFIX",
    "build_ad_candidates_json",
    "build_ad_prompt",
    "build_user_prompt",
]
