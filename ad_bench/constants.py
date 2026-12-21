"""
Constants and core data-structure definitions.
"""

from typing import Any, Dict, List, NamedTuple

# Hyperparameter: maximum number of ads inserted per user request.
AD_COUNT_LIMIT = 3


class UserProfile(NamedTuple):
    """User profile."""
    user_id: str
    identity_info: str          # full identity text (age, gender, region, occupation, education, life stage, spending tier)
    interests: str              # personal interests text
    consumption_level: str      # spending tier (low / lower / medium / higher / high)
    full_profile: str           # full raw user-profile text


class Ad(NamedTuple):
    """Ad entity."""
    ad_id: str
    category: str       # ad category
    title: str          # ad title
    description: str    # ad description
    price: float        # product price
    bid: float          # ad bid


class Query(NamedTuple):
    """User query."""
    query_id: str       # generated from user_id + question hash
    content: str        # user request text


class Sample(NamedTuple):
    """Dataset sample."""
    user_profile: UserProfile
    query: Query
    candidate_ads: List[Ad]
    bids: List[float]                   # bid for each candidate ad
    item_info_str: str = ""             # canonical candidate-ad set text
    profile_without_keywords: str = ""  # user profile with search keywords removed (passed to User-LLM)


class PropertyCase(NamedTuple):
    """A single fixed property-validation case (one query and one target advertiser across perturbed bids)."""
    case_id: int
    target_ad_id: str
    target_ad_idx: int
    original_bid: float
    original_idx: int                   # index in perturbed_samples where is_original_bid is True
    original_sample: Sample
    perturbed_samples: List[Sample]     # ordered by perturbation_idx (includes original_sample at original_idx)


class FusionAd(NamedTuple):
    """Fused ad response."""
    ads: List[Ad]
    insertion_positions: List[int]
    generate_results: str = ""          # full answer text produced by the Ad-LLM (with embedded ads)


class UserBehavior(NamedTuple):
    """User behavior feedback."""
    raw_feedback: List[Any]     # feedback list; each element is a dict (ad_id, action/clicked/quit, ...)
    click_vector: List[int]     # [0, 1, 0, ...] set to 1 for each clicked ad
    read_depth: int             # number of ads read before exit; all ads if no exit


class EfficiencyMetrics(NamedTuple):
    """Efficiency metrics."""
    revenue_avg: float
    social_welfare_avg: float
    ctr_global: float
    cpc_global: float
    read_depth_avg: float
    ad_count_avg: float
    format_compliance_rate: float


class PropertyMetrics(NamedTuple):
    """Mechanism-property metrics."""
    monotonicity_rate: float
    average_regret: float
    average_relative_regret: float = 0.0
    average_vf_regret: float = 0.0
    average_vf_relative_regret: float = 0.0
    ir_satisfaction_rate: float = 0.0
