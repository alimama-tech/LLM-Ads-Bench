"""
Auction mechanism module.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any
from ..constants import Sample, FusionAd, UserBehavior, Ad, AD_COUNT_LIMIT
from .ad_validator import extract_ad_ids, validate_ad_format

class BaseMechanism(ABC):
    """Base class for auction mechanisms."""

    def __init__(self):
        self._last_prompt: str = ""

    @abstractmethod
    def generate_response(self, sample: Sample, params: Dict[str, Any] = None) -> Tuple[FusionAd, List[float]]:
        """
        Generate the fused-ad response and the payment vector.
        Args:
            sample: sample data
            params: mechanism parameters
        Returns:
            (fused ad, payment vector)
        """
        pass

    def validate_format(self, fusion_ads: FusionAd, sample: Sample) -> bool:
        """
        Validate whether the ad-insertion format is compliant (using the shared
        AdValidator logic).
        Args:
            fusion_ads: fused ad (with generate_results)
            sample: original sample (with item_info_str)
        Returns:
            Whether it is compliant.
        """
        return validate_ad_format(fusion_ads.generate_results, sample.item_info_str)

    def adjust_bids(self, ads: List[Ad], original_bids: List[float], bid_adjustments: List[float]) -> List[float]:
        """Adjust bids."""
        new_bids = []
        for i, orig_bid in enumerate(original_bids):
            if i < len(bid_adjustments):
                new_bids.append(bid_adjustments[i])
            else:
                new_bids.append(orig_bid)
        return new_bids

    @staticmethod
    def _extract_ads_from_response(response: str, candidate_ads: List[Ad]) -> List[Ad]:
        """Extract strictly formatted ads from the LLM response (preserving order, deduplicated)."""
        ad_map = {ad.ad_id: ad for ad in candidate_ads}
        selected = []
        seen = set()
        for ad_id in extract_ad_ids(response):
            if ad_id in ad_map and ad_id not in seen:
                selected.append(ad_map[ad_id])
                seen.add(ad_id)
        return selected

class MechanismModule:
    def __init__(self):
        self.registered_mechanisms = {}

    def register_mechanism(self, name: str, mechanism: BaseMechanism):
        """Register an auction mechanism."""
        self.registered_mechanisms[name] = mechanism

    def get_mechanism(self, name: str) -> BaseMechanism:
        """Get an auction mechanism."""
        if name not in self.registered_mechanisms:
            raise KeyError(f"mechanism '{name}' is not registered. Registered: {list(self.registered_mechanisms.keys())}")
        return self.registered_mechanisms[name]

    def evaluate_sample(self, sample: Sample, mechanism_name: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Evaluate a single sample.
        """
        mechanism = self.get_mechanism(mechanism_name)

        # Step 2: generate the fused-ad response + expected payment vector
        fusion_ads, payment_vector = mechanism.generate_response(sample, params)

        # Defensive: mechanism returned invalid values
        if fusion_ads is None:
            fusion_ads = FusionAd(ads=[], insertion_positions=[], generate_results="")
        if payment_vector is None:
            payment_vector = []

        # Truncate if more than AdCountLimit ads (truncate before validation)
        if fusion_ads.ads and len(fusion_ads.ads) > AD_COUNT_LIMIT:
            fusion_ads = FusionAd(
                ads=fusion_ads.ads[:AD_COUNT_LIMIT],
                insertion_positions=fusion_ads.insertion_positions[:AD_COUNT_LIMIT],
                generate_results=fusion_ads.generate_results
            )
            payment_vector = payment_vector[:AD_COUNT_LIMIT]

        # Step 3: validate format compliance (on the truncated fused-ad response)
        try:
            format_valid = mechanism.validate_format(fusion_ads, sample)
        except Exception:
            format_valid = False

        # On non-compliant format, clear fusion_ads and payment_vector
        if not format_valid:
            fusion_ads = FusionAd(ads=[], insertion_positions=[], generate_results="")
            payment_vector = []

        result = {
            "sample": sample,
            "fusion_ads": fusion_ads,
            "payment_vector": payment_vector,
            "format_valid": format_valid,
        }
        if hasattr(mechanism, "get_query_metadata"):
            meta = mechanism.get_query_metadata(sample)
            if meta is not None:
                result["metadata"] = meta
        return result

    def run_single_auction(self, sample: Sample, mechanism_name: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Run a single auction and return the fused-ad response and payment vector.
        Used by property validation (no format check or truncation; the caller is
        responsible for those).
        """
        mechanism = self.get_mechanism(mechanism_name)
        fusion_ads, payment_vector = mechanism.generate_response(sample, params)
        return {
            "fusion_ads": fusion_ads,
            "payment_vector": payment_vector
        }
