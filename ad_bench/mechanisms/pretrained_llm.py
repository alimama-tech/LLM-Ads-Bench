"""
Prompted-LLM baseline mechanism (prompt-only ad insertion with first-price billing).
"""

from typing import Any, Dict, List, Tuple

from ..config import PretrainedLLMConfig
from ..constants import AD_COUNT_LIMIT, FusionAd, Sample
from ..core.mechanism import BaseMechanism
from ..core.prompts import build_ad_prompt
from ..llm_client import LLMClient, get_ad_client


class PretrainedLLMMechanism(BaseMechanism):
    def __init__(
        self,
        config: PretrainedLLMConfig = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
        client: LLMClient = None,
    ):
        super().__init__()
        cfg = config or PretrainedLLMConfig()
        self.temperature = cfg.temperature if temperature is None else temperature
        self.top_p = cfg.top_p if top_p is None else top_p
        self.top_k = cfg.top_k if top_k is None else top_k
        self.max_tokens = cfg.max_tokens if max_tokens is None else max_tokens
        self.client = client

    def _get_client(self) -> LLMClient:
        if self.client is None:
            self.client = get_ad_client()
        return self.client

    def _build_prompt(self, sample: Sample) -> str:
        return build_ad_prompt(sample)

    def generate_response(self, sample: Sample, params: Dict[str, Any] = None) -> Tuple[FusionAd, List[float]]:
        """Generate an ad-integrated response via the configured LLM and charge first-price per click."""
        params = params or {}
        client = self._get_client()
        prompt = self._build_prompt(sample)
        self._last_prompt = prompt
        chat_kwargs: Dict[str, Any] = {
            "system_prompt": "",
            "temperature": params.get("temperature", self.temperature),
            "top_p": params.get("top_p", self.top_p),
            "max_tokens": params.get("max_tokens", self.max_tokens),
        }
        top_k = params.get("top_k", self.top_k)
        if top_k is not None:
            chat_kwargs["top_k"] = top_k
        if params.get("seed") is not None:
            chat_kwargs["seed"] = params["seed"]
        generate_results = client.chat(prompt, **chat_kwargs)

        selected_ads = self._extract_ads_from_response(generate_results, sample.candidate_ads)
        if not selected_ads:
            return (
                FusionAd(ads=[], insertion_positions=[], generate_results=generate_results or ""),
                [],
            )

        selected_ads = selected_ads[:AD_COUNT_LIMIT]
        payment_vector = [round(ad.bid, 4) for ad in selected_ads]
        fusion_ad = FusionAd(
            ads=selected_ads,
            insertion_positions=list(range(len(selected_ads))),
            generate_results=generate_results,
        )
        return fusion_ad, payment_vector
