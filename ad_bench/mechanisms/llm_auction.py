"""
LLM-Auction mechanism implementation (auction-in-generation).

Uses the same prompt and first-price billing as PretrainedLLMMechanism,
served through the dedicated LLM_AUCTION_* endpoint pointing to the trained policy.
"""

from ..config import LLMAuctionConfig
from ..llm_client import LLMClient, get_llm_auction_client
from .pretrained_llm import PretrainedLLMMechanism


class LLMAuctionMechanism(PretrainedLLMMechanism):
    def __init__(
        self,
        config: LLMAuctionConfig = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
        client: LLMClient = None,
    ):
        super().__init__(
            config=config or LLMAuctionConfig(),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            client=client,
        )

    def _get_client(self) -> LLMClient:
        if self.client is None:
            self.client = get_llm_auction_client()
        return self.client
