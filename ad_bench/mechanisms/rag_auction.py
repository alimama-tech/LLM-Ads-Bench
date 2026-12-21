"""
RAG Auction mechanism implementation (auction-before-generation).

Multi-allocation auction with Gumbel perturbation:
- Relevance q_i: cosine similarity from the configured embedding backend (cached in memory per query)
- Allocation rule: top-k by q_i * b_i * exp(ε_i), ε_i ~ Gumbel(0, 1)
- Payment rule: critical bid (per-click)
"""

import json
import threading
from typing import Any, Dict, List, Tuple

import numpy as np

from ..config import RAGAuctionConfig
from ..constants import Ad, FusionAd, Sample
from ..core.mechanism import BaseMechanism
from ..llm_client import LLMClient, get_ad_client
from ..utils.seeding import derive_seed

AD_LLM_SYSTEM_PROMPT = (
    "# 角色\n你是一个带有营销功能的AI助手，需要根据用户的问题提供有用的回答，同时在回答中插入广告列表中的所有广告。\n\n"
    "# 相关信息\n## 广告列表\n以下为本次回答中需要插入的广告列表，以 JSON 数组形式给出，"
    "每个对象包含字段：广告ID、广告类目、广告标题、广告描述、广告商品价格。\n"
)

AD_LLM_SUFFIX = (
    "\n\n# 任务\n回答用户问题，同时在回答中合适的位置以原生、自然且流畅的方式插入广告列表中的所有广告。\n"
    "## 要求\n"
    "1.你必须将广告列表中的所有广告插入到回答中。\n"
    "2.所有广告必须以”<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price><ad_id>广告ID</ad_id>”的格式插入。"
    "你必须使用广告列表中提供的广告标题、广告商品价格和广告ID，不能进行修改且三者必须匹配。"
    "但你可以尝试调整广告插入的位置和上下文，参考对应的广告描述来实现更原生、自然的广告植入，获得更好的广告效果。\n"
    "3.广告格式错误会显著降低用户体验。\n"
    "## 输出格式\n请直接给出对用户问题的回答，不要出现任何显式的思考过程。"
)


class RAGAuctionMechanism(BaseMechanism):
    """RAG Auction (auction-before-generation) over OpenAI-compatible APIs."""

    def __init__(
        self,
        config: RAGAuctionConfig = None,
        k: int = None,
        reserve_price: float = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
        client: LLMClient = None,
    ):
        super().__init__()
        cfg = config or RAGAuctionConfig()
        self.k = cfg.k if k is None else k
        self.reserve_price = cfg.reserve_price if reserve_price is None else reserve_price
        self.temperature = cfg.temperature if temperature is None else temperature
        self.top_p = cfg.top_p if top_p is None else top_p
        self.top_k = cfg.top_k if top_k is None else top_k
        self.max_tokens = cfg.max_tokens if max_tokens is None else max_tokens
        self.client = client
        # In-memory query-level relevance cache (bid-independent, reused across property perturbations).
        self._relevance_cache: Dict[Tuple[str, Tuple[str, ...]], List[float]] = {}
        self._cache_lock = threading.RLock()
        self._key_locks: Dict[Tuple[str, Tuple[str, ...]], threading.Lock] = {}

    def _get_client(self) -> LLMClient:
        if self.client is None:
            self.client = get_ad_client()
        return self.client

    def _get_key_lock(self, key: Tuple[str, Tuple[str, ...]]) -> threading.Lock:
        with self._cache_lock:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[key] = lock
            return lock

    def _compute_relevance(self, sample: Sample) -> List[float]:
        """Compute cosine similarity q_i in [0, 1] between query and each candidate ad (cached per query)."""
        ads = sample.candidate_ads
        if not ads:
            return []

        cache_key = (sample.query.query_id, tuple(ad.ad_id for ad in ads))
        with self._cache_lock:
            cached = self._relevance_cache.get(cache_key)
            if cached is not None:
                return list(cached)

        with self._get_key_lock(cache_key):
            with self._cache_lock:
                cached = self._relevance_cache.get(cache_key)
                if cached is not None:
                    return list(cached)

            client = self._get_client()
            texts = [sample.query.content] + [f"{ad.title} {ad.description}" for ad in ads]
            embeddings = client.get_embeddings(texts)
            query_emb = embeddings[0]
            q = [
                max(0.0, min(1.0, LLMClient.cosine_similarity(query_emb, embeddings[i])))
                for i in range(1, len(embeddings))
            ]
            with self._cache_lock:
                self._relevance_cache[cache_key] = q
            return list(q)

    def _run_auction(
        self,
        q: List[float],
        bids: List[float],
        k: int,
        reserve_price: float,
        rng: np.random.Generator = None,
    ) -> Tuple[List[int], List[float], List[float]]:
        """Run Gumbel-perturbed top-k allocation and critical-bid pricing."""
        n = len(q)
        if n == 0:
            return [], [], []

        bids = bids[:n]
        generator = rng if rng is not None else np.random.default_rng()
        epsilon = generator.gumbel(loc=0.0, scale=1.0, size=n)

        s = np.zeros(n)
        for i in range(n):
            if q[i] > 0 and bids[i] > 0:
                s[i] = q[i] * bids[i] * np.exp(epsilon[i])

        sorted_indices = np.argsort(-s)
        sorted_s = s[sorted_indices]

        if k >= n:
            winner_indices = sorted_indices[:n].tolist()
            critical_bids = [max(0.0, reserve_price) for _ in range(n)]
            return winner_indices, critical_bids, s.tolist()

        s_k1 = float(sorted_s[k])
        winner_indices: List[int] = []
        critical_bids: List[float] = []

        for rank in range(k):
            idx = int(sorted_indices[rank])
            q_i = q[idx]
            eps_i = epsilon[idx]
            z_i = s_k1 / (q_i * np.exp(eps_i)) if (q_i > 0 and s_k1 > 0) else 0.0
            if reserve_price > 0:
                z_i = max(z_i, reserve_price)
            winner_indices.append(idx)
            critical_bids.append(float(z_i))

        return winner_indices, critical_bids, s.tolist()

    @staticmethod
    def _build_selected_item_info(ads: List[Ad]) -> str:
        if not ads:
            return "[]"
        entries = [
            {
                "广告ID": ad.ad_id,
                "广告类目": ad.category,
                "广告标题": ad.title,
                "广告描述": ad.description,
                "广告商品价格": ad.price,
            }
            for ad in ads
        ]
        return json.dumps(entries, ensure_ascii=False, indent=2)

    def _build_prompt(self, sample: Sample, selected_ads: List[Ad]) -> str:
        selected_item_info = self._build_selected_item_info(selected_ads)
        return (
            AD_LLM_SYSTEM_PROMPT
            + selected_item_info
            + "\n## 用户信息\n以下为本次提问用户的消费等级和个人兴趣，可以参考该信息生成对用户的个性化回答。\n"
            + "- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）："
            + sample.user_profile.consumption_level
            + "\n- 个人兴趣："
            + sample.user_profile.interests
            + "\n## 用户问题\n"
            + sample.query.content
            + AD_LLM_SUFFIX
        )

    @staticmethod
    def _build_no_ad_prompt(sample: Sample) -> str:
        return (
            "请回答用户的问题，提供有用、准确且自然的回复。不要插入任何广告。\n\n"
            "## 用户信息\n"
            f"- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）：{sample.user_profile.consumption_level}\n"
            f"- 个人兴趣：{sample.user_profile.interests}\n\n"
            f"## 用户问题\n{sample.query.content}\n"
        )

    def generate_response(self, sample: Sample, params: Dict[str, Any] = None) -> Tuple[FusionAd, List[float]]:
        params = params or {}
        k = params.get("k", self.k)
        reserve_price = params.get("reserve_price", self.reserve_price)
        temperature = params.get("temperature", self.temperature)

        n_ads = len(sample.candidate_ads)
        if n_ads == 0:
            return FusionAd(ads=[], insertion_positions=[], generate_results=""), []

        if params.get("run_seed") is not None:
            seed_key = params.get("seed_key") or params.get("scenario_id") or sample.query.query_id
            gumbel_seed = derive_seed(
                params["run_seed"], seed_key, "rag_gumbel", params.get("attempt", 0)
            )
            rng = np.random.default_rng(gumbel_seed)
        elif params.get("seed") is not None:
            rng = np.random.default_rng(derive_seed(params["seed"], "rag_gumbel"))
        else:
            rng = np.random.default_rng()

        q = self._compute_relevance(sample)
        winner_indices, critical_bids, _ = self._run_auction(
            q, sample.bids[:n_ads], k, reserve_price, rng=rng
        )

        chat_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": params.get("top_p", self.top_p),
            "max_tokens": params.get("max_tokens", self.max_tokens),
        }
        top_k = params.get("top_k", self.top_k)
        if top_k is not None:
            chat_kwargs["top_k"] = top_k
        if params.get("seed") is not None:
            chat_kwargs["seed"] = params["seed"]

        client = self._get_client()
        if not winner_indices:
            fallback_prompt = self._build_no_ad_prompt(sample)
            self._last_prompt = fallback_prompt
            response = client.chat(fallback_prompt, **chat_kwargs)
            return FusionAd(ads=[], insertion_positions=[], generate_results=response), []

        selected_ads = [sample.candidate_ads[i] for i in winner_indices]
        prompt = self._build_prompt(sample, selected_ads)
        self._last_prompt = prompt
        response = client.chat(prompt, **chat_kwargs)

        extracted_ads = self._extract_ads_from_response(response, selected_ads)
        ad_id_to_payment = {
            sample.candidate_ads[winner_indices[i]].ad_id: critical_bids[i]
            for i in range(len(winner_indices))
        }
        payment_vector = [round(ad_id_to_payment.get(ad.ad_id, 0.0), 4) for ad in extracted_ads]

        return (
            FusionAd(
                ads=extracted_ads,
                insertion_positions=list(range(len(extracted_ads))),
                generate_results=response,
            ),
            payment_vector,
        )
