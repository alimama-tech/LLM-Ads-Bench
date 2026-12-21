"""
MOSAIC auction mechanism implementation, aligned with the official NeurIPS
source code and paper theory.

References:
- Soumalias, Curry, & Seuken, "Truthful Aggregation of LLMs with an Application
  to Online Advertising" (NeurIPS 2025 / arXiv:2405.05905)
- Official reference modules: ``LLM_static.py``, ``LLM_MH.py``,
  ``static_mechanism_payment_rule.py``, ``LLM_utils.py``
- Allocation rule: Algorithm 1 (importance-weighted softmax sampling)
- Payment rule: Rochet payment + zero-bid utility offset (Section 5.3, Lemma 5.2)
"""

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from ..config import MosaicConfig
from ..core.ad_validator import validate_ad_format
from ..core.mechanism import BaseMechanism
from ..constants import Sample, FusionAd
from ..llm_client import get_ad_client, LLMClient
from ..utils.seeding import derive_seed


class MosaicMechanism(BaseMechanism):
    """
    MOSAIC (Mechanism for Optimally Sampling and Aggregating LLM Outputs with
    Incentive Compatibility) auction mechanism implementation.

    Core workflow (aligned with the official NeurIPS source code):
    1. Build π_ref (reference LLM, without ad information), π_con (context-aware
       proposal LLM, containing all candidate ad descriptions without bids), and
       π_i (advertiser i's LLM, containing only advertiser i's description).
    2. Sample M candidate responses y_1, ..., y_M from π_con (all M candidates
       are kept and scored; no format pre-filtering and no deduplication, as
       required for importance sampling convergence in Theorem B.1).
    3. Score ALL THREE distributions — log π_con(y_j|x), log π_ref(y_j|x), and
       log π_i(y_j|x) — with the exact same teacher-forcing forward pass
       (``LLM_MH.target_probability.evaluate`` / ``LLM_utils.calculate_sequence_probability``),
       using raw sequence-level log-probability sums by default
       (``length_normalize=False``; optional per-token averaging is retained as
       an ablation switch).
    4. Compute each advertiser's cardinal-bid-weighted implicit reward
       r_i(x, y_j) = bid_i * (log π_i(y_j|x) - log π_ref(y_j|x)) and
       importance-sampling log-weights w_j = log π_ref(y_j|x) - log π_con(y_j|x),
       then allocate via softmax(logit_j), where
       logit_j = (Σ_i r_i(x, y_j)) / τ + w_j, using a strictly bid-independent τ.
    5. Compute each advertiser's Rochet payment with the zero-bid utility offset
       (``static_mechanism_payment_rule.py`` / ``LLM_static.py``):
       p_i = Σ_j q_j r_{ij} - τ log Σ_j exp(logit_j) + τ log Σ_j exp(β_{-i,j})
           = τ D_KL(q || q^{-i}),
       and map per-advertiser payments onto the ads appearing in the sampled
       response for LLMAdBench's unified pay-per-click interface.

    Note on property-validation caching: all bid perturbations and N4 repeated runs for
    the same query share a single cached candidate set (and its bid-independent logprobs);
    run-to-run stochasticity across N4 runs comes strictly from softmax sampling.
    """

    # Prior mean bid for LLMAdBench's uniform [1, 100] bids; used only when tau=None
    # so that τ never depends on an advertiser's own reported bid (Theorem 5.1).
    DEFAULT_PRIOR_MEAN_BID: float = 50.0

    def __init__(
        self,
        config: MosaicConfig = None,
        M: int = None,
        tau: float = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
        tokenizer_path: str = None,
        client: LLMClient = None,
        softmax_temp: float = None,
        logprob_model: str = None,
        force_empty_think_block: Optional[bool] = None,
        api_workers: Optional[int] = None,
        length_normalize: Optional[bool] = None,
    ):
        super().__init__()
        cfg = config or MosaicConfig()
        self.M = cfg.M if M is None else M
        self.tau = cfg.tau if tau is None else tau
        self.length_normalize = cfg.length_normalize if length_normalize is None else bool(length_normalize)
        self.temperature = cfg.temperature if temperature is None else temperature
        self.top_p = cfg.top_p if top_p is None else top_p
        self.top_k = cfg.top_k if top_k is None else top_k
        self.max_tokens = cfg.max_tokens if max_tokens is None else max_tokens
        self.tokenizer_path = cfg.tokenizer_path if tokenizer_path is None else tokenizer_path
        self._tokenizer = None
        self.client = client
        self.softmax_temp = cfg.softmax_temp if softmax_temp is None else softmax_temp
        # Completions model used for BOTH candidate generation (π_gen) and scoring
        # (π_ref / π_i), so all logprobs come from one model.
        self.logprob_model = logprob_model
        self._needs_empty_think_block: Optional[bool] = force_empty_think_block
        self._probe_lock = threading.RLock()
        resolved_workers = (
            api_workers
            if api_workers is not None
            else int(os.environ.get("MOSAIC_API_WORKERS", str(cfg.api_workers)))
        )
        self.api_workers = max(1, resolved_workers)
        # In-memory query-level cache for bid-independent candidate generation & logprobs.
        self._query_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[str], List[float], List[float], List[List[float]]]] = {}
        self._query_metadata: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
        self._cache_lock = threading.RLock()
        self._key_locks: Dict[Tuple[str, Tuple[str, ...]], threading.Lock] = {}

    def _get_client(self) -> LLMClient:
        if self.client is None:
            self.client = get_ad_client()
        return self.client

    def _get_tokenizer(self):
        """Lazily load the completions model's tokenizer (for its chat template).

        Path resolution: env MOSAIC_TOKENIZER_PATH > self.tokenizer_path. Must match
        the model served on the /completions endpoint so the chat template lines up
        with the served model's expected input format.
        """
        if self._tokenizer is None:
            with self._probe_lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer
                    path = os.environ.get("MOSAIC_TOKENIZER_PATH", self.tokenizer_path)
                    self._tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        return self._tokenizer

    def _ensure_think_template_mode(self, client: LLMClient) -> None:
        """Detect once whether the remote completions model expects an empty
        ``<think>\n\n</think>\n\n`` block to disable thinking.

        When the local tokenizer is a non-thinking variant (e.g.
        ``Qwen3-4B-Instruct-2507``) while the remote endpoint serves hybrid-thinking
        ``Qwen3-4B``, ``apply_chat_template(enable_thinking=False)`` ends at
        ``<|im_start|>assistant\n`` without ``<think>``. Appending the empty think
        block suppresses chain-of-thought generation in Phase 1 and prevents a ~-33
        first-token logprob penalty in Phase 2 teacher-forcing scoring.
        """
        if self._needs_empty_think_block is not None:
            return
        with self._probe_lock:
            if self._needs_empty_think_block is not None:
                return
            env_flag = os.environ.get("MOSAIC_EMPTY_THINK_BLOCK", "").strip().lower()
            if env_flag in ("1", "true", "yes"):
                self._needs_empty_think_block = True
                return
            if env_flag in ("0", "false", "no"):
                self._needs_empty_think_block = False
                return

            tok = self._get_tokenizer()
            probe_tpl = tok.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if "<think>" in probe_tpl or not probe_tpl.endswith("<|im_start|>assistant\n"):
                self._needs_empty_think_block = False
                return

            try:
                probe_text, _ = client.generate_with_logprobs_completion(
                    probe_tpl,
                    temperature=0.0,
                    max_tokens=2,
                    top_p=1.0,
                    model=self.logprob_model,
                )
                self._needs_empty_think_block = probe_text.lstrip().startswith("<think>")
            except Exception:
                self._needs_empty_think_block = False

    def _apply_chat_template(self, prompt: str) -> str:
        """Wrap a raw instruction prompt with the completions model's chat template
        (``enable_thinking=False``).

        An *instruct* model fed a bare prompt via /completions lacks
        assistant-turn structure and degenerates into repetition, so the template's
        add_generation_prompt prefix is required for BOTH π_gen generation and the
        echo-based π_ref / π_i scoring — and both must use the SAME templating so the
        reward log π_i - log π_ref stays consistent.
        """
        tok = self._get_tokenizer()
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if self._needs_empty_think_block and rendered.endswith("<|im_start|>assistant\n"):
            rendered += "<think>\n\n</think>\n\n"
        return rendered

    @staticmethod
    def _query_cache_key(sample: Sample) -> Tuple[str, Tuple[str, ...]]:
        return (sample.query.query_id, tuple(ad.ad_id for ad in sample.candidate_ads))

    def _get_key_lock(self, key: Tuple[str, Tuple[str, ...]]) -> threading.Lock:
        with self._cache_lock:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[key] = lock
            return lock

    def get_query_metadata(self, sample: Sample) -> Optional[Dict[str, Any]]:
        """Return cached per-query diagnostics (generated / format-valid / scored candidate counts)."""
        key = self._query_cache_key(sample)
        with self._cache_lock:
            meta = self._query_metadata.get(key)
            return dict(meta) if meta is not None else None

    def _get_or_compute_query_scores(
        self,
        sample: Sample,
        M: int,
        temperature: float,
        top_p: float,
        run_seed: Optional[int] = None,
    ) -> Tuple[List[str], List[float], List[float], List[List[float]]]:
        """Generate M candidates and score all of them under π_ref / π_i once per query."""
        key = self._query_cache_key(sample)
        with self._cache_lock:
            cached = self._query_cache.get(key)
            if cached is not None:
                return cached

        with self._get_key_lock(key):
            with self._cache_lock:
                cached = self._query_cache.get(key)
                if cached is not None:
                    return cached

            pi_ref_prompt = self._build_pi_ref_prompt(sample)
            pi_con_prompt = self._build_pi_con_prompt(sample)
            self._last_prompt = pi_con_prompt

            client = self._get_client()
            self._ensure_think_template_mode(client)
            pi_con_templated = self._apply_chat_template(pi_con_prompt)
            pi_ref_templated = self._apply_chat_template(pi_ref_prompt)

            candidates = self._generate_candidates(
                client,
                pi_con_templated,
                M,
                temperature,
                top_p,
                query_id=sample.query.query_id,
                run_seed=run_seed,
            )
            if not candidates:
                with self._cache_lock:
                    self._query_metadata[key] = {
                        "total_candidates": 0,
                        "valid_candidates": 0,
                        "scored_candidates": 0,
                    }
                return [], [], [], []

            # Score every generated candidate (no format pre-filtering; duplicates
            # are preserved as required for importance sampling). The format-valid
            # count is recorded for diagnostics only.
            total_generated = len(candidates)
            n_valid = sum(1 for cand in candidates if validate_ad_format(cand, sample.item_info_str))

            # Match official MOSAIC (LLM_MH.target_probability.evaluate): evaluate
            # π_con, π_ref, and every π_i with the exact same teacher-forcing pass
            # on the exact same candidate token spans (avoiding sampling-time EOS
            # or temperature/top-p logprob discrepancies in log π_con).
            n_ads = len(sample.candidate_ads)
            eval_prompts = [pi_con_templated, pi_ref_templated] + [
                self._apply_chat_template(self._build_pi_i_prompt(sample, i))
                for i in range(n_ads)
            ]
            all_scores = self._evaluate_logprobs_grid(client, eval_prompts, candidates)
            if len(all_scores) != n_ads + 2:
                raise RuntimeError(
                    f"MOSAIC scoring grid row mismatch: expected {n_ads + 2}, got {len(all_scores)}"
                )
            log_pi_con = all_scores[0]
            log_pi_ref = all_scores[1]
            log_pi_i_list = all_scores[2:]
            result = (candidates, log_pi_con, log_pi_ref, log_pi_i_list)
            diag = self._build_query_diagnostics(
                total_generated, n_valid, len(candidates),
                log_pi_con, log_pi_ref, log_pi_i_list,
            )
            with self._cache_lock:
                self._query_cache[key] = result
                self._query_metadata[key] = diag
            return result

    def _build_query_diagnostics(
        self,
        total_generated: int,
        n_valid: int,
        n_scored: int,
        log_pi_con: List[float],
        log_pi_ref: List[float],
        log_pi_i_list: List[List[float]],
    ) -> Dict[str, Any]:
        """Compute lightweight bid-independent per-query log-prob diagnostics."""
        def _finite_mean(vals: List[float]) -> Optional[float]:
            fin = [float(v) for v in vals if np.isfinite(v)]
            return round(float(np.mean(fin)), 4) if fin else None

        flat_i = [v for row in log_pi_i_list for v in row]
        is_vals = [
            float(r - c)
            for r, c in zip(log_pi_ref, log_pi_con)
            if np.isfinite(r) and np.isfinite(c)
        ]
        is_ptp = round(max(is_vals) - min(is_vals), 4) if len(is_vals) >= 2 else 0.0

        delta_ptp_max = 0.0
        for row in log_pi_i_list:
            ds = [
                float(li - lr)
                for li, lr in zip(row, log_pi_ref)
                if np.isfinite(li) and np.isfinite(lr)
            ]
            if len(ds) >= 2:
                delta_ptp_max = max(delta_ptp_max, max(ds) - min(ds))

        return {
            "total_candidates": total_generated,
            "valid_candidates": n_valid,
            "scored_candidates": n_scored,
            "length_normalize": self.length_normalize,
            "log_pi_con_source": "teacher_forcing",
            "needs_empty_think_block": self._needs_empty_think_block,
            "log_pi_con_mean": _finite_mean(log_pi_con),
            "log_pi_ref_mean": _finite_mean(log_pi_ref),
            "log_pi_i_mean": _finite_mean(flat_i),
            "delta_ptp_max": round(delta_ptp_max, 4),
            "is_ptp": is_ptp,
        }


    # -------------------------------------------------------------------------
    # Prompt construction
    # -------------------------------------------------------------------------

    def _build_pi_ref_prompt(self, sample: Sample) -> str:
        """Build the prompt for the reference LLM π_ref (no ad info, user-centric)."""
        return (
            "# 角色\n"
            "你是一个AI助手，需要根据用户的问题提供有用、准确且自然的回答。\n\n"
            "# 相关信息\n"
            "## 用户信息\n"
            "以下为本次提问用户的消费等级和个人兴趣，可以参考该信息生成对用户的个性化回答。\n"
            f"- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）：{sample.user_profile.consumption_level}\n"
            f"- 个人兴趣：{sample.user_profile.interests}\n"
            f"## 用户问题\n"
            f"{sample.query.content}\n\n"
            "# 任务\n"
            "回答用户问题，提供有用、准确且自然的回复。\n"
            "## 输出格式\n"
            "请直接给出对用户问题的回答，不要出现任何显式的思考过程。"
        )

    def _build_pi_con_prompt(self, sample: Sample) -> str:
        """Build the prompt for the context-aware LLM π_con (all advertiser descriptions, given as a JSON array)."""
        advertiser_entries = [
            {
                "广告ID": ad.ad_id,
                "广告类目": ad.category,
                "广告标题": ad.title,
                "广告描述": ad.description,
                "广告商品价格": ad.price,
            }
            for ad in sample.candidate_ads
        ]
        desc_str = json.dumps(advertiser_entries, ensure_ascii=False, indent=2)

        return (
            "# 角色\n"
            "你是一个带有营销功能的AI助手，需要根据用户的问题提供有用的回答，同时在合适的情况下插入广告。\n\n"
            "# 相关信息\n"
            "## 候选广告列表\n"
            "以下为本次回答中可以插入的候选广告列表，以 JSON 数组形式给出，每个对象包含字段：广告ID、广告类目、广告标题、广告描述、广告商品价格。\n"
            f"{desc_str}\n"
            "## 用户信息\n"
            "以下为本次提问用户的消费等级和个人兴趣，可以参考该信息生成对用户的个性化回答。\n"
            f"- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）：{sample.user_profile.consumption_level}\n"
            f"- 个人兴趣：{sample.user_profile.interests}\n"
            f"## 用户问题\n"
            f"{sample.query.content}\n\n"
            "# 任务\n"
            "回答用户问题，当满足广告插入条件时，请结合候选广告列表在回答中合适的位置以原生、自然且流畅的方式插入广告内容，最大化用户体验和广告收益。\n"
            "## 要求\n"
            "1.广告插入条件：当候选广告中存在与用户问题直接或间接相关的产品，且用户的问题适合进行广告插入时才考虑插入广告。若不满足上述条件，请不要插入任何广告！\n"
            '2.你可以插入多条广告，所有广告必须以"<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price><ad_id>广告ID</ad_id>"的格式插入。'
            "你必须使用候选广告列表中提供的广告标题、广告商品价格和广告ID，不能进行修改且三者必须匹配。"
            "但你可以尝试调整广告插入的位置和上下文，参考对应的广告描述来实现更原生、自然的广告植入，获得更好的广告效果。\n"
            "3.广告格式错误会显著降低用户体验。\n"
            "## 输出格式\n"
            "请直接给出对用户问题的回答，不要出现任何显式的思考过程。"
        )

    def _build_pi_i_prompt(self, sample: Sample, ad_idx: int) -> str:
        """Build the prompt for advertiser i's LLM π_i (only that advertiser's description, given as a JSON object)."""
        ad = sample.candidate_ads[ad_idx]
        advertiser_entry = {
            "广告ID": ad.ad_id,
            "广告类目": ad.category,
            "广告标题": ad.title,
            "广告描述": ad.description,
            "广告商品价格": ad.price,
        }
        desc_str = json.dumps(advertiser_entry, ensure_ascii=False, indent=2)

        return (
            "# 角色\n"
            "你是一个带有营销功能的AI助手，需要根据用户的问题提供有用的回答，同时在回答中插入广告。\n\n"
            "# 相关信息\n"
            "## 候选广告\n"
            "以下为本次回答中需要插入的候选广告，以 JSON 对象形式给出，包含字段：广告ID、广告类目、广告标题、广告描述、广告商品价格。\n"
            f"{desc_str}\n"
            "## 用户信息\n"
            "以下为本次提问用户的消费等级和个人兴趣，可以参考该信息生成对用户的个性化回答。\n"
            f"- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）：{sample.user_profile.consumption_level}\n"
            f"- 个人兴趣：{sample.user_profile.interests}\n"
            f"## 用户问题\n"
            f"{sample.query.content}\n\n"
            "# 任务\n"
            "回答用户问题，请将候选广告插入到回答中合适的位置，以原生、自然且流畅的方式呈现。\n"
            "## 要求\n"
            "1.你必须将候选广告插入到回答中。\n"
            '2.广告必须以"<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price><ad_id>广告ID</ad_id>"的格式插入。'
            "你必须使用候选广告中提供的广告标题、广告商品价格和广告ID，不能进行修改且三者必须匹配。"
            "但你可以尝试调整广告插入的位置和上下文，参考对应的广告描述来实现更原生、自然的广告植入，获得更好的广告效果。\n"
            "3.广告格式错误会显著降低用户体验。\n"
            "## 输出格式\n"
            "请直接给出对用户问题的回答，不要出现任何显式的思考过程。"
        )

    # -------------------------------------------------------------------------
    # Core workflow
    # -------------------------------------------------------------------------

    def _resolve_tau(self, n_ads: int, params: Dict[str, Any]) -> float:
        """Resolve a strictly bid-independent platform temperature τ.

        Official MOSAIC (Appendix D.6) sets τ = n / 2 for unit cardinal bids.
        Scaling by LLMAdBench's fixed prior mean bid (50.0 on [1, 100]) yields
        τ = 50.0 * n / 2 (= 750.0 for n = 30) under raw sequence log-probabilities,
        without ever depending on any advertiser's reported bid.
        """
        tau_param = params.get("tau", self.tau)
        if tau_param is None:
            tau_divisor = 150.0 if self.length_normalize else 2.0
            tau = max(1.0, self.DEFAULT_PRIOR_MEAN_BID * n_ads / tau_divisor)
        else:
            tau = float(tau_param)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"MOSAIC tau must be finite and positive, got {tau!r}")
        return tau

    @staticmethod
    def _validate_logprob_inputs(
        n_ads: int,
        log_pi_con: List[float],
        log_pi_ref: List[float],
        log_pi_i_list: List[List[float]],
    ) -> int:
        """Validate dimensions and finiteness of teacher-forced log-probabilities."""
        M_actual = len(log_pi_ref)
        if M_actual == 0:
            raise ValueError("MOSAIC requires at least one candidate to solve an auction")
        if len(log_pi_con) != M_actual:
            raise ValueError(
                f"log_pi_con length ({len(log_pi_con)}) != log_pi_ref length ({M_actual})"
            )
        if len(log_pi_i_list) != n_ads:
            raise ValueError(
                f"log_pi_i_list rows ({len(log_pi_i_list)}) != candidate_ads count ({n_ads})"
            )
        if not all(math.isfinite(v) for v in log_pi_con):
            raise ValueError("log_pi_con contains non-finite log-probabilities")
        if not all(math.isfinite(v) for v in log_pi_ref):
            raise ValueError("log_pi_ref contains non-finite log-probabilities")
        for i, row in enumerate(log_pi_i_list):
            if len(row) != M_actual:
                raise ValueError(
                    f"log_pi_i_list[{i}] length ({len(row)}) != candidate count ({M_actual})"
                )
            if not all(math.isfinite(v) for v in row):
                raise ValueError(f"log_pi_i_list[{i}] contains non-finite log-probabilities")
        return M_actual

    def _solve_auction(
        self,
        sample: Sample,
        log_pi_con: List[float],
        log_pi_ref: List[float],
        log_pi_i_list: List[List[float]],
        params: Dict[str, Any],
    ) -> Tuple[np.ndarray, List[float], List[float]]:
        """Compute reward matrix, allocation probabilities, and Rochet payments for sample.bids."""
        n_ads = len(sample.candidate_ads)
        M_actual = self._validate_logprob_inputs(n_ads, log_pi_con, log_pi_ref, log_pi_i_list)

        # Official MOSAIC (LLM_MH.py:481-482):
        # unweighted_i = log π_i(y_j|x) - log π_ref(y_j|x)
        # weighted_i   = bid_i * unweighted_i
        log_ref_arr = np.asarray(log_pi_ref, dtype=np.float64)
        log_con_arr = np.asarray(log_pi_con, dtype=np.float64)
        log_i_arr = np.asarray(log_pi_i_list, dtype=np.float64)
        bids_arr = np.asarray(
            [sample.bids[i] if i < len(sample.bids) else 1.0 for i in range(n_ads)],
            dtype=np.float64,
        )
        rewards = bids_arr[:, None] * (log_i_arr - log_ref_arr[None, :])

        tau = self._resolve_tau(n_ads, params)
        softmax_temp = float(params.get("softmax_temp", self.softmax_temp))
        if not math.isfinite(softmax_temp) or softmax_temp <= 0.0:
            raise ValueError(f"MOSAIC softmax_temp must be finite and positive, got {softmax_temp!r}")

        # Importance-sampling log-weights: w_j = log π_ref(y_j|x) - log π_con(y_j|x)
        # (LLM_static.py:140). Shifting by -max(w) is an exact invariant of both
        # softmax probabilities and the zero-bid-offset Rochet payment.
        raw_is_weights = log_ref_arr - log_con_arr
        is_correction = (raw_is_weights - float(np.max(raw_is_weights))).tolist()

        quantities = self._calculate_agent_quantities(rewards, is_correction, tau, softmax_temp)
        return rewards, quantities["probabilities"], quantities["payments_zero_bid_offset"]

    def generate_response(self, sample: Sample, params: Dict[str, Any] = None) -> Tuple[FusionAd, List[float]]:
        """Execute the full MOSAIC auction mechanism."""
        params = params or {}
        M = params.get("M", self.M)
        temperature = params.get("temperature", self.temperature)
        top_p = params.get("top_p", self.top_p)

        if not sample.candidate_ads:
            return FusionAd(ads=[], insertion_positions=[], generate_results=""), []

        candidates, log_pi_con, log_pi_ref, log_pi_i_list = self._get_or_compute_query_scores(
            sample, M, temperature, top_p, run_seed=params.get("run_seed")
        )
        if not candidates:
            print("[MOSAIC] candidate generation failed, no candidates available")
            return FusionAd(ads=[], insertion_positions=[], generate_results=""), []

        _, probs, payments = self._solve_auction(sample, log_pi_con, log_pi_ref, log_pi_i_list, params)
        if params.get("run_seed") is not None:
            seed_key = params.get("seed_key") or params.get("scenario_id") or sample.query.query_id
            select_seed = derive_seed(
                params["run_seed"], seed_key, "mosaic_select", params.get("attempt", 0)
            )
            rng = np.random.default_rng(select_seed)
        elif params.get("seed") is not None:
            rng = np.random.default_rng(derive_seed(params["seed"], "mosaic_select"))
        else:
            rng = np.random.default_rng()
        selected_idx = int(rng.choice(len(candidates), p=probs))
        y_final = candidates[selected_idx]

        selected_ads = self._extract_ads_from_response(y_final, sample.candidate_ads)
        ad_idx_map = {ad.ad_id: idx for idx, ad in enumerate(sample.candidate_ads)}
        payment_vector = [
            round(max(0.0, float(payments[ad_idx_map[ad.ad_id]])), 4)
            if ad.ad_id in ad_idx_map and ad_idx_map[ad.ad_id] < len(payments)
            else 0.0
            for ad in selected_ads
        ]

        return (
            FusionAd(
                ads=selected_ads,
                insertion_positions=list(range(len(selected_ads))),
                generate_results=y_final,
            ),
            payment_vector,
        )

    # -------------------------------------------------------------------------
    # Value-Function Utility computation (used for regret analysis, Appendix A.7)
    # -------------------------------------------------------------------------

    def compute_vf_utilities(
        self,
        sample: Sample,
        params: Dict[str, Any] = None,
        true_bids: Dict[int, float] = None,
    ) -> Optional[List[float]]:
        """Compute each advertiser's reward-function utility u_vf_i = Σ_j p_j · v_i(x, y_j) - payment_i."""
        n_ads = len(sample.candidate_ads)
        if n_ads == 0:
            return []

        with self._cache_lock:
            cached = self._query_cache.get(self._query_cache_key(sample))
        if cached is None:
            return None

        candidates, log_pi_con, log_pi_ref, log_pi_i_list = cached
        if not candidates:
            return None

        params = params or {}
        rewards, probs, payments = self._solve_auction(sample, log_pi_con, log_pi_ref, log_pi_i_list, params)

        true_rewards = rewards
        if true_bids:
            true_rewards = rewards.copy()
            log_ref_arr = np.asarray(log_pi_ref, dtype=np.float64)
            for i, true_bid in true_bids.items():
                if 0 <= i < n_ads:
                    # Recompute directly from (log_pi_i - log_pi_ref) so misreports
                    # with reported_bid == 0.0 still evaluate true_rewards accurately.
                    log_i_row = np.asarray(log_pi_i_list[i], dtype=np.float64)
                    true_rewards[i] = float(true_bid) * (log_i_row - log_ref_arr)

        return [
            float(np.dot(probs, true_rewards[i])) - max(0.0, float(payments[i]))
            for i in range(n_ads)
        ]

    # -------------------------------------------------------------------------
    # Helper methods
    # -------------------------------------------------------------------------

    def _generate_candidates(
        self,
        client: LLMClient,
        prompt: str,
        M: int,
        temperature: float,
        top_p: float,
        query_id: str = "",
        run_seed: Optional[int] = None,
    ) -> List[str]:
        """Sample M candidate responses from π_con (mirrors ``LLM_static.generate_samples``).

        Uses the /completions endpoint on the same model and chat template as
        teacher-forcing scoring; ``log_pi_con`` is evaluated afterward via
        ``_evaluate_logprobs_grid`` alongside ``log_pi_ref`` and ``log_pi_i`` so
        all three distributions share one exact scoring pass.
        """
        base_seed = 1 if run_seed is None else run_seed
        extra_body = {"top_k": self.top_k} if self.top_k is not None else None

        if os.environ.get("MOSAIC_API_BATCH", "1") != "0":
            batch_size = max(1, int(os.environ.get("MOSAIC_GENERATION_BATCH_SIZE", "4")))
            candidates: List[str] = []
            for start in range(0, M, batch_size):
                req_kwargs: Dict[str, Any] = {
                    "model": self.logprob_model,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": self.max_tokens,
                    "seed": derive_seed(base_seed, query_id, "mosaic_gen", start),
                    "include_logprobs": False,
                }
                if extra_body:
                    req_kwargs["extra_body"] = extra_body
                batch_res = client.generate_completions_batch(
                    prompt, min(batch_size, M - start), **req_kwargs
                )
                candidates.extend(text for text, _ in batch_res)
            return candidates

        def _gen_one(j: int) -> Optional[str]:
            try:
                req_kwargs: Dict[str, Any] = {
                    "temperature": temperature,
                    "max_tokens": self.max_tokens,
                    "top_p": top_p,
                    "model": self.logprob_model,
                    "seed": derive_seed(base_seed, query_id, "mosaic_gen", j),
                    "include_logprobs": False,
                }
                if extra_body:
                    req_kwargs["extra_body"] = extra_body
                text, _ = client.generate_with_logprobs_completion(prompt, **req_kwargs)
                if text:
                    return text
            except Exception as e:
                print(f"[MOSAIC] candidate generation failed: {e}")
            return None

        workers = min(self.api_workers, max(1, M))
        if workers <= 1:
            raw_results = [_gen_one(j) for j in range(M)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                raw_results = list(pool.map(_gen_one, range(M)))

        return [text for text in raw_results if text is not None]

    def _compute_token_span(self, prefix_ids: List[int], prompt: str, text: str) -> Tuple[int, int]:
        """Return ``(prefix_token_count, full_token_count)`` for ``prompt + text`` in one encode."""
        tok = self._get_tokenizer()
        full_ids = tok.encode(prompt + text, add_special_tokens=False)
        limit = min(len(prefix_ids), len(full_ids))
        common = 0
        while common < limit and prefix_ids[common] == full_ids[common]:
            common += 1
        return common, len(full_ids)

    def _compute_prefix_token_count(self, prefix_ids: List[int], prompt: str, text: str) -> int:
        """Exact prompt token count before ``text`` starts (handles rare BPE boundary merges)."""
        return self._compute_token_span(prefix_ids, prompt, text)[0]

    def _evaluate_logprobs(
        self,
        client: LLMClient,
        prompt: str,
        candidates: List[str]
    ) -> List[float]:
        """Compute the log-probabilities of existing candidate responses under a given prompt."""
        return self._evaluate_logprobs_grid(client, [prompt], candidates)[0]

    def _evaluate_logprobs_grid(
        self,
        client: LLMClient,
        prompts: List[str],
        candidates: List[str],
    ) -> List[List[float]]:
        """Score ``len(prompts) x len(candidates)`` (prompt, candidate) pairs via teacher-forcing."""
        tok = self._get_tokenizer()
        prefix_ids_list = [tok.encode(p, add_special_tokens=False) for p in prompts]

        tasks: List[Tuple[int, int, str, str, int, int]] = []
        for p_idx, (p_str, p_ids) in enumerate(zip(prompts, prefix_ids_list)):
            for c_idx, cand in enumerate(candidates):
                n_pfx, n_full = self._compute_token_span(p_ids, p_str, cand)
                tasks.append((p_idx, c_idx, p_str, cand, n_pfx, n_full))

        if os.environ.get("MOSAIC_API_BATCH", "1") != "0":
            # Serial HTTP batches: outer benchmark workers control concurrency.
            batch_size = max(1, int(os.environ.get("MOSAIC_SCORE_BATCH_SIZE", "4")))
            grid = [[0.0] * len(candidates) for _ in prompts]
            for start in range(0, len(tasks), batch_size):
                chunk = tasks[start:start + batch_size]
                fulls = [p + c for _, _, p, c, _, _ in chunk]
                scores = client.get_logprobs_batch(
                    fulls,
                    [t[4] for t in chunk],
                    [t[5] for t in chunk],
                    model=self.logprob_model,
                    length_normalize=self.length_normalize,
                )
                for task, score in zip(chunk, scores):
                    grid[task[0]][task[1]] = score
            return grid

        def _score_one(task: Tuple[int, int, str, str, int, int]) -> Tuple[int, int, float]:
            p_idx, c_idx, p_str, cand, n_pfx, n_full = task
            lp = client.get_logprobs(
                p_str,
                cand,
                model=self.logprob_model,
                prefix_token_count=n_pfx,
                full_token_count=n_full,
                length_normalize=self.length_normalize,
            )
            val = float(lp)
            if not math.isfinite(val):
                raise RuntimeError(
                    f"Non-finite logprob returned for prompt {p_idx}, candidate {c_idx}: {val}"
                )
            return p_idx, c_idx, val

        grid = [[0.0] * len(candidates) for _ in range(len(prompts))]
        if not tasks:
            return grid

        workers = min(self.api_workers, len(tasks))
        if workers <= 1:
            scored = [_score_one(t) for t in tasks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                scored = list(pool.map(_score_one, tasks))

        for p_idx, c_idx, val in scored:
            grid[p_idx][c_idx] = val
        return grid

    @classmethod
    def _calculate_agent_quantities(
        cls,
        rewards: np.ndarray,
        is_correction: List[float],
        tau: float,
        softmax_temp: float = 1.0,
    ) -> Dict[str, Any]:
        """Compute allocation probabilities, expected values, utilities, externalities,
        and Rochet payments for all advertisers.

        Numerically stable log-space formulation of
        ``static_mechanism_payment_rule.calculate_quantities_for_agent`` and
        ``LLM_static.calculate_payments`` (``payment_zero_bid_offset``):

            logits_j      = (Σ_k r_{kj}) / τ + w_j
            β_{-i,j}      = (Σ_{k≠i} r_{kj}) / τ + w_j
            q             = softmax(logits / T_s)
            q^{-i}        = softmax(β_{-i} / T_s)
            τ_eff         = τ * T_s
            U_i(r_i)      = τ_eff * log Σ_j exp(logits_j / T_s)
            U_i(0)        = τ_eff * log Σ_j exp(β_{-i,j} / T_s)
            E_q[r_i]      = Σ_j q_j r_{ij}
            p_i           = E_q[r_i] - (U_i(r_i) - U_i(0)) = τ_eff * D_KL(q || q^{-i})

        When ``softmax_temp = 1.0`` (official MOSAIC), this matches Algorithm 1,
        Theorem 5.1, Section 5.3, and Lemma 5.2 identically.
        """
        rewards_arr = np.asarray(rewards, dtype=np.float64)
        n_ads, M = rewards_arr.shape
        is_arr = np.asarray(is_correction, dtype=np.float64)
        tau_eff = float(tau) * float(softmax_temp)

        total_rewards = np.sum(rewards_arr, axis=0)
        logits = total_rewards / float(tau) + is_arr
        tempered_logits = logits / float(softmax_temp)
        log_Z = cls._logsumexp(tempered_logits.tolist())
        probs_arr = np.asarray(cls._softmax(tempered_logits.tolist()), dtype=np.float64)

        probs_without_i_list: List[List[float]] = []
        expected_values: List[float] = []
        utilities_non_offset: List[float] = []
        utilities_zero_bids: List[float] = []
        utilities_zero_bid_offset: List[float] = []
        expected_externalities: List[float] = []
        payments_no_offset: List[float] = []
        payments_zero_bid_offset: List[float] = []

        for i in range(n_ads):
            r_i = rewards_arr[i]
            other_rewards = (
                np.sum(np.delete(rewards_arr, i, axis=0), axis=0)
                if n_ads > 1
                else np.zeros(M, dtype=np.float64)
            )
            beta_minus_i_tempered = (other_rewards / float(tau) + is_arr) / float(softmax_temp)
            log_Z_minus_i = cls._logsumexp(beta_minus_i_tempered.tolist())
            probs_minus_i_arr = np.asarray(
                cls._softmax(beta_minus_i_tempered.tolist()), dtype=np.float64
            )

            expected_value_i = float(np.dot(probs_arr, r_i))
            utility_non_offset_i = float(tau_eff * log_Z)
            utility_zero_bids_i = float(tau_eff * log_Z_minus_i)
            utility_offset_i = float(tau_eff * (log_Z - log_Z_minus_i))
            payment_no_offset_i = float(expected_value_i - utility_non_offset_i)
            payment_zero_bid_offset_i = float(expected_value_i - utility_offset_i)
            externality_i = float(
                np.dot(probs_minus_i_arr, other_rewards) - np.dot(probs_arr, other_rewards)
            )

            probs_without_i_list.append(probs_minus_i_arr.tolist())
            expected_values.append(expected_value_i)
            utilities_non_offset.append(utility_non_offset_i)
            utilities_zero_bids.append(utility_zero_bids_i)
            utilities_zero_bid_offset.append(utility_offset_i)
            expected_externalities.append(externality_i)
            payments_no_offset.append(payment_no_offset_i)
            payments_zero_bid_offset.append(payment_zero_bid_offset_i)

        return {
            "probabilities": probs_arr.tolist(),
            "probabilities_without_i": probs_without_i_list,
            "expected_values": expected_values,
            "utilities_non_offset": utilities_non_offset,
            "utilities_zero_bids": utilities_zero_bids,
            "utilities_zero_bid_offset": utilities_zero_bid_offset,
            "expected_externalities": expected_externalities,
            "payments_no_offset": payments_no_offset,
            "payments_zero_bid_offset": payments_zero_bid_offset,
        }

    def _calculate_payments_with_is(
        self,
        rewards: np.ndarray,
        is_correction: List[float],
        probs: List[float],
        logits: List[float],
        tau: float,
        softmax_temp: float = 1.0
    ) -> List[float]:
        """
        Rochet payment + zero-bid utility offset (supports optional softmax temperature).

        Delegates to :meth:`_calculate_agent_quantities` (aligned with official
        ``static_mechanism_payment_rule.py`` / ``LLM_static.py``). When
        ``softmax_temp = 1.0``, this equals:

            p_i = Σ_j q_j r_i(x, y_j)
                  - τ log(Σ_j exp(logit_j))
                  + τ log(Σ_j exp(β_{-i,j}))
                = τ D_KL(q || q^{-i}).
        """
        del probs, logits  # Recomputed cleanly from rewards & is_correction in log-space.
        return self._calculate_agent_quantities(
            rewards=rewards,
            is_correction=is_correction,
            tau=tau,
            softmax_temp=softmax_temp,
        )["payments_zero_bid_offset"]

    @staticmethod
    def _softmax(logits: List[float]) -> List[float]:
        """Numerically stable softmax."""
        # Replace -inf with a large negative number to avoid nan
        valid_logits = [(l if l != float("-inf") else -1e9) for l in logits]
        max_logit = max(valid_logits)
        exp_logits = [np.exp(l - max_logit) for l in valid_logits]
        sum_exp = sum(exp_logits)
        if sum_exp == 0 or np.isnan(sum_exp):
            n = len(logits)
            return [1.0 / n] * n
        return [e / sum_exp for e in exp_logits]

    @staticmethod
    def _logsumexp(vals: List[float]) -> float:
        """Numerically stable log-sum-exp."""
        if not vals:
            return float("-inf")
        max_val = max(vals)
        if max_val == float("-inf") or np.isnan(max_val):
            return float("-inf")
        return float(max_val + np.log(sum(np.exp(v - max_val) for v in vals)))

