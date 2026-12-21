"""
Unified LLM client configuration module.
"""

import json
import os
import re
import threading
import time
from typing import Dict, Any, Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - deferred until client instantiation
    OpenAI = None


def _require_openai():
    if OpenAI is None:
        raise ImportError("The 'openai' package is required for API calls. Install via: pip install openai")
    return OpenAI

# If python-dotenv is installed, load the project's .env automatically
# (must run before reading environment variables below).
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

# ─────────────────────────── API configuration ───────────────────────────
# Everything is injected via environment variables; the repo holds no real keys.
# Copy .env.example to .env and fill in your own key/URL/model (see README).
#
# Any OpenAI-compatible endpoint is supported (OpenAI / vLLM / local gateway).
# The "ad-generation LLM", "user-simulation LLM", and "LLM Auction Ad LLM" can be
# configured separately; when not set they fall back to the generic LLM_* config.

# Generic LLM config
DEFAULT_API_KEY = os.environ.get("LLM_API_KEY")
DEFAULT_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# Ad LLM config (ad generation / auction mechanism); falls back to the generic config
AD_DEFAULT_API_KEY = os.environ.get("AD_LLM_API_KEY", DEFAULT_API_KEY)
AD_DEFAULT_BASE_URL = os.environ.get("AD_LLM_BASE_URL", DEFAULT_BASE_URL)
AD_DEFAULT_MODEL = os.environ.get("AD_LLM_MODEL", DEFAULT_MODEL)

# Dedicated Ad LLM config for LLM Auction; falls back to the Ad LLM config
LLM_AUCTION_DEFAULT_API_KEY = os.environ.get("LLM_AUCTION_API_KEY", AD_DEFAULT_API_KEY)
LLM_AUCTION_DEFAULT_BASE_URL = os.environ.get("LLM_AUCTION_BASE_URL", AD_DEFAULT_BASE_URL)
LLM_AUCTION_DEFAULT_MODEL = os.environ.get("LLM_AUCTION_MODEL", AD_DEFAULT_MODEL)

# User LLM config (user-behavior simulation); falls back to the generic config
USER_DEFAULT_API_KEY = os.environ.get("USER_LLM_API_KEY", DEFAULT_API_KEY)
USER_DEFAULT_BASE_URL = os.environ.get("USER_LLM_BASE_URL", DEFAULT_BASE_URL)
USER_DEFAULT_MODEL = os.environ.get("USER_LLM_MODEL", DEFAULT_MODEL)

# Embedding config (RAG relevance). NOTE: a chat model cannot produce embeddings,
# so this MUST point at a real embedding model. Falls back to the generic key/URL
# but the model defaults to an OpenAI embedding model.
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY") or DEFAULT_API_KEY
EMBEDDING_BASE_URL = os.environ.get("EMBEDDING_BASE_URL") or DEFAULT_BASE_URL
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL") or "text-embedding-3-small"
# Optional local SentenceTransformer backend (e.g., downloaded Qwen3-Embedding-0.6B).
# Set e.g. LOCAL_EMBEDDING_MODEL=models/Qwen3-Embedding-0.6B to use it when the API
# embedding endpoint is unavailable, before degrading to the hash fallback.
LOCAL_EMBEDDING_MODEL = os.environ.get("LOCAL_EMBEDDING_MODEL", "")
# When set (1/true/yes), forbid the meaningless hash fallback and raise instead.
# Recommended for reproducible benchmark runs.
STRICT_EMBEDDINGS = os.environ.get("STRICT_EMBEDDINGS", "").lower() in ("1", "true", "yes")

# Logprob-scoring config. Computing log P(text|prompt) for an EXISTING text is only
# possible on a /v1/completions model that supports echo+logprobs (e.g. OpenAI's
# gpt-3.5-turbo-instruct, or a self-hosted vLLM completions endpoint). Chat models
# CANNOT do this. Falls back to the Ad LLM key/URL; the model must be set explicitly.
LOGPROB_API_KEY = os.environ.get("LOGPROB_API_KEY", AD_DEFAULT_API_KEY)
LOGPROB_BASE_URL = os.environ.get("LOGPROB_BASE_URL", AD_DEFAULT_BASE_URL)
LOGPROB_MODEL = os.environ.get("LOGPROB_MODEL", "")

# ─────────────────────────── Default sampling params ───────────────────────────
# Paper defaults: temperature=0.7, top_p=0.8, max_tokens=4096.
# Per-request seeds are derived by callers (ad_bench.utils.seeding.derive_seed);
# LLMClient.chat omits ``seed`` unless explicitly supplied by the caller.
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TOP_P = 0.8



def _parse_optional_bool_env(name: str) -> Optional[bool]:
    val = os.environ.get(name, "").strip().lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    return None


# Optional thinking-mode switch (e.g. LLM_ENABLE_THINKING=0 sets
# chat_template_kwargs={"enable_thinking": False} on Qwen3 / vLLM / SGLang).
# Left None when unset so strict OpenAI endpoints do not receive unknown fields.
DEFAULT_ENABLE_THINKING: Optional[bool] = _parse_optional_bool_env("LLM_ENABLE_THINKING")
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)

# One-time warning de-dup.
_warned_once: set = set()


def _warn_once(msg: str) -> None:
    if msg not in _warned_once:
        _warned_once.add(msg)
        import sys
        print(msg, file=sys.stderr)


# Lazily-loaded local SentenceTransformer backend (shared across clients).
_local_st_model = None
_local_st_failed = False


class LLMClient:
    """Wrapper around OpenAI-compatible LLM calls."""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None,
                 embedding_model: str = None):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = base_url or DEFAULT_BASE_URL
        self.model = model or DEFAULT_MODEL
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        if not self.api_key:
            raise ValueError(
                "No API key found. Configure it via environment variables "
                "(e.g. LLM_API_KEY / AD_LLM_API_KEY / USER_LLM_API_KEY), or copy "
                ".env.example to .env and fill it in. See the README."
            )
        openai_cls = _require_openai()
        self.client = openai_cls(api_key=self.api_key, base_url=self.base_url)
        # Lazily-built dedicated clients (may target a different endpoint/model).
        self._embedding_client: Optional[Any] = None
        self._logprob_client: Optional[Any] = None
        self._client_lock = threading.RLock()
        # Some backends (e.g. SGLang) reject max_tokens=0 on /v1/completions;
        # auto-switches to 1 on the first validation error and stays cached.
        self._echo_min_max_tokens: int = 0
        # Remote prompt-token count cache for endpoints returning text_offset=-1.
        self._prefix_token_count_cache: Dict[Tuple[str, str], int] = {}

    def _get_embedding_client(self):
        if self._embedding_client is None:
            openai_cls = _require_openai()
            self._embedding_client = openai_cls(
                api_key=EMBEDDING_API_KEY or self.api_key,
                base_url=EMBEDDING_BASE_URL or self.base_url,
            )
        return self._embedding_client

    def _get_logprob_client(self):
        if self._logprob_client is None:
            with self._client_lock:
                if self._logprob_client is None:
                    openai_cls = _require_openai()
                    self._logprob_client = openai_cls(
                        api_key=os.environ.get("LOGPROB_API_KEY") or LOGPROB_API_KEY or self.api_key,
                        base_url=os.environ.get("LOGPROB_BASE_URL") or LOGPROB_BASE_URL or self.base_url,
                    )
        return self._logprob_client

    @staticmethod
    def _is_transient_gateway_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        transient_markers = (
            "cannot connect to host",
            "connect call failed",
            "connection error",
            "connection reset",
            "timed out",
            "timeout",
            "502",
            "503",
            "504",
            "rate limit",
            "too many requests",
        )
        return any(m in msg for m in transient_markers)

    def _call_completions_with_retry(self, fn, max_attempts: int = 3):
        last_exc = None
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                last_exc = e
                if attempt + 1 < max_attempts and self._is_transient_gateway_error(e):
                    time.sleep(0.8 * (2 ** attempt))
                    continue
                raise
        raise last_exc

    def _get_remote_prompt_tokens(self, scoring_model: str, prefix: str) -> int:
        """Query and cache the exact prompt token count of `prefix` on the remote endpoint."""
        cache_key = (scoring_model, prefix)
        cached = self._prefix_token_count_cache.get(cache_key)
        if cached is not None:
            return cached
        with self._client_lock:
            cached = self._prefix_token_count_cache.get(cache_key)
            if cached is not None:
                return cached
            resp = self._get_logprob_client().completions.create(
                model=scoring_model,
                prompt=prefix,
                max_tokens=1,
                temperature=0.0,
            )
            if not resp.usage or getattr(resp.usage, "prompt_tokens", None) is None:
                raise RuntimeError(
                    f"model '{scoring_model}' returned neither valid text_offset nor "
                    f"usage.prompt_tokens; cannot locate prompt/text boundary."
                )
            n_prefix = int(resp.usage.prompt_tokens)
            self._prefix_token_count_cache[cache_key] = n_prefix
            return n_prefix

    def chat(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        **kwargs
    ) -> str:
        """
        Send a chat request.
        Returns:
            The text generated by the model.
        """
        if prompt is None:
            raise ValueError("prompt cannot be None")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Only send endpoint-specific fields when explicitly requested (or via env).
        # Copy the mapping so adding fields does not mutate caller options.
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        for field in ("top_k", "chat_template_kwargs"):
            if field in kwargs:
                val = kwargs.pop(field)
                if val is not None:
                    extra_body.setdefault(field, val)
        if DEFAULT_ENABLE_THINKING is not None:
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", DEFAULT_ENABLE_THINKING)
            extra_body["chat_template_kwargs"] = ctk

        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": kwargs.pop("top_p", DEFAULT_TOP_P),
        }
        seed = kwargs.pop("seed", None)
        if seed is not None:
            req_kwargs["seed"] = seed
        if extra_body:
            req_kwargs["extra_body"] = extra_body
        req_kwargs.update(kwargs)

        try:
            response = self.client.chat.completions.create(**req_kwargs)
        except Exception as e:
            # Classify the exception so callers can decide to retry or fall back.
            err_msg = str(e).lower()
            if "timeout" in err_msg or "connection" in err_msg:
                raise ConnectionError(f"LLM API connection/timeout error: {e}") from e
            elif "rate limit" in err_msg or "too many requests" in err_msg:
                raise RuntimeError(f"LLM API rate limited: {e}") from e
            elif "authentication" in err_msg or "unauthorized" in err_msg or "api key" in err_msg:
                raise PermissionError(f"LLM API authentication failed: {e}") from e
            else:
                raise RuntimeError(f"LLM API call failed: {e}") from e

        if not response.choices:
            raise RuntimeError("LLM API returned empty choices")
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("LLM API returned empty content")
        if DEFAULT_ENABLE_THINKING is False:
            content = _THINK_BLOCK_RE.sub("", content)
        return content

    def chat_batch(
        self,
        prompts: List[str],
        system_prompts: List[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_workers: int = 5,
        **kwargs
    ) -> List[str]:
        """
        Send chat requests concurrently in a batch.

        Uses a ThreadPoolExecutor to call chat() concurrently; results are
        returned in input order. If any request fails, the first exception is
        raised.

        Args:
            prompts: list of prompts
            system_prompts: system prompts aligned with `prompts`; padded with
                None when shorter than `prompts`
            max_workers: max concurrency, default 5 (tune to your API rate limit)
        Returns:
            A list of response texts in the same order as `prompts`.
        """
        if not prompts:
            return []

        n = len(prompts)
        if system_prompts is None:
            system_prompts = [None] * n
        elif len(system_prompts) < n:
            system_prompts = list(system_prompts) + [None] * (n - len(system_prompts))

        def _call(idx: int, prompt: str, sys_p: str) -> Tuple[int, str]:
            try:
                resp = self.chat(prompt, sys_p, temperature, max_tokens, **kwargs)
                return idx, resp
            except Exception as e:
                return idx, e

        results: List[Any] = [None] * n
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_call, i, p, s): i
                for i, (p, s) in enumerate(zip(prompts, system_prompts))
            }
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        # Check for and raise the first exception.
        for r in results:
            if isinstance(r, Exception):
                raise r
        return results  # type: ignore

    def generate_with_logprobs_completion(
        self,
        prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        top_p: float = DEFAULT_TOP_P,
        model: str = None,
        length_normalize: bool = False,
        include_logprobs: bool = True,
        **kwargs
    ) -> Tuple[str, float]:
        """
        Generate text via the /v1/completions endpoint and optionally return it
        together with the summed (or per-token mean when ``length_normalize=True``)
        log-probability of the generated tokens.

        This is the generation counterpart of :meth:`get_logprobs`: it runs on the
        SAME completions model, so a mechanism (e.g. MOSAIC) can generate candidate
        responses from π_gen and evaluate π_gen / π_ref / π_i under one model.
        When ``include_logprobs=False``, ``logprobs`` is omitted from the generation
        request and ``0.0`` is returned as a placeholder score (e.g. when π_gen is
        subsequently scored via teacher-forcing in :meth:`get_logprobs_batch`).

        Chat models cannot be used here (no /completions endpoint); configure a
        completions model via LOGPROB_MODEL or pass `model` explicitly.

        Returns:
            (generated text, sum or mean of generated-token log-probabilities, or 0.0)
        """
        if prompt is None:
            raise ValueError("prompt cannot be None")

        gen_model = model or os.environ.get("LOGPROB_MODEL") or LOGPROB_MODEL
        if not gen_model:
            raise RuntimeError(
                "generate_with_logprobs_completion requires a /completions model "
                "with logprobs (a chat model cannot be used). Set LOGPROB_MODEL "
                "(e.g. a self-hosted vLLM completions model) or pass `model`."
            )

        req_kwargs = dict(kwargs)
        if req_kwargs.get("seed") is None:
            req_kwargs.pop("seed", None)
        if not req_kwargs.get("extra_body"):
            req_kwargs.pop("extra_body", None)
        if include_logprobs:
            req_kwargs["logprobs"] = 1

        try:
            response = self._call_completions_with_retry(
                lambda: self._get_logprob_client().completions.create(
                    model=gen_model,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    **req_kwargs
                )
            )
        except Exception as e:
            raise RuntimeError(
                f"generate_with_logprobs_completion failed on model '{gen_model}'. "
                f"It must be a /v1/completions endpoint with logprobs support "
                f"(e.g. self-hosted vLLM). Error: {e}"
            ) from e

        if not response.choices:
            raise RuntimeError("completions API returned empty choices")
        choice = response.choices[0]
        text = choice.text
        if text is None:
            raise RuntimeError("completions API returned empty text")

        if not include_logprobs:
            return text, 0.0

        logprob_sum = float("-inf")
        lp = choice.logprobs
        if lp and lp.token_logprobs:
            valid_lps = [x for x in lp.token_logprobs if x is not None]
            if valid_lps:
                total_lp = sum(valid_lps)
                logprob_sum = total_lp / len(valid_lps) if length_normalize else total_lp

        return text, logprob_sum

    def generate_completions_batch(self, prompt: str, n: int, model: str = None,
                                   length_normalize: bool = False,
                                   include_logprobs: bool = True,
                                   **kwargs) -> List[Tuple[str, float]]:
        """Generate n candidates in one request; preserve choice index ordering."""
        import math
        scoring_model = model or os.environ.get("LOGPROB_MODEL") or LOGPROB_MODEL
        if not scoring_model or n < 1:
            raise ValueError("A completions model and positive n are required")
        req_kwargs = dict(kwargs)
        if req_kwargs.get("seed") is None:
            req_kwargs.pop("seed", None)
        if not req_kwargs.get("extra_body"):
            req_kwargs.pop("extra_body", None)
        if include_logprobs:
            req_kwargs["logprobs"] = 1
        response = self._call_completions_with_retry(
            lambda: self._get_logprob_client().completions.create(
                model=scoring_model, prompt=prompt, n=n, **req_kwargs))
        choices = sorted(response.choices, key=lambda c: c.index)
        if [c.index for c in choices] != list(range(n)):
            raise RuntimeError("Batch generation returned missing/duplicate choice indices")
        results = []
        for choice in choices:
            if not choice.text:
                raise RuntimeError("Batch generation returned empty text")
            if not include_logprobs:
                results.append((choice.text, 0.0))
                continue
            if not choice.logprobs or not choice.logprobs.token_logprobs:
                raise RuntimeError("Batch generation returned empty text or missing logprobs")
            valid_lps = [x for x in choice.logprobs.token_logprobs if x is not None]
            if not valid_lps:
                raise RuntimeError("Batch generation returned empty text or missing logprobs")
            score = sum(valid_lps) / len(valid_lps) if length_normalize else sum(valid_lps)
            if not math.isfinite(score):
                raise RuntimeError("Batch generation returned non-finite logprobs")
            results.append((choice.text, score))
        return results

    def get_logprobs_batch(self, full_prompts: List[str], prefix_counts: List[int],
                           full_counts: List[int], model: str = None,
                           length_normalize: bool = False) -> List[float]:
        """Score with a matching local tokenizer; usage counts are batch aggregates.

        Explicit per-choice input lengths exclude generated tokens, including when
        the backend omits a stop token. Invalid/missing scores fail the batch.
        When ``length_normalize=True``, return per-token mean log-probability.
        """
        import math
        if not (len(full_prompts) == len(prefix_counts) == len(full_counts)):
            raise ValueError("Batch input lengths must match")
        if not full_prompts:
            return []
        scoring_model = model or os.environ.get("LOGPROB_MODEL") or LOGPROB_MODEL
        if not scoring_model:
            raise ValueError("LOGPROB_MODEL is required")
        response = self._call_completions_with_retry(
            lambda: self._get_logprob_client().completions.create(
                model=scoring_model, prompt=full_prompts, max_tokens=1,
                echo=True, logprobs=1, temperature=0.0))
        choices = sorted(response.choices, key=lambda c: c.index)
        if [c.index for c in choices] != list(range(len(full_prompts))):
            raise RuntimeError("Batch scoring returned missing/duplicate choice indices")
        if not response.usage or response.usage.prompt_tokens != sum(full_counts):
            raise RuntimeError("Remote input token count differs from local tokenizer")
        scores = []
        for choice, start, end in zip(choices, prefix_counts, full_counts):
            lps = choice.logprobs.token_logprobs if choice.logprobs else None
            if lps is None or not (0 <= start < end <= len(lps)):
                raise RuntimeError("Invalid batch token boundary or missing logprobs")
            selected = lps[start:end]
            if any(x is None or not math.isfinite(x) for x in selected):
                raise RuntimeError("Missing/non-finite candidate token logprobs")
            total = sum(selected)
            scores.append(total / len(selected) if length_normalize else total)
        return scores

    def get_logprobs(
        self,
        prompt: str,
        text: str,
        system_prompt: str = None,
        model: str = None,
        prefix_token_count: Optional[int] = None,
        full_token_count: Optional[int] = None,
        length_normalize: bool = False,
        **kwargs
    ) -> float:
        """
        Compute the exact log-probability log P(text|prompt) of an EXISTING `text`
        given `prompt`.

        This is only possible on a /v1/completions endpoint that supports
        ``echo=True`` together with ``logprobs`` — e.g. OpenAI's
        ``gpt-3.5-turbo-instruct`` or a self-hosted vLLM / SGLang completions
        endpoint. Chat models (gpt-4o-mini, etc.) CANNOT score a given text: the
        chat API does not return logprobs for a caller-supplied assistant message.

        Compatibility handling:
        - Backends that require ``max_tokens >= 1`` (e.g. SGLang) automatically
          fall back from ``max_tokens=0`` to ``max_tokens=1`` and trim the extra
          generated token via ``usage.prompt_tokens``.
        - Backends that populate ``text_offset`` with ``-1`` (e.g. SGLang) slice
          at the exact prompt token boundary using ``prefix_token_count`` (when
          provided by a caller sharing the model's tokenizer) or a cached remote
          prompt-token count for ``prefix``.

        Returns:
            The sum of `text`'s token log-probabilities (a negative float).
        """
        if prompt is None or text is None:
            raise ValueError("prompt and text cannot be None")
        if text == "":
            return 0.0

        scoring_model = model or os.environ.get("LOGPROB_MODEL") or LOGPROB_MODEL
        if not scoring_model:
            raise RuntimeError(
                "get_logprobs requires a completions model that supports "
                "echo+logprobs (log P(text|prompt) cannot be computed with a chat "
                "model). Set LOGPROB_MODEL (e.g. gpt-3.5-turbo-instruct) and, if "
                "needed, LOGPROB_BASE_URL / LOGPROB_API_KEY. See the README."
            )

        prefix = (f"{system_prompt}\n\n" if system_prompt else "") + prompt
        full = prefix + text
        boundary = len(prefix)

        req_max_tokens = self._echo_min_max_tokens
        client = self._get_logprob_client()
        try:
            response = self._call_completions_with_retry(
                lambda: client.completions.create(
                    model=scoring_model,
                    prompt=full,
                    max_tokens=req_max_tokens,
                    echo=True,
                    logprobs=1,
                    temperature=0.0,
                    **kwargs
                )
            )
        except Exception as e:
            err_str = str(e).lower()
            if req_max_tokens == 0 and "max_tokens" in err_str:
                self._echo_min_max_tokens = 1
                req_max_tokens = 1
                try:
                    response = self._call_completions_with_retry(
                        lambda: client.completions.create(
                            model=scoring_model,
                            prompt=full,
                            max_tokens=1,
                            echo=True,
                            logprobs=1,
                            temperature=0.0,
                            **kwargs
                        )
                    )
                except Exception as retry_err:
                    raise RuntimeError(
                        f"get_logprobs failed on model '{scoring_model}'. It must be a "
                        f"/v1/completions endpoint supporting echo+logprobs. Error: {retry_err}"
                    ) from retry_err
            else:
                raise RuntimeError(
                    f"get_logprobs failed on model '{scoring_model}'. It must be a "
                    f"/v1/completions endpoint supporting echo+logprobs "
                    f"(e.g. gpt-3.5-turbo-instruct or self-hosted vLLM/SGLang). Error: {e}"
                ) from e

        if not response.choices:
            raise RuntimeError("logprob scoring returned empty choices")
        lp = response.choices[0].logprobs
        if lp is None or lp.token_logprobs is None:
            raise RuntimeError(
                f"model '{scoring_model}' returned no echo logprobs; it does not "
                f"support scoring an existing text."
            )

        # Restrict strictly to the echoed input tokens (drop any extra token
        # generated when req_max_tokens == 1).
        total_returned = len(lp.token_logprobs)
        if response.usage and getattr(response.usage, "prompt_tokens", None):
            n_prompt_tokens = min(int(response.usage.prompt_tokens), total_returned)
        elif req_max_tokens > 0 and total_returned > req_max_tokens:
            n_prompt_tokens = total_returned - req_max_tokens
        else:
            n_prompt_tokens = total_returned

        prompt_lps = lp.token_logprobs[:n_prompt_tokens]
        prompt_offsets = lp.text_offset[:n_prompt_tokens] if lp.text_offset else None

        has_valid_offsets = bool(
            prompt_offsets and any(o is not None and o >= 0 for o in prompt_offsets)
        )

        import math

        total = 0.0
        counted = 0
        if (
            prefix_token_count is not None
            and full_token_count is not None
            and n_prompt_tokens == full_token_count
            and 0 <= prefix_token_count < full_token_count
        ):
            # Exact local-tokenizer span verified against remote prompt_tokens:
            # mirrors get_logprobs_batch identically, including BPE boundary merges.
            selected = prompt_lps[prefix_token_count:full_token_count]
            if any(x is None or not math.isfinite(x) for x in selected):
                raise RuntimeError("Missing/non-finite candidate token logprobs")
            total = sum(selected)
            counted = len(selected)
        elif has_valid_offsets:
            for token_lp, offset in zip(prompt_lps, prompt_offsets):
                if offset is not None and boundary <= offset < len(full) and token_lp is not None:
                    if not math.isfinite(token_lp):
                        raise RuntimeError("Non-finite candidate token logprob")
                    total += token_lp
                    counted += 1
        else:
            # Some backends (e.g. SGLang) return text_offset = [-1, -1, ...].
            # Slice by exact prompt token boundary instead of character offsets.
            if prefix_token_count is not None and 0 < prefix_token_count <= n_prompt_tokens:
                n_prefix = prefix_token_count
            else:
                n_prefix = self._get_remote_prompt_tokens(scoring_model, prefix)
            for token_lp in prompt_lps[n_prefix:n_prompt_tokens]:
                if token_lp is not None:
                    if not math.isfinite(token_lp):
                        raise RuntimeError("Non-finite candidate token logprob")
                    total += token_lp
                    counted += 1

        if counted == 0:
            raise RuntimeError(
                "no text tokens were scored (prompt/text boundary mismatch)"
            )
        return (total / counted) if length_normalize else total

    def get_embeddings(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """
        Get embedding vectors for a batch of texts.

        Prefers the API's embeddings endpoint; if the API does not support it or
        the call fails, falls back to a local character-bigram hash vector.

        Args:
            texts: texts to encode
        Returns:
            Embedding vectors in the same order as the input.
        """
        if not texts:
            return []

        # Filter out None / empty strings but keep placeholders to preserve order.
        valid_indices = []
        valid_texts = []
        for idx, t in enumerate(texts):
            if t and isinstance(t, str):
                valid_indices.append(idx)
                valid_texts.append(t)

        if not valid_texts:
            return self._fallback_embeddings(texts)

        def _scatter(vecs):
            full = [None] * len(texts)
            for vi, emb in zip(valid_indices, vecs):
                full[vi] = emb
            for idx in range(len(texts)):
                if full[idx] is None:
                    full[idx] = [0.0] * len(vecs[0]) if vecs else [0.0] * 128
            return full

        # Strategy 1: the API embeddings endpoint, using the dedicated embedding
        # model (NOT the chat model — a chat model cannot embed).
        # Send one string per request (some gateways reject list inputs) and
        # default encoding_format="float" for broad OpenAI-compatible support.
        max_workers = kwargs.pop("max_workers", 5)
        req_kwargs = dict(kwargs)
        req_kwargs.setdefault("encoding_format", "float")
        try:
            emb_client = self._get_embedding_client()

            def _embed_one(idx_text: Tuple[int, str]) -> Tuple[int, List[float]]:
                i, text = idx_text
                resp = emb_client.embeddings.create(
                    model=self.embedding_model,
                    input=text,
                    **req_kwargs
                )
                if not resp.data:
                    raise RuntimeError("embedding API returned empty data")
                return i, resp.data[0].embedding

            if len(valid_texts) == 1:
                _, single_vec = _embed_one((0, valid_texts[0]))
                vecs = [single_vec]
            else:
                vecs = [None] * len(valid_texts)
                workers = max(1, min(max_workers, len(valid_texts)))
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(_embed_one, (i, t))
                        for i, t in enumerate(valid_texts)
                    ]
                    for fut in as_completed(futures):
                        i, emb = fut.result()
                        vecs[i] = emb
            return _scatter(vecs)
        except Exception as e:
            _warn_once(
                f"[LLMClient] embedding API failed "
                f"(model={self.embedding_model}): {e}"
            )

        # Strategy 2: local SentenceTransformer backend (if configured/available).
        local = self._local_embeddings(valid_texts)
        if local is not None:
            return _scatter(local)

        # Strategy 3: hash fallback — relevance is NOT meaningful. Never silent.
        if STRICT_EMBEDDINGS:
            raise RuntimeError(
                "No embedding backend available and STRICT_EMBEDDINGS is set. "
                "Configure EMBEDDING_MODEL (+ EMBEDDING_BASE_URL/EMBEDDING_API_KEY) "
                "or LOCAL_EMBEDDING_MODEL (e.g. models/Qwen3-Embedding-0.6B)."
            )
        _warn_once(
            "[LLMClient] WARNING: falling back to hash embeddings — RAG relevance "
            "is NOT meaningful and results are not reproducible. Configure "
            "EMBEDDING_MODEL or LOCAL_EMBEDDING_MODEL (see README)."
        )
        return self._fallback_embeddings(texts)

    def _local_embeddings(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Encode with a local SentenceTransformer model if LOCAL_EMBEDDING_MODEL
        is configured and loadable; otherwise return None."""
        global _local_st_model, _local_st_failed
        if not LOCAL_EMBEDDING_MODEL or _local_st_failed:
            return None
        if _local_st_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                _local_st_model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
            except Exception as e:
                _local_st_failed = True
                _warn_once(
                    f"[LLMClient] local embedding model unavailable "
                    f"(LOCAL_EMBEDDING_MODEL={LOCAL_EMBEDDING_MODEL}): {e}"
                )
                return None
        try:
            vecs = _local_st_model.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vecs]
        except Exception as e:
            _warn_once(f"[LLMClient] local embedding encode failed: {e}")
            return None

    @staticmethod
    def _fallback_embeddings(texts: List[str], dim: int = 128) -> List[List[float]]:
        """
        Local fallback embedding: a hashed-frequency vector over character
        bigrams. Requires no external model, so relevance can still be computed
        when no embedding API is available.
        """
        import numpy as np
        embeddings = []
        for text in texts:
            if not text or not isinstance(text, str):
                embeddings.append([0.0] * dim)
                continue
            vec = np.zeros(dim)
            lowered = text.lower()
            for i in range(len(lowered) - 1):
                bigram = lowered[i:i + 2]
                h = hash(bigram) % dim
                vec[h] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec.tolist())
        return embeddings

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute the cosine similarity of two vectors."""
        import numpy as np
        vec_a = np.array(a)
        vec_b = np.array(b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# Global singletons
_ad_client: Optional[LLMClient] = None
_llm_auction_client: Optional[LLMClient] = None
_user_client: Optional[LLMClient] = None


def get_ad_client(**kwargs) -> LLMClient:
    """Get the Ad LLM client (for ad selection / auction mechanisms).

    Config precedence: passed kwargs > AD_LLM_* env vars > LLM_* env vars > code defaults.
    """
    global _ad_client
    if _ad_client is None:
        merged = {
            "api_key": kwargs.get("api_key", AD_DEFAULT_API_KEY),
            "base_url": kwargs.get("base_url", AD_DEFAULT_BASE_URL),
            "model": kwargs.get("model", AD_DEFAULT_MODEL),
        }
        # Keep any extra kwargs the caller may have passed.
        for k, v in kwargs.items():
            if k not in merged:
                merged[k] = v
        _ad_client = LLMClient(**merged)
    return _ad_client


def get_llm_auction_client(**kwargs) -> LLMClient:
    """Get the LLM Auction Ad LLM client.

    Config precedence: passed kwargs > LLM_AUCTION_* env vars > code defaults.
    """
    global _llm_auction_client
    if _llm_auction_client is None:
        merged = {
            "api_key": kwargs.get("api_key", LLM_AUCTION_DEFAULT_API_KEY),
            "base_url": kwargs.get("base_url", LLM_AUCTION_DEFAULT_BASE_URL),
            "model": kwargs.get("model", LLM_AUCTION_DEFAULT_MODEL),
        }
        for k, v in kwargs.items():
            if k not in merged:
                merged[k] = v
        _llm_auction_client = LLMClient(**merged)
    return _llm_auction_client


def get_user_client(**kwargs) -> LLMClient:
    """Get the User LLM client (for user-behavior simulation).

    Config precedence: passed kwargs > USER_LLM_* env vars > LLM_* env vars > code defaults.
    """
    global _user_client
    if _user_client is None:
        merged = {
            "api_key": kwargs.get("api_key", USER_DEFAULT_API_KEY),
            "base_url": kwargs.get("base_url", USER_DEFAULT_BASE_URL),
            "model": kwargs.get("model", USER_DEFAULT_MODEL),
        }
        # Keep any extra kwargs the caller may have passed.
        for k, v in kwargs.items():
            if k not in merged:
                merged[k] = v
        _user_client = LLMClient(**merged)
    return _user_client
