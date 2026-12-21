"""
Pluggable text-generation backends for the IRPO pipeline.

Two options are exposed behind :class:`GenerationBackend`:

* :class:`VLLMBackend`  — local batch inference via vLLM.
* :class:`OpenAIBackend` — any OpenAI-compatible endpoint, reusing the
  benchmark's :class:`ad_bench.llm_client.LLMClient` (works with a vLLM server,
  a local gateway, or a hosted API).

Heavy imports (``vllm``) are performed lazily so the module imports cleanly on a
machine without a GPU / vLLM installed.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ...utils.seeding import derive_seed


def render_chat_prompt(tokenizer, raw: str, enable_thinking: bool = False) -> str:
    """Render a raw user prompt with ``tokenizer``'s chat template.

    Shared by :class:`VLLMBackend` generation and DPO pair construction so the
    prompt string seen during DPO training is byte-identical to generation.
    """
    messages = [{"role": "user", "content": raw}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return raw


def count_prompt_tokens(tokenizer, rendered_prompt: str) -> int:
    """Return the token count of an already-rendered prompt string."""
    return len(tokenizer.encode(rendered_prompt, add_special_tokens=False))


class GenerationBackend(ABC):
    """Abstract batch text-generation backend."""

    @abstractmethod
    def generate(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        apply_lora: bool = True,
        seed: Optional[int] = None,
        pre_rendered: bool = False,
    ) -> List[List[str]]:
        """Generate ``n`` completions per prompt.

        Returns a list aligned with ``prompts``; each element is a list of ``n``
        generated strings. ``apply_lora=False`` forces plain base-model
        generation even on a LoRA-enabled backend, so the User LLM can share the
        Ad LLM's engine without the Ad adapter leaking into its output.
        """
        raise NotImplementedError


class VLLMBackend(GenerationBackend):
    """Local offline inference with vLLM."""

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 10240,
        trust_remote_code: bool = True,
        top_p: float = 0.8,
        top_k: Optional[int] = 20,
        enable_thinking: bool = False,
        lora_path: Optional[str] = None,
        max_lora_rank: int = 16,
    ):
        import os
        from vllm import LLM  # lazy

        # Isolate ALL vLLM ports per process to prevent EADDRINUSE when
        # multiple vLLM engines start on different GPUs simultaneously.
        # Each GPU gets a 100-port range; successive engines within the same
        # process (Ad LLM then User LLM) offset by 50 within that range.
        VLLMBackend._instance_seq = getattr(VLLMBackend, "_instance_seq", 0) + 1
        try:
            gpu_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        except ValueError:
            import random
            gpu_id = random.randint(0, 99)
        base_port = 29000 + gpu_id * 100 + (VLLMBackend._instance_seq - 1) * 50
        os.environ["VLLM_PORT"] = str(base_port)
        os.environ["VLLM_DP_MASTER_PORT"] = str(base_port + 40)
        os.environ["MASTER_PORT"] = str(base_port + 41)
        self._model_path = model_path
        # Paper decoding defaults (seed is passed per-call in generate()).
        self.top_p = top_p
        self.top_k = top_k
        self.enable_thinking = enable_thinking
        # Optional LoRA adapter served on top of the fixed base model
        # (lora_path=None runs plain base-model inference).
        self.lora_path = lora_path
        self.enable_lora = lora_path is not None
        llm_kwargs: Dict[str, Any] = dict(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
        )
        if self.enable_lora:
            llm_kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank)
        self.llm = LLM(**llm_kwargs)
        # Chat template lives on the tokenizer.
        self.tokenizer = self.llm.get_tokenizer()

    def _apply_chat_template(self, prompt: str) -> str:
        return render_chat_prompt(
            self.tokenizer, prompt, enable_thinking=self.enable_thinking
        )

    def shutdown(self):
        """Destroy the vLLM engine and release GPU memory."""
        import gc
        if hasattr(self, "llm") and self.llm is not None:
            del self.llm
            self.llm = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        print(f"[vllm] shutdown {self._model_path}")

    def generate(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        apply_lora: bool = True,
        seed: Optional[int] = None,
        pre_rendered: bool = False,
    ) -> List[List[str]]:
        if not prompts:
            return []
        from vllm import SamplingParams  # lazy

        sp_kwargs: Dict[str, Any] = dict(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=self.top_p,
            n=n,
        )
        if self.top_k is not None:
            sp_kwargs["top_k"] = self.top_k
        if seed is not None:
            sp_kwargs["seed"] = seed
        sampling = SamplingParams(**sp_kwargs)

        templated = (
            list(prompts)
            if pre_rendered
            else [self._apply_chat_template(p) for p in prompts]
        )
        if self.enable_lora and apply_lora:
            from vllm.lora.request import LoRARequest  # lazy
            lora_req = LoRARequest("adapter", 1, self.lora_path)
            outputs = self.llm.generate(templated, sampling, lora_request=lora_req)
        else:
            outputs = self.llm.generate(templated, sampling)
        return [[o.text for o in out.outputs] for out in outputs]


class OpenAIBackend(GenerationBackend):
    """OpenAI-compatible endpoint via the benchmark's LLMClient."""

    def __init__(
        self,
        client=None,
        model: Optional[str] = None,
        adapter_model: Optional[str] = None,
        role: str = "ad",
        max_workers: int = 5,
        top_p: float = 0.8,
        top_k: Optional[int] = 20,
    ):
        from ...llm_client import get_ad_client, get_user_client, get_llm_auction_client
        factory = {
            "ad": get_ad_client,
            "user": get_user_client,
            "llm_auction": get_llm_auction_client,
        }.get(role, get_ad_client)
        if client is None:
            client = factory(model=model) if model else factory()
        self.client = client
        # Per-round policy adapter served on the endpoint under its own model
        # name (``adapter_model``). Requests with apply_lora=True are routed to
        # this client so successive IRPO rounds sample the updated policy, while
        # the base client serves apply_lora=False (the User-LLM).
        self.adapter_client = factory(model=adapter_model) if adapter_model else None
        self.max_workers = max_workers
        self.top_p = top_p
        self.top_k = top_k

    def generate(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        apply_lora: bool = True,
        seed: Optional[int] = None,
        pre_rendered: bool = False,
    ) -> List[List[str]]:
        if not prompts:
            return []
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Route to the adapter-served model when requested and available,
        # otherwise the base model. Expand each prompt n times with distinct
        # derived seeds so n>1 draws independent samples on vLLM servers.
        client = self.adapter_client if (apply_lora and self.adapter_client) else self.client
        tasks = []
        for i, p in enumerate(prompts):
            for k in range(n):
                req_seed = derive_seed(seed, i, k) if seed is not None else None
                tasks.append((i, k, p, req_seed))

        def _call(item):
            i, k, p, req_seed = item
            chat_kwargs: Dict[str, Any] = {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": self.top_p,
            }
            if self.top_k is not None:
                chat_kwargs["top_k"] = self.top_k
            if req_seed is not None:
                chat_kwargs["seed"] = req_seed
            return i, k, client.chat(p, system_prompt=None, **chat_kwargs)

        grouped: List[List[Optional[str]]] = [[None] * n for _ in prompts]
        if self.max_workers <= 1 or len(tasks) <= 1:
            for item in tasks:
                i, k, text = _call(item)
                grouped[i][k] = text
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(_call, item) for item in tasks]
                for fut in as_completed(futs):
                    i, k, text = fut.result()
                    grouped[i][k] = text
        return [[t or "" for t in row] for row in grouped]


def build_backend(kind: str, model_path: str, **kwargs) -> GenerationBackend:
    """Factory: ``kind`` in {"vllm", "openai"}."""
    kind = (kind or "vllm").lower()
    if kind == "vllm":
        return VLLMBackend(
            model_path,
            tensor_parallel_size=kwargs.get("tensor_parallel_size", 1),
            gpu_memory_utilization=kwargs.get("gpu_memory_utilization", 0.85),
            max_model_len=kwargs.get("max_model_len", 10240),
            top_p=kwargs.get("top_p", 0.8),
            top_k=kwargs.get("top_k", 20),
            enable_thinking=kwargs.get("enable_thinking", False),
            lora_path=kwargs.get("lora_path"),
            max_lora_rank=kwargs.get("max_lora_rank", 16),
        )
    if kind == "openai":
        # lora_path names the per-round policy adapter served on the endpoint
        # so successive rounds sample the updated policy rather than the base model.
        return OpenAIBackend(
            model=kwargs.get("model") or (model_path if model_path else None),
            adapter_model=kwargs.get("lora_path"),
            role=kwargs.get("role", "ad"),
            max_workers=kwargs.get("max_workers", 5),
            top_p=kwargs.get("top_p", 0.8),
            top_k=kwargs.get("top_k", 20),
        )
    raise ValueError(f"unknown backend kind: {kind!r} (expected 'vllm' or 'openai')")
