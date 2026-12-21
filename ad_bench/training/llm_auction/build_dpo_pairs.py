"""
Phase-2a: DPO preference-pair construction.

For every training sample:
  1. pre-render the chat-templated prompt (shared with VLLMBackend so DPO training
     sees the exact prompt format used during generation and evaluation);
  2. sample M responses from the current policy (Ad-LLM) with a dedicated stage seed;
  3. score all M responses in a single batched pCTR call via
     :func:`ad_bench.training.llm_auction.reward.compute_reward_batch`;
  4. build winner-vs-losers pairs with reward gap >= delta.

Output is a JSONL of ``{prompt, raw_prompt, chosen, rejected, reward_w, reward_l}``.
"""

from typing import List, Optional
import warnings

from .backends import (
    GenerationBackend,
    build_backend,
    count_prompt_tokens,
    render_chat_prompt,
)
from .config import PCTRConfig
from .data import load_samples, write_jsonl
from .prompts import build_ad_prompt
from .reward import build_dpo_pairs, compute_reward_batch


def _resolve_tokenizer(ad_backend: Optional[GenerationBackend], ad_llm_model: str, tokenizer=None):
    if tokenizer is not None:
        return tokenizer
    backend_tok = getattr(ad_backend, "tokenizer", None)
    if backend_tok is not None:
        return backend_tok
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ad_llm_model, trust_remote_code=True)


def build_pairs(
    input_path: str,
    pctr_model,
    output_path: str,
    ad_backend: Optional[GenerationBackend] = None,
    ad_llm_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    ad_lora_path: Optional[str] = None,
    backend: str = "vllm",
    num_samples: int = 5,
    delta_threshold: float = 10.0,
    lambda_coef: float = 1.0,
    ad_count_penalty: float = 10.0,
    format_error_penalty: float = 500.0,
    ad_temperature: float = 0.7,
    ad_max_tokens: int = 4096,
    top_p: float = 0.8,
    top_k: Optional[int] = 20,
    seed: Optional[int] = 1,
    shuffle_seed: Optional[int] = None,
    enable_thinking: bool = False,
    max_prompt_len: int = 6144,
    max_model_len: int = 10240,
    shard_index: int = 0,
    num_shards: int = 1,
    tokenizer=None,
) -> str:
    """Sample, score, and pair; write pre-rendered DPO pairs to ``output_path`` (JSONL)."""
    samples = load_samples(input_path, shuffle_seed=shuffle_seed)
    if num_shards > 1:
        samples = samples[shard_index::num_shards]
        print(f"[dpo-pairs] shard {shard_index}/{num_shards}: {len(samples)} samples")
    else:
        print(f"[dpo-pairs] loaded {len(samples)} samples")

    if ad_backend is None:
        ad_backend = build_backend(
            backend,
            ad_llm_model,
            role="ad",
            max_model_len=max_model_len,
            top_p=top_p,
            top_k=top_k,
            enable_thinking=enable_thinking,
            lora_path=ad_lora_path,
        )

    tok = _resolve_tokenizer(ad_backend, ad_llm_model, tokenizer=tokenizer)

    kept_samples = []
    kept_raw_prompts: List[str] = []
    kept_rendered_prompts: List[str] = []
    skipped_long = 0

    for idx, s in enumerate(samples):
        raw = build_ad_prompt(s)
        rendered = render_chat_prompt(tok, raw, enable_thinking=enable_thinking)
        if max_prompt_len and max_prompt_len > 0:
            n_tok = count_prompt_tokens(tok, rendered)
            if n_tok > max_prompt_len:
                skipped_long += 1
                warnings.warn(
                    f"[dpo-pairs] skipping prompt #{idx}: {n_tok} tokens > max_prompt_len={max_prompt_len}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
        kept_samples.append(s)
        kept_raw_prompts.append(raw)
        kept_rendered_prompts.append(rendered)

    if skipped_long:
        print(
            f"[dpo-pairs] skipped {skipped_long}/{len(samples)} prompts exceeding max_prompt_len={max_prompt_len}"
        )

    # Pass pre-rendered prompts directly to vLLM; for OpenAI chat endpoints, send raw prompts
    # (the chat endpoint applies its own chat template) while still storing rendered prompt for DPO.
    is_chat_api = backend == "openai" and getattr(ad_backend, "tokenizer", None) is None
    gen_prompts = kept_raw_prompts if is_chat_api else kept_rendered_prompts
    sampled = (
        ad_backend.generate(
            gen_prompts,
            n=num_samples,
            temperature=ad_temperature,
            max_tokens=ad_max_tokens,
            seed=seed,
            pre_rendered=not is_chat_api,
        )
        if gen_prompts
        else []
    )

    all_pairs = []
    for s, raw_prompt, rendered_prompt, responses in zip(
        kept_samples, kept_raw_prompts, kept_rendered_prompts, sampled
    ):
        if not responses:
            continue
        rewards = compute_reward_batch(
            responses,
            s,
            pctr_model,
            lambda_coef=lambda_coef,
            ad_count_penalty=ad_count_penalty,
            format_error_penalty=format_error_penalty,
        )
        all_pairs.extend(
            build_dpo_pairs(
                rendered_prompt,
                responses,
                rewards,
                delta_threshold=delta_threshold,
                raw_prompt=raw_prompt,
            )
        )

    n = write_jsonl(output_path, all_pairs)
    print(f"[dpo-pairs] wrote {n} preference pairs -> {output_path}")
    return output_path


def main(argv: Optional[List[str]] = None):
    import argparse
    from .train_pctr import load_pctr

    p = argparse.ArgumentParser(description="LLM-Auction DPO pair construction")
    p.add_argument("--input_path", required=True)
    p.add_argument("--pctr_ckpt", required=True, help="path to pCTR model.pt")
    p.add_argument("--output_path", default="dpo_pairs.jsonl")
    p.add_argument("--ad_llm_model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument(
        "--ad_lora_path",
        default=None,
        help="LoRA adapter to serve on top of the base Ad LLM",
    )
    p.add_argument("--text_embedding_model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--backend", default="vllm", choices=["vllm", "openai"])
    p.add_argument("--num_samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--shuffle_seed", type=int, default=None)
    p.add_argument("--max_prompt_len", type=int, default=6144)
    p.add_argument("--delta_threshold", type=float, default=10.0)
    p.add_argument("--lambda_coef", type=float, default=1.0)
    p.add_argument("--ad_count_penalty", type=float, default=10.0)
    p.add_argument("--format_error_penalty", type=float, default=500.0)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="this process's shard id in [0, num_shards)",
    )
    p.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="total shards; samples[shard_index::num_shards]",
    )
    args = p.parse_args(argv)

    pctr_model = load_pctr(
        PCTRConfig(text_embedding_model=args.text_embedding_model, device=args.device),
        args.pctr_ckpt,
    )
    build_pairs(
        input_path=args.input_path,
        pctr_model=pctr_model,
        output_path=args.output_path,
        ad_llm_model=args.ad_llm_model,
        ad_lora_path=args.ad_lora_path,
        backend=args.backend,
        num_samples=args.num_samples,
        seed=args.seed,
        shuffle_seed=args.shuffle_seed,
        max_prompt_len=args.max_prompt_len,
        delta_threshold=args.delta_threshold,
        lambda_coef=args.lambda_coef,
        ad_count_penalty=args.ad_count_penalty,
        format_error_penalty=args.format_error_penalty,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
