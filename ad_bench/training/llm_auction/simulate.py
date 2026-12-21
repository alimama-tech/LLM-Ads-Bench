"""
Phase-1 simulation: online data collection for the pCTR model.

For every training sample:
  1. the Ad-LLM (current policy) generates M ad responses using ``ad_seed``;
  2. format-compliant ad-bearing responses are sent to the User-LLM using ``user_seed``;
  3. User-LLM feedback is validated strictly via :meth:`BaseUserLLM.validate_feedback_strict`:
     invalid / unparseable responses are dropped (never imputed as click=0), and ads
     after an ``exit`` action receive click=0;
  4. each shown ad (up to ``AD_COUNT_LIMIT``) is expanded into a pCTR row
     ``{query_id, user_id, ad_id, user_query, ad_response, click}``.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import warnings

from ...constants import AD_COUNT_LIMIT, FusionAd
from ...core.ad_validator import validate_ad_format
from ...core.user_llm import BaseUserLLM, FeedbackComplianceError, parse_feedback_json
from ...utils.seeding import derive_seed
from .backends import (
    GenerationBackend,
    build_backend,
    count_prompt_tokens,
    render_chat_prompt,
)
from .config import SimulationConfig
from .data import load_samples, write_jsonl
from .prompts import build_ad_prompt, build_user_prompt
from .reward import extract_shown_ads


def _filter_by_prompt_len(
    raw_prompts: List[str],
    tokenizer,
    max_prompt_len: int,
    enable_thinking: bool,
    role: str,
):
    """Render prompts with ``tokenizer`` (when present) and skip those exceeding ``max_prompt_len``."""
    if tokenizer is None:
        return list(range(len(raw_prompts))), list(raw_prompts), False, 0

    kept_indices: List[int] = []
    rendered_kept: List[str] = []
    skipped = 0
    for idx, raw in enumerate(raw_prompts):
        rendered = render_chat_prompt(tokenizer, raw, enable_thinking=enable_thinking)
        if max_prompt_len and max_prompt_len > 0:
            n_tok = count_prompt_tokens(tokenizer, rendered)
            if n_tok > max_prompt_len:
                skipped += 1
                warnings.warn(
                    f"[sim] skipping {role} prompt #{idx}: {n_tok} tokens > max_prompt_len={max_prompt_len}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
        kept_indices.append(idx)
        rendered_kept.append(rendered)
    return kept_indices, rendered_kept, True, skipped


def run_simulation(
    config: SimulationConfig,
    ad_backend: Optional[GenerationBackend] = None,
    user_backend: Optional[GenerationBackend] = None,
    shard_index: int = 0,
    num_shards: int = 1,
) -> str:
    """Run the Ad-LLM + User-LLM simulation, writing pCTR rows to JSONL and stats to JSON."""
    samples = load_samples(config.input_path, shuffle_seed=config.shuffle_seed)
    if num_shards > 1:
        samples = samples[shard_index::num_shards]
        print(f"[sim] shard {shard_index}/{num_shards}: {len(samples)} samples")
    else:
        print(f"[sim] loaded {len(samples)} samples")

    ad_seed = (
        config.ad_seed
        if config.ad_seed is not None
        else derive_seed(config.seed, "simulate_ad")
    )
    user_seed = (
        config.user_seed
        if config.user_seed is not None
        else derive_seed(config.seed, "simulate_user")
    )

    # When User-LLM is a different model from Ad-LLM, shut down Ad-LLM to free
    # VRAM before loading User-LLM.
    _owns_ad = ad_backend is None
    _owns_user = user_backend is None
    _separate_user = (
        config.user_llm_model != config.ad_llm_model and user_backend is None
    )

    if ad_backend is None:
        ad_backend = build_backend(
            config.backend,
            config.ad_llm_model,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_model_len=config.max_model_len,
            top_p=config.top_p,
            top_k=config.top_k,
            enable_thinking=config.enable_thinking,
            lora_path=config.ad_lora_path,
            role="ad",
        )

    # 1) Ad-LLM: M responses per sample (skipping prompts exceeding max_prompt_len).
    raw_ad_prompts = [build_ad_prompt(s) for s in samples]
    ad_tok = getattr(ad_backend, "tokenizer", None)
    kept_ad_idx, ad_prompts_in, ad_pre_rendered, skipped_long_ad = _filter_by_prompt_len(
        raw_ad_prompts,
        ad_tok,
        config.max_prompt_len,
        config.enable_thinking,
        role="ad",
    )
    kept_samples = [samples[i] for i in kept_ad_idx]
    ad_out = (
        ad_backend.generate(
            ad_prompts_in,
            n=config.num_responses_per_query,
            temperature=config.ad_temperature,
            max_tokens=config.ad_max_tokens,
            seed=ad_seed,
            pre_rendered=ad_pre_rendered,
        )
        if ad_prompts_in
        else []
    )

    # 2) Flatten ad-bearing responses (filtering out format-non-compliant ones by default).
    total_responses = 0
    no_ad_responses = 0
    non_compliant_responses = 0
    flat_samples, flat_shown, flat_responses, raw_user_prompts = [], [], [], []
    for s, responses in zip(kept_samples, ad_out):
        profile = s.profile_without_keywords or s.user_profile.full_profile
        for resp in responses:
            total_responses += 1
            shown = extract_shown_ads(resp, s.candidate_ads)[:AD_COUNT_LIMIT]
            if not shown:
                no_ad_responses += 1
                continue
            if config.filter_compliant and not validate_ad_format(resp, s.item_info_str):
                non_compliant_responses += 1
                continue
            flat_samples.append(s)
            flat_shown.append(shown)
            flat_responses.append(resp)
            raw_user_prompts.append(build_user_prompt(profile, s.query.content, resp))

    print(
        f"[sim] {len(raw_user_prompts)} compliant ad-bearing responses "
        f"(total={total_responses}, no_ad={no_ad_responses}, "
        f"non_compliant={non_compliant_responses}, skipped_long_ad={skipped_long_ad})"
    )

    # Release Ad-LLM VRAM before loading a separate User-LLM.
    if _separate_user and _owns_ad and hasattr(ad_backend, "shutdown"):
        ad_backend.shutdown()
        ad_backend = None

    # 3) Build User backend (deferred until Ad-LLM VRAM is freed).
    if user_backend is None:
        if config.user_llm_model == config.ad_llm_model:
            user_backend = ad_backend
        else:
            user_backend = build_backend(
                config.backend,
                config.user_llm_model,
                tensor_parallel_size=config.tensor_parallel_size,
                gpu_memory_utilization=config.gpu_memory_utilization,
                max_model_len=config.max_model_len,
                top_p=config.top_p,
                top_k=config.top_k,
                enable_thinking=config.enable_thinking,
                role="user",
            )

    # 4) User-LLM: one feedback per response (skipping prompts exceeding max_prompt_len).
    user_tok = getattr(user_backend, "tokenizer", None)
    kept_u_idx, user_prompts_in, user_pre_rendered, skipped_long_user = _filter_by_prompt_len(
        raw_user_prompts,
        user_tok,
        config.max_prompt_len,
        config.enable_thinking,
        role="user",
    )
    user_out = (
        user_backend.generate(
            user_prompts_in,
            n=1,
            temperature=config.user_temperature,
            max_tokens=config.user_max_tokens,
            apply_lora=False,
            seed=user_seed,
            pre_rendered=user_pre_rendered,
        )
        if user_prompts_in
        else []
    )

    # Release User-LLM VRAM.
    if _separate_user and _owns_user and hasattr(user_backend, "shutdown"):
        user_backend.shutdown()
        user_backend = None

    # 5) Strictly validate feedback; drop invalid responses; post-exit ads get click=0.
    rows: List[Dict[str, Any]] = []
    n_total_eval = len(kept_u_idx)
    n_dropped = 0
    drop_reasons: Dict[str, int] = {}

    for u_idx, uout in zip(kept_u_idx, user_out):
        s = flat_samples[u_idx]
        shown = flat_shown[u_idx]
        resp = flat_responses[u_idx]
        raw_text = uout[0] if uout else ""
        fusion = FusionAd(
            ads=shown,
            insertion_positions=list(range(len(shown))),
            generate_results=resp,
        )
        try:
            fb = BaseUserLLM.validate_feedback_strict(
                parse_feedback_json(raw_text), fusion
            )
        except (ValueError, FeedbackComplianceError) as exc:
            n_dropped += 1
            reason_key = f"{type(exc).__name__}: {str(exc)[:120]}"
            drop_reasons[reason_key] = drop_reasons.get(reason_key, 0) + 1
            continue

        clicks = BaseUserLLM.extract_click_vector(fb) + [0] * (len(shown) - len(fb))
        for ad, c in zip(shown, clicks):
            rows.append(
                {
                    "query_id": s.query.query_id,
                    "user_id": s.user_profile.user_id,
                    "ad_id": ad.ad_id,
                    "user_query": s.query.content,
                    "ad_response": resp,
                    "click": int(c),
                }
            )

    n = write_jsonl(config.output_path, rows)
    pos = sum(r["click"] for r in rows)
    print(
        f"[sim] wrote {n} pCTR rows ({pos} clicks; dropped={n_dropped}/{n_total_eval}) "
        f"-> {config.output_path}"
    )

    stats = {
        "total_queries": len(samples),
        "skipped_long_ad_prompts": skipped_long_ad,
        "total_responses": total_responses,
        "no_ad_responses": no_ad_responses,
        "non_compliant_responses": non_compliant_responses,
        "skipped_long_user_prompts": skipped_long_user,
        "user_llm_evaluated": n_total_eval,
        "dropped_feedback": n_dropped,
        "drop_reasons": drop_reasons,
        "pctr_rows": n,
        "positive_clicks": pos,
    }
    stats_path = (
        Path(config.stats_path)
        if config.stats_path
        else Path(config.output_path).parent / "sim_stats.json"
    )
    os.makedirs(stats_path.parent, exist_ok=True)
    tmp_stats = stats_path.with_suffix(stats_path.suffix + ".tmp")
    tmp_stats.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp_stats, stats_path)

    return config.output_path


def main(argv: Optional[List[str]] = None):
    import argparse

    p = argparse.ArgumentParser(description="LLM-Auction Phase-1 simulation")
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_path", default="pctr_samples.jsonl")
    p.add_argument("--stats_path", default=None)
    p.add_argument("--ad_llm_model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument(
        "--ad_lora_path",
        default=None,
        help="LoRA adapter to serve on top of the base Ad LLM",
    )
    p.add_argument("--user_llm_model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--backend", default="vllm", choices=["vllm", "openai"])
    p.add_argument("--num_responses_per_query", type=int, default=5)
    p.add_argument("--ad_seed", type=int, default=None)
    p.add_argument("--user_seed", type=int, default=None)
    p.add_argument("--shuffle_seed", type=int, default=None)
    p.add_argument("--max_prompt_len", type=int, default=6144)
    p.add_argument(
        "--filter_compliant",
        type=lambda s: s.lower() != "false",
        default=True,
    )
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
    d = vars(args)
    shard_index = d.pop("shard_index")
    num_shards = d.pop("num_shards")
    cfg = SimulationConfig(**d)
    run_simulation(cfg, shard_index=shard_index, num_shards=num_shards)


if __name__ == "__main__":
    main()
