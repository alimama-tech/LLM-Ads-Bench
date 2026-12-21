"""
Phase-2b: DPO policy training via HuggingFace TRL :class:`trl.DPOTrainer`.

Key design choices:

* **LoRA** (``use_lora=True``) instead of full fine-tuning — preserves rare
  structured format tokens (``</ad_id>``, etc.) without catastrophic forgetting.
* **rpo_alpha** adds an SFT anchor term on chosen responses to prevent
  likelihood collapse toward zero-ad outputs while preserving 100% format
  compliance.
* Large ``max_length`` / ``max_prompt_length`` — ad-auction prompts can reach
  ~6k tokens; keeping the full prompt prevents format truncation.

Input: JSONL of ``{prompt, chosen, rejected}`` from
:mod:`ad_bench.training.llm_auction.build_dpo_pairs`.
Output: a LoRA adapter directory (optionally merged into a standalone checkpoint).
"""

import os
from typing import List, Optional

from .config import DPOConfig


def _load_dpo_dataset(train_path):
    """Load DPO pairs (prompt/chosen/rejected) into a HF ``datasets.Dataset``."""
    from datasets import load_dataset
    paths = [p.strip() for p in str(train_path).split(",") if p.strip()]
    ds = load_dataset("json", data_files=paths, split="train")
    keep = {"prompt", "chosen", "rejected"}
    drop = [c for c in ds.column_names if c not in keep]
    if drop:
        ds = ds.remove_columns(drop)
    return ds


def train_dpo(config: DPOConfig) -> str:
    """Run DPO training; returns the output directory (servable checkpoint)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # TRL moved DPOConfig around across versions; import defensively.
    from trl import DPOTrainer
    try:
        from trl import DPOConfig as TRLDPOConfig
    except ImportError:  # very old trl
        from transformers import TrainingArguments as TRLDPOConfig  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    # LoRA setup:
    #   * fresh adapter        -> pass a LoraConfig to the trainer (peft_config)
    #   * incremental continue -> load the previous adapter as a trainable
    #     PeftModel so TRL continues updating it without wrapping a second adapter.
    peft_config = None
    if config.use_lora:
        if config.resume_adapter_path:
            # Fail loudly if an explicit resume path does not exist so IRPO
            # continuity cannot break silently.
            if not os.path.isdir(config.resume_adapter_path):
                raise FileNotFoundError(
                    f"[dpo] resume_adapter_path {config.resume_adapter_path!r} does "
                    f"not exist; refusing to silently start a fresh LoRA adapter")
            from peft import PeftModel
            model = PeftModel.from_pretrained(
                model, config.resume_adapter_path, is_trainable=True)
            print(f"[dpo] continuing LoRA adapter from {config.resume_adapter_path}")
        else:
            from peft import LoraConfig
            peft_config = LoraConfig(
                r=config.lora_rank, lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                bias="none", task_type="CAUSAL_LM",
            )

    train_dataset = _load_dpo_dataset(config.train_path)
    print(f"[dpo] loaded {len(train_dataset)} preference pairs")

    # max_steps: auto-compute from dataset size unless explicitly set (>0):
    #   TOTAL_BATCH = per_device_bs * grad_accum * world_size
    #   MAX_STEPS   = ceil(num_samples / TOTAL_BATCH) * num_train_epochs
    #   save_steps  = MAX_STEPS (save once at the end of the epoch)
    max_steps = config.max_steps
    save_steps = config.save_steps
    if not max_steps or max_steps <= 0:
        import math
        world_size = config.world_size or int(os.environ.get("WORLD_SIZE", "1"))
        total_batch = max(
            config.per_device_batch_size * config.grad_accum_steps * world_size, 1)
        steps_per_epoch = math.ceil(len(train_dataset) / total_batch)
        max_steps = steps_per_epoch * config.num_train_epochs
        save_steps = max_steps
        print(f"[dpo] auto max_steps={max_steps} "
              f"(num_samples={len(train_dataset)}, per_device_bs="
              f"{config.per_device_batch_size}, grad_accum={config.grad_accum_steps}, "
              f"world_size={world_size}, total_batch={total_batch}, "
              f"epochs={config.num_train_epochs})")

    # Build TRL args, tolerating fields absent in some versions.
    args_kwargs = dict(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.grad_accum_steps,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        logging_steps=config.logging_steps,
        save_steps=save_steps,
        max_steps=max_steps,
    )
    # Under DDP (torchrun over N GPUs) the default *reentrant* gradient
    # checkpointing marks each parameter ready twice per step, which DDP rejects
    # ("Expected to mark a variable ready only once"). Non-reentrant checkpointing
    # is DDP-safe and numerically identical, so it changes no training
    # hyperparameter or objective -- it only lets the DPO stage run multi-GPU.
    if config.gradient_checkpointing:
        args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # DDP determinism: force find_unused_parameters=False. With LoRA + gradient
    # checkpointing HF/accelerate otherwise enables the unused-param traversal,
    # and the used-param set can differ across ranks on some batches ("flow
    # control causing later iterations to have unused parameters") -- then one
    # rank issues a gradient all-reduce the others don't, the buckets desync and
    # NCCL deadlocks until the 30-min watchdog kills the job. Every LoRA
    # parameter is used on every DPO step, so expecting all of them each
    # iteration is correct; if some genuinely were unused DDP fails fast instead
    # of hanging. Execution-only setting -- no objective/hyperparameter change.
    args_kwargs["ddp_find_unused_parameters"] = False
    # DPO-specific knobs (only on trl.DPOConfig). Fail loudly if the installed
    # TRL version does not accept one of these required objective parameters.
    for k, v in {
        "beta": config.beta,
        "rpo_alpha": config.rpo_alpha,
        "max_length": config.max_length,
        "max_prompt_length": config.max_prompt_length,
    }.items():
        try:
            TRLDPOConfig(output_dir=config.output_dir, **{k: v})
        except TypeError as e:
            raise RuntimeError(
                f"[dpo] installed TRL does not support the DPO parameter "
                f"{k!r}={v!r}; upgrade TRL (or drop the parameter deliberately) "
                f"instead of silently training without it") from e
        args_kwargs[k] = v

    training_args = TRLDPOConfig(**args_kwargs)
    print(f"[dpo] effective config: beta={config.beta}, rpo_alpha={config.rpo_alpha}, "
          f"max_length={config.max_length}, max_prompt_length={config.max_prompt_length}, "
          f"learning_rate={config.learning_rate}, "
          f"per_device_bs={config.per_device_batch_size}, "
          f"grad_accum={config.grad_accum_steps}, max_steps={max_steps}, "
          f"ref_model={config.ref_model!r}, use_lora={config.use_lora}")

    # Reference model: honour config.ref_model when set; otherwise None lets
    # TRL/PEFT disable the LoRA adapter to use the frozen base weights implicitly.
    ref_model = None
    if config.ref_model:
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.ref_model,
            torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
        print(f"[dpo] using explicit reference model {config.ref_model}")

    trainer_kwargs = dict(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
    )
    # processing_class (new) vs tokenizer (old) argument name.
    try:
        trainer = DPOTrainer(**trainer_kwargs, processing_class=tokenizer,
                             peft_config=peft_config)
    except TypeError:
        trainer = DPOTrainer(**trainer_kwargs, tokenizer=tokenizer,
                             peft_config=peft_config)

    trainer.train()
    trainer.save_model(config.output_dir)  # Trainer.save_model is rank-0 guarded

    # Side artifacts (tokenizer, LoRA merge) must run on rank 0 only: under DDP
    # every rank would otherwise reload the base model and race on output_dir.
    import torch.distributed as dist
    is_dist = dist.is_available() and dist.is_initialized()
    if is_dist:
        dist.barrier()
    if int(os.environ.get("RANK", "0")) == 0:
        tokenizer.save_pretrained(config.output_dir)
        if config.use_lora and config.merge_adapter:
            _merge_lora(config)
    if is_dist:
        dist.barrier()

    print(f"[dpo] training complete -> {config.output_dir}")
    return config.output_dir


def _merge_lora(config: DPOConfig) -> str:
    """Merge the LoRA adapter into the base model to produce a servable ckpt."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    merged_dir = os.path.join(config.output_dir, "merged")
    base = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, config.output_dir)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    AutoTokenizer.from_pretrained(config.policy_model,
                                  trust_remote_code=True).save_pretrained(merged_dir)
    print(f"[dpo] merged LoRA adapter -> {merged_dir}")
    return merged_dir


def main(argv: Optional[List[str]] = None):
    import argparse
    p = argparse.ArgumentParser(description="LLM-Auction DPO training (TRL)")
    p.add_argument("--train_path", required=True, help="DPO pairs JSONL")
    p.add_argument("--policy_model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--output_dir", default="./ckpt_dpo")
    p.add_argument("--ref_model", default=None,
                   help="explicit DPO reference model (default: implicit frozen "
                        "base via LoRA)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--rpo_alpha", type=float, default=1.0)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--resume_adapter_path", default=None,
                   help="previous epoch's LoRA adapter directory to continue training")
    p.add_argument("--use_lora", type=lambda s: s.lower() != "false", default=True)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--merge_adapter", type=lambda s: s.lower() == "true", default=False)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    args = p.parse_args(argv)

    cfg = DPOConfig(
        train_path=args.train_path, policy_model=args.policy_model,
        output_dir=args.output_dir, ref_model=args.ref_model,
        beta=args.beta, rpo_alpha=args.rpo_alpha,
        learning_rate=args.learning_rate, use_lora=args.use_lora,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        resume_adapter_path=args.resume_adapter_path,
        merge_adapter=args.merge_adapter, max_steps=args.max_steps,
        grad_accum_steps=args.grad_accum_steps,
    )
    train_dpo(cfg)


if __name__ == "__main__":
    main()
