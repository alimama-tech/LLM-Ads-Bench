"""
Compatibility entry point for LLM-Auction IRPO training.

Delegates to :class:`ad_bench.training.llm_auction.trainer.LLMAuctionTrainer`
so orchestration logic lives in a single place (no duplicated stage loop).
Prefer ``bash scripts/train.sh llm_auction ...`` for full multi-GPU runs.
"""

from typing import List, Optional

from .config import IRPOConfig
from .trainer import LLMAuctionTrainer
from ..runtime import resolve_gpus


def run_irpo(config: IRPOConfig, gpus: Optional[List[str]] = None) -> str:
    """Execute the LLM-Auction IRPO pipeline using :class:`LLMAuctionTrainer`."""
    trainer = LLMAuctionTrainer()
    cfg = trainer.default_config_dict()
    cfg["data"]["input_path"] = config.input_path
    cfg["data"]["work_dir"] = config.work_dir
    cfg["models"]["base_model"] = config.base_policy_model
    cfg["models"]["user_model"] = config.user_llm_model
    cfg["models"]["embedding_model"] = config.text_embedding_model
    cfg["loop"]["epochs"] = config.num_irpo_epochs
    cfg["loop"]["sim_num_responses"] = config.sim_num_responses
    cfg["loop"]["dpo_num_responses"] = config.num_samples_per_query
    cfg["loop"]["backend"] = config.backend
    cfg["loop"]["seed"] = config.seed
    cfg["loop"]["max_prompt_len"] = config.max_prompt_len
    cfg["loop"]["filter_compliant"] = config.filter_compliant
    cfg["reward"]["delta_threshold"] = config.delta_threshold
    cfg["reward"]["lambda_coef"] = config.lambda_coef
    cfg["reward"]["ad_count_penalty"] = config.ad_count_penalty
    cfg["reward"]["format_error_penalty"] = config.format_error_penalty
    cfg["dpo"]["beta"] = config.dpo_beta
    cfg["dpo"]["rpo_alpha"] = config.rpo_alpha
    cfg["dpo"]["grad_accum_epoch0"] = config.dpo_grad_accum_epoch0
    cfg["dpo"]["grad_accum"] = config.dpo_grad_accum
    cfg["dpo"]["lr_early"] = config.dpo_lr_early
    cfg["dpo"]["lr_late"] = config.dpo_lr_late
    cfg["dpo"]["lr_switch_epoch"] = config.dpo_lr_switch_epoch
    cfg["dpo"]["lora_rank"] = config.lora_rank
    cfg["dpo"]["lora_alpha"] = config.lora_alpha

    resolved_gpus = gpus if gpus is not None else resolve_gpus()
    trainer.run(cfg, resolved_gpus)
    if config.num_irpo_epochs > 0:
        return f"{config.work_dir}/iter{config.num_irpo_epochs - 1}/ckpt_dpo"
    return config.base_policy_model


def main(argv: Optional[List[str]] = None) -> None:
    config = IRPOConfig.from_cli(argv)
    if not config.input_path:
        raise SystemExit(
            "--input_path is required (or pass --config configs/train/llm_auction.yaml)"
        )
    run_irpo(config)


if __name__ == "__main__":
    main()
