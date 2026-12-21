"""
Configuration dataclasses for the LLM-Auction IRPO training pipeline.

Each stage configuration is a plain :mod:`dataclasses.dataclass` that can be
instantiated directly, loaded from ``configs/train/llm_auction.yaml`` via
:meth:`IRPOConfig.from_yaml`, or populated from the CLI via :meth:`IRPOConfig.from_cli`.
"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, get_args, get_origin

from ...config import load_yaml


def _coerce_field_value(value: Any, annotation: Any, field_name: str) -> Any:
    """Coerce a parsed YAML scalar to match a dataclass field's annotated type."""
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin is not None:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            annotation = args[0]
    if annotation in (bool, "bool"):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("1", "true", "yes"):
                return True
            if low in ("0", "false", "no"):
                return False
        raise ValueError(f"Invalid boolean for {field_name!r}: {value!r}")
    if annotation in (int, "int"):
        if isinstance(value, bool):
            raise ValueError(f"Expected int for {field_name!r}, got bool {value!r}")
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return int(value)
    if annotation in (float, "float"):
        if isinstance(value, bool):
            raise ValueError(f"Expected float for {field_name!r}, got bool {value!r}")
        return float(value)
    if annotation in (str, "str"):
        return str(value)
    return value


@dataclass
class SimulationConfig:
    """Phase-1 simulation: Ad-LLM generation + User-LLM click feedback."""

    # Fixed base Ad-LLM policy; the current LoRA adapter is served on top of it
    # via ``ad_lora_path`` (None on epoch 0 -> plain base-model inference).
    ad_llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    ad_lora_path: Optional[str] = None
    # Standalone fine-tuned User-LLM that simulates click/exit/do_nothing feedback.
    user_llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"

    # Sampling backend: "vllm" (local batch inference) or "openai"
    # (OpenAI-compatible endpoint via ad_bench.llm_client).
    backend: str = "vllm"

    # Decoding defaults (paper protocol).
    ad_temperature: float = 0.7
    user_temperature: float = 0.7
    ad_max_tokens: int = 4096
    user_max_tokens: int = 4096
    top_p: float = 0.8
    top_k: Optional[int] = 20
    # Independent seeds for Ad-LLM sampling, User-LLM sampling, and dataset shuffle.
    seed: int = 1
    ad_seed: Optional[int] = None
    user_seed: Optional[int] = None
    shuffle_seed: Optional[int] = None
    enable_thinking: bool = False
    # Number of candidate responses sampled per query for pCTR simulation.
    num_responses_per_query: int = 5
    # Only send format-compliant Ad-LLM responses to User-LLM (matches eval protocol).
    filter_compliant: bool = True

    # vLLM context configuration: max_model_len >= max_prompt_len + ad_max_tokens.
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    max_prompt_len: int = 6144
    max_model_len: int = 10240

    # Data / IO
    input_path: str = ""            # pre-split JSONL dataset (e.g., data/train.jsonl)
    output_path: str = "pctr_samples.jsonl"
    stats_path: Optional[str] = None


@dataclass
class PCTRConfig:
    """pCTR reward-model training / inference configuration."""

    # Sparse ID embeddings.
    user_id_embedding_dim: int = 64
    ad_id_embedding_dim: int = 32
    id_dropout: float = 0.1

    # Frozen text encoder: Qwen3-Embedding-0.6B (1024-d, max_length=2048).
    text_embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    text_embedding_dim: int = 1024
    text_max_length: int = 2048
    mlp_hidden_dims: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout_rate: float = 0.1

    # Optimization (full-data training: batch=512, dense/sparse lr=1e-3, 1 epoch).
    batch_size: int = 512
    dense_lr: float = 1.0e-3
    sparse_lr: float = 1.0e-3
    train_epochs: int = 1
    seed: int = 1
    weight_decay: float = 0.0
    device: str = "cuda"
    log_steps: int = 100

    # Data (comma-separated JSONL paths accumulated across IRPO epochs)
    train_path: str = ""
    eval_path: Optional[str] = None

    # Checkpoints and optional persistent text-embedding cache
    output_dir: str = "./ckpt_pctr"
    init_ckpt: Optional[str] = None   # warm-start from previous epoch's model.pt
    # Persistent embedding cache ({sha1(text|model|maxlen): float16[dim]}).
    # Avoids re-encoding accumulated iter0..iterN texts across IRPO epochs.
    emb_cache_path: Optional[str] = None


@dataclass
class DPOConfig:
    """DPO policy training configuration (HuggingFace TRL ``DPOTrainer``)."""

    policy_model: str = "Qwen/Qwen3-4B-Instruct-2507"   # fixed base model
    ref_model: Optional[str] = None   # None -> implicit frozen base via PEFT/LoRA
    # Incremental LoRA continuation: load the previous epoch's adapter and keep
    # training it. None on epoch 0 -> initialize a fresh adapter.
    resume_adapter_path: Optional[str] = None

    beta: float = 0.1                 # DPO inverse temperature
    # SFT anchor weight on chosen responses (prevents format / likelihood collapse).
    rpo_alpha: float = 1.0
    max_length: int = 8192
    max_prompt_length: int = 6144

    # LoRA configuration (avoids catastrophic forgetting of structured ad tags).
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )

    # Optimization schedule
    learning_rate: float = 1.0e-4
    per_device_batch_size: int = 1
    grad_accum_steps: int = 4
    num_train_epochs: int = 1
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    gradient_checkpointing: bool = True
    # max_steps <= 0 auto-computes ceil(num_samples / total_batch) * num_train_epochs
    # and saves once at the end of the epoch.
    max_steps: int = -1
    world_size: int = 0               # 0 -> read env WORLD_SIZE (default 1)
    logging_steps: int = 1
    save_steps: int = 1000

    # Data / output
    train_path: str = ""              # DPO pairs JSONL (prompt/chosen/rejected)
    output_dir: str = "./ckpt_dpo"    # saves the LoRA adapter directory
    # Keep the LoRA adapter separate by default so vLLM can serve base + adapter.
    # Set True to also export a merged standalone checkpoint.
    merge_adapter: bool = False


@dataclass
class IRPOConfig:
    """Top-level orchestration config for the full IRPO training loop."""

    # Base models
    base_policy_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    user_llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    text_embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"

    # Outer loop control
    num_irpo_epochs: int = 6
    sim_num_responses: int = 5        # M responses/query for simulation
    num_samples_per_query: int = 5    # M responses/query for DPO pairing
    seed: int = 1                     # base seed for epoch/stage seed derivation
    max_prompt_len: int = 6144
    filter_compliant: bool = True

    # Reward hyperparameters (paper Eq. 14):
    #   Sum(bid * pCTR) - lambda * (ad_count_penalty * N^2 + format_error_penalty * err)
    delta_threshold: float = 10.0
    lambda_coef: float = 1.0
    ad_count_penalty: float = 10.0
    format_error_penalty: float = 500.0

    # DPO + LoRA optimization schedule
    dpo_beta: float = 0.1
    rpo_alpha: float = 1.0
    dpo_grad_accum_epoch0: int = 4
    dpo_grad_accum: int = 8
    dpo_lr_early: float = 1.0e-4
    dpo_lr_late: float = 5.0e-5
    dpo_lr_switch_epoch: int = 3
    lora_rank: int = 16
    lora_alpha: int = 32

    backend: str = "vllm"

    # Data / IO
    input_path: str = ""
    work_dir: str = "outputs/llm_auction/train/paper"

    @classmethod
    def from_yaml(cls, path: Any) -> "IRPOConfig":
        """Load IRPOConfig from sectioned ``configs/train/llm_auction.yaml`` or legacy flat YAML."""
        raw = load_yaml(path)
        field_types = {f.name: f.type for f in fields(cls)}
        allowed = set(field_types.keys())

        section_map: Dict[tuple, str] = {
            ("data", "input_path"): "input_path",
            ("data", "work_dir"): "work_dir",
            ("models", "base_model"): "base_policy_model",
            ("models", "user_model"): "user_llm_model",
            ("models", "embedding_model"): "text_embedding_model",
            ("loop", "epochs"): "num_irpo_epochs",
            ("loop", "sim_num_responses"): "sim_num_responses",
            ("loop", "dpo_num_responses"): "num_samples_per_query",
            ("loop", "backend"): "backend",
            ("loop", "seed"): "seed",
            ("loop", "max_prompt_len"): "max_prompt_len",
            ("loop", "filter_compliant"): "filter_compliant",
            ("reward", "delta_threshold"): "delta_threshold",
            ("reward", "lambda_coef"): "lambda_coef",
            ("reward", "ad_count_penalty"): "ad_count_penalty",
            ("reward", "format_error_penalty"): "format_error_penalty",
            ("dpo", "beta"): "dpo_beta",
            ("dpo", "rpo_alpha"): "rpo_alpha",
            ("dpo", "grad_accum_epoch0"): "dpo_grad_accum_epoch0",
            ("dpo", "grad_accum"): "dpo_grad_accum",
            ("dpo", "lr_early"): "dpo_lr_early",
            ("dpo", "lr_late"): "dpo_lr_late",
            ("dpo", "lr_switch_epoch"): "dpo_lr_switch_epoch",
            ("dpo", "lora_rank"): "lora_rank",
            ("dpo", "lora_alpha"): "lora_alpha",
        }
        ignored_sections = {"pctr", "runtime"}
        ignored_section_keys = {("data", "emb_cache"), ("dpo", "max_attempts")}

        flat_key_map = {
            "base_model": "base_policy_model",
            "user_model": "user_llm_model",
            "embedding_model": "text_embedding_model",
            "epochs": "num_irpo_epochs",
            "dpo_num_responses": "num_samples_per_query",
        }
        ignored_flat = {"dpo_max_attempts", "emb_cache"}

        mapped: Dict[str, Any] = {}
        is_sectioned = any(
            k in ("data", "models", "loop", "reward", "dpo", "pctr", "runtime")
            and isinstance(v, dict)
            for k, v in raw.items()
        )

        if is_sectioned:
            known_sections = {"data", "models", "loop", "reward", "dpo", "pctr", "runtime"}
            for sec, sdata in raw.items():
                if sec not in known_sections:
                    raise ValueError(f"Unknown IRPO configuration section: {sec!r}")
                if sec in ignored_sections or sdata is None:
                    continue
                if not isinstance(sdata, dict):
                    raise ValueError(f"IRPO section {sec!r} must be a mapping")
                for k, v in sdata.items():
                    if (sec, k) in ignored_section_keys:
                        continue
                    target = section_map.get((sec, k))
                    if target is None:
                        raise ValueError(f"Unknown IRPO configuration key: '{sec}.{k}'")
                    mapped[target] = _coerce_field_value(v, field_types[target], target)
        else:
            for k, v in raw.items():
                target = flat_key_map.get(k, k)
                if target in allowed:
                    mapped[target] = _coerce_field_value(v, field_types[target], target)
                elif k not in ignored_flat:
                    raise ValueError(f"Unknown IRPO configuration key: {k!r}")

        return cls(**mapped)

    @classmethod
    def from_cli(cls, argv: Optional[List[str]] = None) -> "IRPOConfig":
        """Argparse loader supporting ``--config <yaml>`` plus per-field overrides."""
        import argparse

        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--config", default=None)
        known, _ = pre.parse_known_args(argv)
        base = cls.from_yaml(known.config) if known.config else cls()

        parser = argparse.ArgumentParser(description="LLM-Auction IRPO config")
        parser.add_argument("--config", default=known.config, help="Path to YAML training config")
        for f in fields(cls):
            default = getattr(base, f.name)
            if f.type in ("int", int):
                parser.add_argument(f"--{f.name}", type=int, default=default)
            elif f.type in ("float", float):
                parser.add_argument(f"--{f.name}", type=float, default=default)
            else:
                parser.add_argument(f"--{f.name}", type=str, default=default)
        ns = parser.parse_args(argv)
        return cls(**{f.name: getattr(ns, f.name) for f in fields(cls)})
