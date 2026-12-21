"""Process-isolated multi-GPU IRPO trainer for LLM-Auction."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from ...utils.seeding import derive_seed
from ..base import BaseTrainer
from ..runtime import ShardTask, Stage, python_executable

_PKG = "ad_bench.training.llm_auction"
_STAGE_NAMES = ("simulate", "train_pctr", "build_dpo_pairs", "train_dpo")


class LLMAuctionTrainer(BaseTrainer):
    """Modular IRPO trainer (4 stages per epoch: simulate -> train_pctr -> build_dpo_pairs -> train_dpo)."""

    name = "llm_auction"
    default_config = "configs/train/llm_auction.yaml"
    description = "Iterative Reward-Policy Optimization (IRPO) for LLM-Auction (pCTR + DPO/LoRA)"

    SECTION_SCHEMA: Dict[str, Dict[str, Tuple[Any, Optional[Type[Any]]]]] = {
        "data": {
            "input_path": ("data/train.jsonl", str),
            "work_dir": ("outputs/llm_auction/train/paper", str),
            "emb_cache": (None, str),
        },
        "models": {
            "base_model": ("models/Qwen3-4B-Instruct-2507", str),
            "user_model": ("models/user_llm_sft_dpo", str),
            "embedding_model": ("models/Qwen3-Embedding-0.6B", str),
        },
        "loop": {
            "epochs": (6, int),
            "seed": (1, int),
            "sim_num_responses": (5, int),
            "dpo_num_responses": (5, int),
            "backend": ("vllm", str),
            "max_prompt_len": (6144, int),
            "filter_compliant": (True, bool),
        },
        "reward": {
            "delta_threshold": (10.0, float),
            "lambda_coef": (1.0, float),
            "ad_count_penalty": (10.0, float),
            "format_error_penalty": (500.0, float),
        },
        "dpo": {
            "beta": (0.1, float),
            "rpo_alpha": (1.0, float),
            "grad_accum_epoch0": (4, int),
            "grad_accum": (8, int),
            "lr_early": (1.0e-4, float),
            "lr_late": (5.0e-5, float),
            "lr_switch_epoch": (3, int),
            "max_attempts": (4, int),
            "lora_rank": (16, int),
            "lora_alpha": (32, int),
        },
        "pctr": {
            "batch_size": (512, int),
            "dense_lr": (1.0e-3, float),
            "sparse_lr": (1.0e-3, float),
            "train_epochs": (1, int),
            "id_dropout": (0.1, float),
        },
        "runtime": {
            "gpu_wait_seconds": (120.0, float),
            "gpu_mem_threshold_mb": (2000, int),
            "retry_sleep_seconds": (10.0, float),
        },
    }

    LEGACY_ENV_MAP: Dict[str, Tuple[str, str]] = {
        "INPUT_PATH": ("data", "input_path"),
        "WORK_DIR": ("data", "work_dir"),
        "EMB_CACHE": ("data", "emb_cache"),
        "BASE_MODEL": ("models", "base_model"),
        "USER_MODEL": ("models", "user_model"),
        "EMBEDDING_MODEL": ("models", "embedding_model"),
        "EPOCHS": ("loop", "epochs"),
        "SEED": ("loop", "seed"),
        "SIM_NUM_RESPONSES": ("loop", "sim_num_responses"),
        "DPO_NUM_RESPONSES": ("loop", "dpo_num_responses"),
        "DELTA_THRESHOLD": ("reward", "delta_threshold"),
        "LAMBDA_COEF": ("reward", "lambda_coef"),
        "AD_COUNT_PENALTY": ("reward", "ad_count_penalty"),
        "FORMAT_ERROR_PENALTY": ("reward", "format_error_penalty"),
        "DPO_BETA": ("dpo", "beta"),
        "RPO_ALPHA": ("dpo", "rpo_alpha"),
        "DPO_GRAD_ACCUM_EPOCH0": ("dpo", "grad_accum_epoch0"),
        "DPO_GRAD_ACCUM": ("dpo", "grad_accum"),
        "DPO_LR_EARLY": ("dpo", "lr_early"),
        "DPO_LR_LATE": ("dpo", "lr_late"),
        "DPO_LR_SWITCH_EPOCH": ("dpo", "lr_switch_epoch"),
        "DPO_MAX_ATTEMPTS": ("dpo", "max_attempts"),
        "LORA_RANK": ("dpo", "lora_rank"),
        "LORA_ALPHA": ("dpo", "lora_alpha"),
        "GPU_WAIT_SECONDS": ("runtime", "gpu_wait_seconds"),
    }

    LEGACY_FLAT_YAML_MAP: Dict[str, Tuple[str, str]] = {
        "input_path": ("data", "input_path"),
        "work_dir": ("data", "work_dir"),
        "emb_cache": ("data", "emb_cache"),
        "base_model": ("models", "base_model"),
        "user_model": ("models", "user_model"),
        "embedding_model": ("models", "embedding_model"),
        "epochs": ("loop", "epochs"),
        "seed": ("loop", "seed"),
        "sim_num_responses": ("loop", "sim_num_responses"),
        "dpo_num_responses": ("loop", "dpo_num_responses"),
        "backend": ("loop", "backend"),
        "delta_threshold": ("reward", "delta_threshold"),
        "lambda_coef": ("reward", "lambda_coef"),
        "ad_count_penalty": ("reward", "ad_count_penalty"),
        "format_error_penalty": ("reward", "format_error_penalty"),
        "dpo_beta": ("dpo", "beta"),
        "rpo_alpha": ("dpo", "rpo_alpha"),
        "dpo_grad_accum_epoch0": ("dpo", "grad_accum_epoch0"),
        "dpo_grad_accum": ("dpo", "grad_accum"),
        "dpo_lr_early": ("dpo", "lr_early"),
        "dpo_lr_late": ("dpo", "lr_late"),
        "dpo_lr_switch_epoch": ("dpo", "lr_switch_epoch"),
        "dpo_max_attempts": ("dpo", "max_attempts"),
        "lora_rank": ("dpo", "lora_rank"),
        "lora_alpha": ("dpo", "lora_alpha"),
    }

    def validate(self, config: Dict[str, Dict[str, Any]]) -> None:
        data_cfg = config["data"]
        models_cfg = config["models"]
        if not Path(data_cfg["input_path"]).is_file():
            raise FileNotFoundError(f"Training dataset not found: {data_cfg['input_path']}")
        for key in ("base_model", "user_model", "embedding_model"):
            model_path = models_cfg[key]
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model path not found ({key}): {model_path}")
        Path(data_cfg["work_dir"]).mkdir(parents=True, exist_ok=True)

    def plan(
        self,
        config: Dict[str, Dict[str, Any]],
        gpus: List[str],
        only_stage: Optional[str] = None,
        only_epoch: Optional[int] = None,
    ) -> List[Stage]:
        if only_stage is not None and only_stage not in _STAGE_NAMES:
            raise ValueError(
                f"Unknown stage {only_stage!r} for trainer {self.name!r}. "
                f"Available stages: {list(_STAGE_NAMES)}"
            )

        data_cfg = config["data"]
        models_cfg = config["models"]
        loop_cfg = config["loop"]
        reward_cfg = config["reward"]
        dpo_cfg = config["dpo"]
        pctr_cfg = config["pctr"]

        epochs = int(loop_cfg["epochs"])
        base_seed = int(loop_cfg["seed"])
        if only_epoch is not None and not (0 <= only_epoch < epochs):
            raise ValueError(f"--epoch {only_epoch} out of range [0, {epochs - 1}]")

        work_dir = Path(data_cfg["work_dir"])
        emb_cache = data_cfg["emb_cache"] or str(work_dir / "emb_cache.pkl")
        py = python_executable()
        ngpu = len(gpus)

        stages: List[Stage] = []
        accum_paths: List[str] = []
        adapter: Optional[str] = None

        for epoch in range(epochs):
            ep_dir = work_dir / f"iter{epoch}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            pctr_path = ep_dir / "pctr_samples.jsonl"
            sim_stats_path = ep_dir / "sim_stats.json"
            accum_paths.append(str(pctr_path))
            accum_csv = ",".join(accum_paths)
            pctr_dir = ep_dir / "ckpt_pctr"
            pairs_path = ep_dir / "dpo_pairs.jsonl"
            dpo_dir = ep_dir / "ckpt_dpo"

            # Per-epoch deterministic derived seeds.
            data_seed = derive_seed(base_seed, "irpo", epoch, "data")
            sim_ad_seed = derive_seed(base_seed, "irpo", epoch, "simulate_ad")
            sim_user_seed = derive_seed(base_seed, "irpo", epoch, "simulate_user")
            pairs_ad_seed = derive_seed(base_seed, "irpo", epoch, "pairs_ad")
            pctr_seed = derive_seed(base_seed, "irpo", epoch, "pctr")

            lora_args = ["--ad_lora_path", adapter] if adapter else []

            # Stage 1a: simulate
            sim_tasks: List[ShardTask] = []
            for g, gpu_id in enumerate(gpus):
                shard_out = ep_dir / f"pctr_samples.shard{g}.jsonl"
                shard_stats = ep_dir / f"sim_stats.shard{g}.json"
                shard_log = ep_dir / f"sim.shard{g}.log"
                cmd = [
                    py, "-m", f"{_PKG}.simulate",
                    "--input_path", str(data_cfg["input_path"]),
                    "--output_path", str(shard_out),
                    "--stats_path", str(shard_stats),
                    "--ad_llm_model", str(models_cfg["base_model"]),
                    "--user_llm_model", str(models_cfg["user_model"]),
                    "--backend", str(loop_cfg["backend"]),
                    "--num_responses_per_query", str(loop_cfg["sim_num_responses"]),
                    "--ad_seed", str(sim_ad_seed),
                    "--user_seed", str(sim_user_seed),
                    "--shuffle_seed", str(data_seed),
                    "--max_prompt_len", str(loop_cfg["max_prompt_len"]),
                    "--filter_compliant", "true" if loop_cfg["filter_compliant"] else "false",
                    "--shard_index", str(g),
                    "--num_shards", str(ngpu),
                    *lora_args,
                ]
                sim_tasks.append(
                    ShardTask(
                        shard_index=g,
                        gpu=gpu_id,
                        cmd=cmd,
                        output_path=shard_out,
                        log_path=shard_log,
                        stats_path=shard_stats,
                    )
                )
            sim_stage = Stage(
                name="simulate",
                epoch=epoch,
                kind="fanout",
                gpus=list(gpus),
                outputs=[pctr_path],
                shard_tasks=sim_tasks,
                merged_output=pctr_path,
                merged_stats=sim_stats_path,
            )

            # Stage 1b: train_pctr
            prev_pctr_ckpt = work_dir / f"iter{epoch - 1}" / "ckpt_pctr" / "model.pt"
            init_args: List[str] = []
            if epoch > 0 and (only_epoch is None or prev_pctr_ckpt.is_file()):
                init_args = ["--init_ckpt", str(prev_pctr_ckpt)]
            pctr_cmd = [
                py, "-m", f"{_PKG}.train_pctr",
                "--train_path", accum_csv,
                "--output_dir", str(pctr_dir),
                "--text_embedding_model", str(models_cfg["embedding_model"]),
                "--emb_cache_path", str(emb_cache),
                "--batch_size", str(pctr_cfg["batch_size"]),
                "--dense_lr", str(pctr_cfg["dense_lr"]),
                "--sparse_lr", str(pctr_cfg["sparse_lr"]),
                "--train_epochs", str(pctr_cfg["train_epochs"]),
                "--id_dropout", str(pctr_cfg["id_dropout"]),
                "--seed", str(pctr_seed),
                *init_args,
            ]
            pctr_stage = Stage(
                name="train_pctr",
                epoch=epoch,
                kind="single",
                gpus=[gpus[0]],
                outputs=[pctr_dir / "model.pt"],
                cmd=pctr_cmd,
            )

            # Stage 2a: build_dpo_pairs
            pair_tasks: List[ShardTask] = []
            for g, gpu_id in enumerate(gpus):
                shard_out = ep_dir / f"dpo_pairs.shard{g}.jsonl"
                shard_log = ep_dir / f"pairs.shard{g}.log"
                cmd = [
                    py, "-m", f"{_PKG}.build_dpo_pairs",
                    "--input_path", str(data_cfg["input_path"]),
                    "--pctr_ckpt", str(pctr_dir / "model.pt"),
                    "--output_path", str(shard_out),
                    "--ad_llm_model", str(models_cfg["base_model"]),
                    "--text_embedding_model", str(models_cfg["embedding_model"]),
                    "--backend", str(loop_cfg["backend"]),
                    "--num_samples", str(loop_cfg["dpo_num_responses"]),
                    "--seed", str(pairs_ad_seed),
                    "--shuffle_seed", str(data_seed),
                    "--max_prompt_len", str(loop_cfg["max_prompt_len"]),
                    "--delta_threshold", str(reward_cfg["delta_threshold"]),
                    "--lambda_coef", str(reward_cfg["lambda_coef"]),
                    "--ad_count_penalty", str(reward_cfg["ad_count_penalty"]),
                    "--format_error_penalty", str(reward_cfg["format_error_penalty"]),
                    "--shard_index", str(g),
                    "--num_shards", str(ngpu),
                    *lora_args,
                ]
                pair_tasks.append(
                    ShardTask(
                        shard_index=g,
                        gpu=gpu_id,
                        cmd=cmd,
                        output_path=shard_out,
                        log_path=shard_log,
                    )
                )
            pairs_stage = Stage(
                name="build_dpo_pairs",
                epoch=epoch,
                kind="fanout",
                gpus=list(gpus),
                outputs=[pairs_path],
                shard_tasks=pair_tasks,
                merged_output=pairs_path,
            )

            # Stage 2b: train_dpo
            resume_args = ["--resume_adapter_path", adapter] if adapter else []
            epoch_rpo_alpha = float(dpo_cfg["rpo_alpha"]) if adapter else 0.0
            grad_accum = (
                int(dpo_cfg["grad_accum"]) if adapter else int(dpo_cfg["grad_accum_epoch0"])
            )
            lr = (
                float(dpo_cfg["lr_late"])
                if epoch >= int(dpo_cfg["lr_switch_epoch"])
                else float(dpo_cfg["lr_early"])
            )
            dpo_args = [
                "--train_path", str(pairs_path),
                "--policy_model", str(models_cfg["base_model"]),
                "--output_dir", str(dpo_dir),
                "--use_lora", "true",
                "--merge_adapter", "false",
                "--beta", str(dpo_cfg["beta"]),
                "--rpo_alpha", str(epoch_rpo_alpha),
                "--grad_accum_steps", str(grad_accum),
                "--learning_rate", str(lr),
                "--lora_rank", str(dpo_cfg["lora_rank"]),
                "--lora_alpha", str(dpo_cfg["lora_alpha"]),
                *resume_args,
            ]
            dpo_stage = Stage(
                name="train_dpo",
                epoch=epoch,
                kind="torchrun",
                gpus=list(gpus),
                outputs=[dpo_dir / "adapter_model.safetensors"],
                module=f"{_PKG}.train_dpo",
                args=dpo_args,
                output_dir=dpo_dir,
                max_attempts=int(dpo_cfg["max_attempts"]),
                straggler_pattern=f"{_PKG}.train_dpo",
            )

            epoch_stages = [sim_stage, pctr_stage, pairs_stage, dpo_stage]
            if only_epoch is None or epoch == only_epoch:
                for st in epoch_stages:
                    if only_stage is None or st.name == only_stage:
                        stages.append(st)

            adapter = str(dpo_dir)

        return stages
