"""Unified stage abstraction and subprocess execution entry point."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional

from .fanout import ShardTask, run_fanout
from .gpus import ensure_gpus_free
from .torchrun import run_torchrun


def python_executable() -> str:
    """Return the Python interpreter for child stage processes (honours ``PYTHON`` env)."""
    return os.environ.get("PYTHON") or sys.executable


def base_stage_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Build standard child-process environment for training stages."""
    env = dict(os.environ)
    env.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    env["WANDB_DISABLED"] = "true"
    if extra:
        env.update(extra)
    return env


@dataclass
class Stage:
    """Declarative training stage executed via :func:`execute`."""

    name: str
    epoch: int
    kind: str  # "single" | "fanout" | "torchrun"
    gpus: List[str]
    outputs: List[Path]
    cmd: Optional[List[str]] = None
    module: Optional[str] = None
    args: List[str] = field(default_factory=list)
    shard_tasks: List[ShardTask] = field(default_factory=list)
    merged_output: Optional[Path] = None
    merged_stats: Optional[Path] = None
    output_dir: Optional[Path] = None
    max_attempts: int = 1
    straggler_pattern: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    description: str = ""


def is_stage_complete(stage: Stage) -> bool:
    """A stage is complete iff every declared output file exists and is non-empty."""
    return bool(stage.outputs) and all(
        p.is_file() and p.stat().st_size > 0 for p in stage.outputs
    )


def execute(
    stage: Stage,
    gpu_wait_seconds: float = 120.0,
    gpu_mem_threshold_mb: int = 2000,
    retry_sleep_seconds: float = 10.0,
) -> bool:
    """Execute ``stage`` unless its outputs already exist. Returns True if executed, False if skipped."""
    if is_stage_complete(stage):
        first = stage.outputs[0]
        print(f"[skip] {stage.name} (epoch {stage.epoch}): {first} exists")
        return False

    env = base_stage_env(stage.env)

    if stage.kind == "single":
        if not stage.cmd:
            raise ValueError(f"Single stage '{stage.name}' has no command")
        ensure_gpus_free(
            stage.gpus,
            threshold_mb=gpu_mem_threshold_mb,
            wait_seconds=gpu_wait_seconds,
        )
        run_env = dict(env)
        if stage.gpus:
            run_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in stage.gpus)
        print(f"\n>>> {' '.join(stage.cmd)}\n")
        subprocess.run(stage.cmd, env=run_env, check=True)
        return True

    if stage.kind == "fanout":
        if not stage.shard_tasks or stage.merged_output is None:
            raise ValueError(f"Fanout stage '{stage.name}' requires shard_tasks and merged_output")
        ensure_gpus_free(
            stage.gpus,
            threshold_mb=gpu_mem_threshold_mb,
            wait_seconds=gpu_wait_seconds,
        )
        print(f"\n>>> {stage.name} fan-out over {len(stage.shard_tasks)} GPUs ({','.join(stage.gpus)})\n")
        resolved_tasks = [
            ShardTask(
                shard_index=t.shard_index,
                gpu=t.gpu,
                cmd=t.cmd,
                output_path=t.output_path,
                log_path=t.log_path,
                env={**env, **t.env, "CUDA_VISIBLE_DEVICES": str(t.gpu)},
                stats_path=t.stats_path,
            )
            for t in stage.shard_tasks
        ]
        n_lines = run_fanout(
            resolved_tasks,
            merged_output=stage.merged_output,
            merged_stats=stage.merged_stats,
        )
        print(f"[{stage.name}] merged {n_lines} rows -> {stage.merged_output}")
        return True

    if stage.kind == "torchrun":
        if not stage.module or stage.output_dir is None:
            raise ValueError(f"Torchrun stage '{stage.name}' requires module and output_dir")
        run_torchrun(
            module=stage.module,
            args=stage.args,
            gpus=stage.gpus,
            output_dir=stage.output_dir,
            required_outputs=stage.outputs,
            max_attempts=stage.max_attempts,
            retry_sleep_seconds=retry_sleep_seconds,
            straggler_pattern=stage.straggler_pattern,
            gpu_wait_seconds=gpu_wait_seconds,
            gpu_mem_threshold_mb=gpu_mem_threshold_mb,
            env=env,
            label=f"{stage.name} epoch {stage.epoch}",
        )
        return True

    raise ValueError(f"Unknown stage kind: {stage.kind!r}")
