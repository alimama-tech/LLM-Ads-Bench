"""Process-isolated multi-GPU execution primitives for training pipelines."""

from .fanout import ShardTask, run_fanout
from .gpus import (
    check_stragglers,
    detect_gpu_count,
    ensure_gpu_free,
    ensure_gpus_free,
    gpu_compute_pids,
    gpu_used_mb,
    resolve_gpus,
)
from .stage import Stage, base_stage_env, execute, is_stage_complete, python_executable
from .torchrun import find_torchrun, run_torchrun

__all__ = [
    "ShardTask",
    "Stage",
    "base_stage_env",
    "check_stragglers",
    "detect_gpu_count",
    "ensure_gpu_free",
    "ensure_gpus_free",
    "execute",
    "find_torchrun",
    "gpu_compute_pids",
    "gpu_used_mb",
    "is_stage_complete",
    "python_executable",
    "resolve_gpus",
    "run_fanout",
    "run_torchrun",
]
