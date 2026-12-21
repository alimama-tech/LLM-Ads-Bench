"""Torchrun DDP launcher with straggler guard, GPU readiness checks, and bounded retries."""

from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

from .gpus import check_stragglers, ensure_gpus_free


def find_torchrun() -> str:
    """Locate ``torchrun`` on ``PATH`` (allows stubbing in tests)."""
    exe = shutil.which("torchrun")
    if not exe:
        raise FileNotFoundError(
            "torchrun not found on PATH. Install PyTorch / training dependencies in your environment."
        )
    return exe


def run_torchrun(
    module: str,
    args: List[str],
    gpus: Sequence[str],
    output_dir: Path,
    required_outputs: Sequence[Path],
    max_attempts: int = 4,
    retry_sleep_seconds: float = 10.0,
    straggler_pattern: Optional[str] = None,
    gpu_wait_seconds: float = 120.0,
    gpu_mem_threshold_mb: int = 2000,
    env: Optional[Dict[str, str]] = None,
    label: str = "",
) -> None:
    """Execute ``torchrun --nproc_per_node=<N> -m <module> ...`` with retries until outputs exist."""
    torchrun_exe = find_torchrun()
    attempts = max(1, int(max_attempts))
    gpu_list = ",".join(str(g) for g in gpus)
    run_env = dict(env) if env is not None else {}
    run_env["CUDA_VISIBLE_DEVICES"] = gpu_list
    tag = label or module

    cmd = [
        torchrun_exe,
        f"--nproc_per_node={len(gpus)}",
        "-m",
        module,
        *args,
    ]

    for attempt in range(1, attempts + 1):
        if straggler_pattern:
            check_stragglers(straggler_pattern)
        ensure_gpus_free(
            gpus,
            threshold_mb=gpu_mem_threshold_mb,
            wait_seconds=gpu_wait_seconds,
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)

        print(f"[{tag}] attempt {attempt}/{attempts}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=run_env, check=False)

        if proc.returncode == 0 and all(
            p.is_file() and p.stat().st_size > 0 for p in required_outputs
        ):
            return

        print(
            f"[{tag}] attempt {attempt}/{attempts} failed "
            f"(rc={proc.returncode}, outputs_ok={all(p.is_file() and p.stat().st_size > 0 for p in required_outputs)})",
            file=sys.stderr,
        )
        if attempt < attempts and retry_sleep_seconds > 0:
            time.sleep(retry_sleep_seconds)

    raise RuntimeError(f"[{tag}] all {attempts} attempts failed")
