"""GPU discovery, VRAM readiness polling, and straggler detection."""

import os
import re
import subprocess
import sys
import time
from typing import List, Mapping, Optional, Sequence


def detect_gpu_count() -> int:
    """Auto-detect visible GPU count via ``nvidia-smi -L`` (falls back to 1)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        lines = [line for line in out.splitlines() if line.strip()]
        return max(1, len(lines))
    except (OSError, subprocess.CalledProcessError):
        return 1


def resolve_gpus(
    gpus: Optional[str] = None,
    ngpu: Optional[int] = None,
    env: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Resolve an ordered list of GPU device IDs from CLI args, env vars, or auto-detection."""
    environ = os.environ if env is None else env
    gpu_list_str = gpus if gpus is not None else environ.get("GPU_LIST", "").strip()
    if gpu_list_str:
        resolved = [g.strip() for g in gpu_list_str.split(",") if g.strip()]
        if not resolved:
            raise ValueError(f"Invalid GPU list: {gpu_list_str!r}")
        return resolved

    if ngpu is not None:
        count = int(ngpu)
    elif environ.get("NGPU", "").strip():
        count = int(environ["NGPU"].strip())
    else:
        count = detect_gpu_count()

    if count < 1:
        raise ValueError(f"GPU count must be >= 1, got {count}")
    return [str(i) for i in range(count)]


def gpu_used_mb(dev: str) -> int:
    """Query used VRAM (MiB) on GPU ``dev`` via ``nvidia-smi``; returns 0 if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(dev),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        first_line = out.splitlines()[0] if out.splitlines() else ""
        digits = re.sub(r"[^0-9]", "", first_line)
        return int(digits) if digits else 0
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 0


def gpu_compute_pids(dev: str) -> List[int]:
    """Return compute-process PIDs currently holding VRAM on GPU ``dev``."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
                "-i",
                str(dev),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        pids: List[int] = []
        for line in out.splitlines():
            digits = re.sub(r"[^0-9]", "", line)
            if digits:
                pids.append(int(digits))
        return pids
    except (OSError, subprocess.CalledProcessError, ValueError):
        return []


def _process_ppid_uid(pid: int) -> tuple[Optional[int], Optional[int]]:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "ppid=,uid=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        parts = out.split()
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return None, None


def ensure_gpu_free(
    dev: str,
    threshold_mb: int = 2000,
    wait_seconds: float = 120.0,
    poll_interval: float = 3.0,
) -> None:
    """Poll until GPU ``dev`` drops below ``threshold_mb`` MiB or raise after ``wait_seconds``.

    Orphaned workers owned by the current user (PPID == 1) fail fast immediately
    instead of waiting for the timeout.
    """
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    my_uid = os.getuid() if hasattr(os, "getuid") else None

    while True:
        used = gpu_used_mb(dev)
        if used < threshold_mb:
            return

        for pid in gpu_compute_pids(dev):
            ppid, puid = _process_ppid_uid(pid)
            if ppid == 1 and my_uid is not None and puid == my_uid:
                raise RuntimeError(
                    f"[guard] Orphaned worker detected on GPU{dev} (pid={pid}, PPID=1). "
                    "Free it manually and re-run."
                )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"[guard] GPU{dev} still holds {used} MiB (>= {threshold_mb} MiB) "
                f"after waiting {wait_seconds:.0f}s. Free GPU{dev} or adjust --gpus, then re-run."
            )

        sleep_s = min(max(0.05, float(poll_interval)), remaining)
        print(
            f"[guard] GPU{dev} holds {used} MiB; waiting up to {remaining:.0f}s for VRAM release...",
            file=sys.stderr,
        )
        time.sleep(sleep_s)


def ensure_gpus_free(
    devs: Sequence[str],
    threshold_mb: int = 2000,
    wait_seconds: float = 120.0,
    poll_interval: float = 3.0,
) -> None:
    """Ensure every GPU in ``devs`` is below ``threshold_mb`` MiB."""
    for dev in devs:
        ensure_gpu_free(
            str(dev),
            threshold_mb=threshold_mb,
            wait_seconds=wait_seconds,
            poll_interval=poll_interval,
        )


def check_stragglers(pattern: str) -> None:
    """Fail fast if leftover processes matching ``pattern`` exist for the current user."""
    if not pattern:
        return
    uid = os.getuid() if hasattr(os, "getuid") else None
    cmd = ["pgrep", "-f", pattern]
    if uid is not None:
        cmd = ["pgrep", "-u", str(uid), "-f", pattern]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return
    if proc.returncode != 0 or not proc.stdout.strip():
        return
    my_pid = os.getpid()
    pids = [p.strip() for p in proc.stdout.splitlines() if p.strip() and p.strip() != str(my_pid)]
    if pids:
        raise RuntimeError(
            f"[guard] Existing {pattern!r} processes detected: {' '.join(pids)}. "
            "Stop them before re-running."
        )
