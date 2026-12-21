"""Multi-GPU sharded fan-out execution and ordered shard merging."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional


@dataclass
class ShardTask:
    """Single GPU worker specification inside a fan-out stage."""

    shard_index: int
    gpu: str
    cmd: List[str]
    output_path: Path
    log_path: Path
    env: Dict[str, str] = field(default_factory=dict)
    stats_path: Optional[Path] = None


def _merge_stats_dicts(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for item in items:
        for k, v in item.items():
            if isinstance(v, bool):
                merged[k] = v
            elif isinstance(v, (int, float)):
                merged[k] = merged.get(k, 0) + v
            elif isinstance(v, dict):
                sub = merged.setdefault(k, {})
                if isinstance(sub, dict):
                    for sk, sv in v.items():
                        if isinstance(sv, (int, float)):
                            sub[sk] = sub.get(sk, 0) + sv
                        else:
                            sub[sk] = sv
            else:
                merged[k] = v
    return merged


def run_fanout(
    tasks: List[ShardTask],
    merged_output: Path,
    merged_stats: Optional[Path] = None,
) -> int:
    """Launch all shard processes concurrently, fail on any non-zero exit, and merge in shard order."""
    if not tasks:
        raise ValueError("fanout stage requires at least one ShardTask")

    ordered = sorted(tasks, key=lambda t: t.shard_index)
    merged_output.parent.mkdir(parents=True, exist_ok=True)

    # Clean stale shard outputs before spawning workers.
    for task in ordered:
        task.output_path.parent.mkdir(parents=True, exist_ok=True)
        task.log_path.parent.mkdir(parents=True, exist_ok=True)
        if task.output_path.exists():
            task.output_path.unlink()
        if task.stats_path and task.stats_path.exists():
            task.stats_path.unlink()

    procs: List[tuple[ShardTask, subprocess.Popen, Any]] = []
    try:
        for task in ordered:
            log_file = open(task.log_path, "wb")
            proc = subprocess.Popen(
                task.cmd,
                env=task.env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            procs.append((task, proc, log_file))

        failures: List[tuple[int, int, Path]] = []
        for task, proc, log_file in procs:
            rc = proc.wait()
            log_file.close()
            if rc != 0:
                failures.append((task.shard_index, rc, task.log_path))
    except BaseException:
        for _, proc, log_file in procs:
            if proc.poll() is None:
                proc.terminate()
            try:
                log_file.close()
            except OSError:
                pass
        raise

    if failures:
        summary = ", ".join(
            f"shard {idx} (rc={rc}, log={log})" for idx, rc, log in failures
        )
        raise RuntimeError(f"[fanout] shard failure(s): {summary}")

    # Concatenate shard files in exact shard_index order into a temporary file then replace.
    tmp_out = merged_output.with_suffix(merged_output.suffix + ".tmp")
    total_lines = 0
    with open(tmp_out, "wb") as out_f:
        for task in ordered:
            if not task.output_path.is_file():
                raise RuntimeError(
                    f"[fanout] shard {task.shard_index} succeeded but did not produce {task.output_path}"
                )
            with open(task.output_path, "rb") as in_f:
                data = in_f.read()
                if data:
                    out_f.write(data)
                    if not data.endswith(b"\n"):
                        out_f.write(b"\n")
                    total_lines += data.count(b"\n") + (0 if data.endswith(b"\n") else 1)
    os.replace(tmp_out, merged_output)

    for task in ordered:
        if task.output_path.exists():
            task.output_path.unlink()

    if merged_stats is not None:
        stats_items: List[Dict[str, Any]] = []
        for task in ordered:
            if task.stats_path and task.stats_path.is_file():
                try:
                    stats_items.append(json.loads(task.stats_path.read_text(encoding="utf-8")))
                finally:
                    task.stats_path.unlink()
        if stats_items:
            agg = _merge_stats_dicts(stats_items)
            merged_stats.parent.mkdir(parents=True, exist_ok=True)
            tmp_stats = merged_stats.with_suffix(merged_stats.suffix + ".tmp")
            tmp_stats.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_stats, merged_stats)

    return total_lines
