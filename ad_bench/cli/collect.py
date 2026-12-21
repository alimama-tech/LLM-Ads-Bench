"""Aggregate structured local experiment runs and compute Pareto-based overall rankings."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from ..mechanisms.registry import DISPLAY_NAMES
from ..utils.leaderboard import LeaderboardModule


def attach_pareto_ranks(summaries: List[Dict]) -> List[Dict]:
    """Attach Paper Section 4.3.3 Pareto ranks to complete (efficiency + property) summary groups."""
    entries = {}
    for row in summaries:
        if (
            "efficiency.social_welfare_avg.mean" in row
            and "efficiency.read_depth_avg.mean" in row
            and "property.monotonicity_rate.mean" in row
            and "property.average_regret.mean" in row
        ):
            entries[row["group"]] = {
                "efficiency_metrics": {
                    "social_welfare_avg": row["efficiency.social_welfare_avg.mean"],
                    "read_depth_avg": row["efficiency.read_depth_avg.mean"],
                },
                "property_metrics": {
                    "monotonicity_rate": row["property.monotonicity_rate.mean"],
                    "average_regret": row["property.average_regret.mean"],
                },
            }

    if not entries:
        return summaries

    ranked = LeaderboardModule.rank_entries(entries)
    rank_lookup = {entry["mechanism_name"]: entry for entry in ranked}
    for row in summaries:
        r = rank_lookup.get(row["group"])
        if r is not None:
            row["ranking.eff_score"] = r["eff_score"]
            row["ranking.r_E"] = r["r_E"]
            row["ranking.r_P"] = r["r_P"]
            row["ranking.layer"] = r["layer"]
            row["ranking.rank"] = r["rank"]

    summaries.sort(key=lambda r: (r.get("ranking.rank", float("inf")), r.get("mechanism", "")))
    return summaries


def collect(root) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Collect completed runs under ``root``, group by exact configuration, and compute mean/std + Pareto ranks."""
    runs, excluded, groups = [], [], defaultdict(list)
    for path in sorted(Path(root).rglob("manifest.json")):
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
            if m.get("status") != "completed" or not m.get("complete"):
                raise ValueError("failed or incomplete run")
            metrics = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
            config = dict(m["config"])
            repeat = config.pop("repeat_id")
            for key in ("output_root", "config", "save_results", "report_dir"):
                config.pop(key, None)
            identity = {
                k: m.get(k)
                for k in (
                    "efficiency_dataset_sha256",
                    "property_dataset_sha256",
                    "declared_models",
                    "checkpoint_sha256",
                    "code_revision",
                    "source_sha256",
                    "mechanism_parameters",
                    "user_llm_parameters",
                    "property_protocol",
                )
            }
            identity["config"] = config
            group = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            flat = {
                f"{dimension}.{key}": value
                for dimension, values in metrics.items()
                for key, value in values.items()
            }
            if not flat or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) for v in flat.values()
            ):
                raise ValueError("missing or non-finite numeric metrics")
            mech = config["mechanism"]
            row = dict(
                run=str(path.parent),
                group=group,
                repeat_id=repeat,
                mechanism=mech,
                display_name=DISPLAY_NAMES.get(mech, mech),
                parameters=json.dumps(identity, sort_keys=True),
                **flat,
            )
            groups[group].append(row)
            runs.append(row)
        except (ValueError, KeyError, OSError, TypeError) as e:
            excluded.append({"run": str(path.parent), "reason": str(e)})

    summaries = []
    for group, rows in groups.items():
        if len({r["repeat_id"] for r in rows}) != len(rows):
            excluded.extend(
                {"run": r["run"], "reason": "duplicate repeat: group excluded"} for r in rows
            )
            continue
        keys = [{k for k in row if "." in k} for row in rows]
        if any(k != keys[0] for k in keys):
            excluded.extend({"run": r["run"], "reason": "inconsistent metric schema"} for r in rows)
            continue
        summary = dict(
            group=group,
            mechanism=rows[0]["mechanism"],
            display_name=rows[0]["display_name"],
            n=len(rows),
            parameters=rows[0]["parameters"],
        )
        for key in sorted(keys[0]):
            values = [r[key] for r in rows]
            summary[key + ".mean"] = statistics.mean(values)
            summary[key + ".std"] = statistics.stdev(values) if len(values) > 1 else "N/A"
        summaries.append(summary)

    attach_pareto_ranks(summaries)
    return runs, summaries, excluded


def _write_csv(path: Path, rows: List[Dict]) -> None:
    keys = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(input_root, output_dir) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Aggregate runs under ``input_root`` and write runs.csv, summary.csv, summary.md, excluded_runs.csv."""
    runs, summaries, excluded = collect(input_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("runs", runs), ("summary", summaries), ("excluded_runs", excluded)]:
        _write_csv(out / f"{name}.csv", rows)

    priority_cols = [
        "ranking.rank",
        "display_name",
        "mechanism",
        "n",
        "ranking.r_E",
        "ranking.r_P",
        "ranking.layer",
        "ranking.eff_score",
    ]
    all_keys = sorted({k for r in summaries for k in r} - {"parameters"})
    keys = [c for c in priority_cols if c in all_keys] + [c for c in all_keys if c not in priority_cols]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in summaries]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Collected {len(runs)} runs, {len(summaries)} groups -> {out} (excluded {len(excluded)})")
    return runs, summaries, excluded


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, help="root directory containing structured run outputs")
    parser.add_argument("--output-dir", required=True, help="directory to write runs.csv / summary.csv / summary.md")
    args = parser.parse_args(argv)
    write_report(args.input_root, args.output_dir)


if __name__ == "__main__":
    main()
