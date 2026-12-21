"""
Unified evaluation CLI for LLM-Ads Bench (single mechanism or full baseline reproduction).

Flow:
    configs/paper_baselines.yaml -> BenchmarkConfig -> Mechanism Registry -> BenchmarkRunner
    -> structured manifest.json / metrics.json -> automatic Pareto summary report (on --mechanism all).
"""

import argparse
from dataclasses import asdict, is_dataclass
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional
import uuid

from ..benchmark_runner import BenchmarkRunner
from ..config import BenchmarkConfig, DEFAULT_BENCHMARK_CONFIG, LLMAuctionConfig
from ..core.user_llm import LLMUserSimulator
from ..mechanisms import build_mechanism, get_mechanism_spec, list_mechanisms
from ..utils.experiments import (
    checksum,
    load_efficiency_dataset,
    load_property_dataset,
    print_efficiency_metrics,
    print_property_metrics,
    resolve_checkpoint,
    write_json,
)
from ..utils.seeding import derive_seed
from .collect import write_report


def _git_info():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "diff", "HEAD", "--name-only"], text=True).strip())
        return rev, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _run_single_evaluation(
    mechanism_name: str,
    config: BenchmarkConfig,
    repeat_id: int,
    test_set,
    property_cases,
    eff_sha: Optional[str],
    prop_sha: Optional[str],
    source_sha: Dict[str, str],
    code_rev: Optional[str],
    code_dirty: Optional[bool],
    resolved_checkpoint: Optional[str],
) -> Dict[str, Any]:
    """Execute one (mechanism, repeat_id) evaluation with a fresh mechanism instance."""
    eval_cfg = config.eval
    spec = get_mechanism_spec(mechanism_name)
    mech_cfg = config.get_mechanism_config(mechanism_name)
    mech_params = asdict(mech_cfg) if is_dataclass(mech_cfg) else dict(mech_cfg)
    if mechanism_name == "llm_auction" and resolved_checkpoint:
        mech_params["checkpoint"] = resolved_checkpoint

    run_seed = derive_seed(eval_cfg.seed, repeat_id)

    print("=" * 60)
    print(
        f"  Benchmark: {spec.display_name} ({mechanism_name})  |  "
        f"eval={eval_cfg.eval_mode}  |  repeat={repeat_id}  |  run_seed={run_seed}"
    )
    print("=" * 60)

    runner = BenchmarkRunner(run_seed=run_seed)
    runner.register_mechanism(mechanism_name, build_mechanism(mechanism_name, mech_cfg))
    runner.register_user_llm(LLMUserSimulator(config=config.user_llm))

    run_dir = Path(eval_cfg.output_root) / f"{mechanism_name}_rep{repeat_id}_{uuid.uuid4().hex[:12]}"
    run_dir.mkdir(parents=True, exist_ok=False)

    run_config = dict(asdict(eval_cfg))
    run_config["mechanism"] = mechanism_name
    run_config["repeat_id"] = repeat_id
    run_config["checkpoint"] = resolved_checkpoint if mechanism_name == "llm_auction" else None

    manifest = {
        "schema_version": 3,
        "status": "running",
        "run_seed": run_seed,
        "code_revision": code_rev,
        "code_dirty": code_dirty,
        "mechanism_parameters": mech_params,
        "user_llm_parameters": asdict(config.user_llm),
        "property_protocol": {
            "N4": eval_cfg.n4,
            "N4_generate": eval_cfg.n4_generate,
            "max_format_retries": eval_cfg.max_format_retries,
        },
        "source_sha256": source_sha,
        "config": run_config,
        "efficiency_dataset_sha256": eff_sha,
        "property_dataset_sha256": prop_sha,
        "declared_models": {
            k: v
            for k, v in os.environ.items()
            if k in ("LLM_MODEL", "AD_LLM_MODEL", "USER_LLM_MODEL", "LLM_AUCTION_MODEL", "LOGPROB_MODEL")
        },
        "checkpoint_sha256": None,
    }
    if mechanism_name == "llm_auction" and resolved_checkpoint:
        manifest["checkpoint_sha256"] = {
            p.name: checksum(p)
            for p in Path(resolved_checkpoint).iterdir()
            if p.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
        }
    write_json(run_dir / "manifest.json", manifest)

    try:
        results = runner.run_full_benchmark(
            mechanism_name=mechanism_name,
            N4=eval_cfg.n4,
            max_eval_samples=eval_cfg.max_eval_samples,
            save_results=eval_cfg.save_results,
            max_workers=eval_cfg.max_workers,
            n4_generate=eval_cfg.n4_generate,
            max_format_retries=eval_cfg.max_format_retries,
            eval_mode=eval_cfg.eval_mode,
            test_set=test_set,
            property_cases=property_cases,
            output_dir=str(run_dir / "artifacts"),
        )
        metrics = {}
        for dimension in ("efficiency", "property"):
            res = results.get(dimension)
            if res:
                value = res[f"{dimension}_metrics"]
                metrics[dimension] = value._asdict() if hasattr(value, "_asdict") else value
        manifest["counts"] = {
            "efficiency_requested": (
                min(len(test_set), eval_cfg.max_eval_samples)
                if (test_set is not None and eval_cfg.max_eval_samples is not None)
                else (len(test_set) if test_set is not None else None)
            ),
            "efficiency_returned": (
                len(results["efficiency"]["evaluation_results"]) if results.get("efficiency") else None
            ),
            "property_requested": len(property_cases) if property_cases is not None else None,
            "property_returned": (
                len(results["property"]["property_results"]) if results.get("property") else None
            ),
        }
        manifest["status"] = "completed"
        manifest["complete"] = all(r.get("complete", False) for r in results.values() if r)
        write_json(run_dir / "metrics.json", metrics)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(run_dir / "manifest.json", manifest)

    print(f"\n{'─' * 60}")
    print(f"Benchmark results — {spec.display_name} (repeat {repeat_id})")
    print(f"{'─' * 60}")
    if results.get("efficiency"):
        print_efficiency_metrics(results["efficiency"]["efficiency_metrics"])
    if results.get("property"):
        print_property_metrics(results["property"]["property_metrics"])
    print(f"\n[OK] Saved run to {run_dir}\n")
    return results


def run_benchmark(
    config: BenchmarkConfig,
    mechanisms: List[str],
    repeats: int,
    report_dir: Optional[str] = None,
) -> None:
    """Preflight inputs, load datasets once, run all (repeat, mechanism) jobs, and optionally aggregate."""
    eval_cfg = config.eval
    run_efficiency = eval_cfg.eval_mode in ("efficiency", "both")
    run_property = eval_cfg.eval_mode in ("property", "both")

    if run_efficiency and not Path(eval_cfg.efficiency_dataset).is_file():
        raise FileNotFoundError(f"Efficiency dataset missing: {eval_cfg.efficiency_dataset}")
    if run_property and not Path(eval_cfg.property_dataset).is_file():
        raise FileNotFoundError(f"Fixed property dataset missing: {eval_cfg.property_dataset}")

    resolved_checkpoint = None
    if "llm_auction" in mechanisms:
        llm_cfg: LLMAuctionConfig = config.get_mechanism_config("llm_auction")
        resolved_checkpoint = str(
            resolve_checkpoint(llm_cfg.train_root, llm_cfg.checkpoint, llm_cfg.epoch)
        )
        print(f"Expected served LLM-Auction adapter: {resolved_checkpoint}")

    test_set = load_efficiency_dataset(eval_cfg.efficiency_dataset)[1] if run_efficiency else None
    property_cases = load_property_dataset(eval_cfg.property_dataset)[1] if run_property else None

    eff_sha = checksum(eval_cfg.efficiency_dataset) if run_efficiency else None
    prop_sha = checksum(eval_cfg.property_dataset) if run_property else None
    pkg_root = Path(__file__).resolve().parents[1]
    source_sha = {str(p.relative_to(pkg_root.parent)): checksum(p) for p in sorted(pkg_root.rglob("*.py"))}
    code_rev, code_dirty = _git_info()

    for repeat_id in range(repeats):
        for mechanism_name in mechanisms:
            _run_single_evaluation(
                mechanism_name=mechanism_name,
                config=config,
                repeat_id=repeat_id,
                test_set=test_set,
                property_cases=property_cases,
                eff_sha=eff_sha,
                prop_sha=prop_sha,
                source_sha=source_sha,
                code_rev=code_rev,
                code_dirty=code_dirty,
                resolved_checkpoint=resolved_checkpoint,
            )

    if report_dir:
        write_report(eval_cfg.output_root, report_dir)


def main(argv=None) -> None:
    available = list_mechanisms()
    parser = argparse.ArgumentParser(
        description="Unified evaluation CLI for LLM-Ads Bench (OpenAI-compatible API mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_BENCHMARK_CONFIG,
        help=f"YAML configuration file (default: {DEFAULT_BENCHMARK_CONFIG})",
    )
    parser.add_argument(
        "--mechanism",
        required=True,
        choices=available + ["all"],
        help="mechanism to evaluate, or 'all' to run every mechanism listed in the config",
    )
    parser.add_argument("--efficiency-dataset", default=None, help="override efficiency test JSONL path")
    parser.add_argument("--property-dataset", default=None, help="override fixed property test JSONL path")
    parser.add_argument(
        "--eval-mode",
        default=None,
        choices=["efficiency", "property", "both"],
        help="override evaluation dimension",
    )
    parser.add_argument("--max-eval-samples", type=int, default=None, help="cap efficiency-eval sample count")
    parser.add_argument("--max-workers", type=int, default=None, help="concurrent OpenAI API workers")
    parser.add_argument("--n4", type=int, default=None, help="compliant runs per perturbed bid")
    parser.add_argument("--n4-generate", type=int, default=None, help="maximum attempt budget per perturbed bid")
    parser.add_argument("--max-format-retries", type=int, default=None, help="inner format retries per property auction")
    parser.add_argument("--seed", type=int, default=None, help="base seed for deterministic per-repeat/per-request derivation")
    parser.add_argument("--repeats", type=int, default=None, help="number of repeats (default: 1 for single, config.repeats for 'all')")
    parser.add_argument("--output-root", default=None, help="root directory for structured run outputs")
    parser.add_argument("--report-dir", default=None, help="directory for aggregated summary + Pareto ranks")
    parser.add_argument("--train-root", default=None, help="LLM-Auction training output root")
    parser.add_argument("--checkpoint", default=None, help="explicit LLM-Auction LoRA adapter directory")
    parser.add_argument("--epoch", default=None, help="LLM-Auction epoch to select, or 'latest'")
    save_group = parser.add_mutually_exclusive_group()
    save_group.add_argument("--save", dest="save_results", action="store_true", default=None)
    save_group.add_argument("--no-save", dest="save_results", action="store_false", default=None)
    args = parser.parse_args(argv)

    config = BenchmarkConfig.from_file(args.config) if Path(args.config).is_file() else BenchmarkConfig()

    # Apply explicit CLI overrides onto EvalConfig and LLMAuctionConfig
    for field_name in (
        "efficiency_dataset",
        "property_dataset",
        "eval_mode",
        "max_eval_samples",
        "max_workers",
        "n4",
        "n4_generate",
        "max_format_retries",
        "seed",
        "output_root",
        "save_results",
    ):
        val = getattr(args, field_name)
        if val is not None:
            setattr(config.eval, field_name, val)

    llm_mech_dict = config.mechanisms.setdefault("llm_auction", {})
    for field_name in ("train_root", "checkpoint", "epoch"):
        val = getattr(args, field_name)
        if val is not None:
            llm_mech_dict[field_name] = val

    if args.mechanism == "all":
        mechanisms = list(config.run_mechanisms)
        repeats = args.repeats if args.repeats is not None else config.repeats
        report_dir = args.report_dir if args.report_dir is not None else config.eval.report_dir
    else:
        mechanisms = [args.mechanism]
        repeats = args.repeats if args.repeats is not None else 1
        report_dir = args.report_dir

    run_benchmark(config=config, mechanisms=mechanisms, repeats=repeats, report_dir=report_dir)


if __name__ == "__main__":
    main()
