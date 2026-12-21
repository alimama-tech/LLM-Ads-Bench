"""Experiment dataset loading, checkpoint discovery, checksum, and metric display helpers."""

import hashlib
import json
from pathlib import Path
from typing import List, Tuple

from ..config import (
    DEFAULT_BENCHMARK_CONFIG,
    EFFICIENCY_DATASET,
    PROPERTY_DATASET,
    TRAIN_ROOT,
    BenchmarkConfig,
)
from ..constants import PropertyCase, Sample
from ..core.dataset import DatasetModule


def checksum(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value) -> None:
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def resolve_checkpoint(root=TRAIN_ROOT, checkpoint=None, epoch="latest") -> Path:
    if checkpoint:
        candidates = [Path(checkpoint)]
    elif str(epoch) == "latest":
        candidates = sorted(
            (p for p in Path(root).glob("iter[0-9]*/ckpt_dpo") if p.parent.name[4:].isdigit()),
            key=lambda p: int(p.parent.name[4:]),
            reverse=True,
        )
    else:
        candidates = [Path(root) / f"iter{int(epoch)}" / "ckpt_dpo"]

    for path in candidates:
        config = path / "adapter_config.json"
        weights = [path / "adapter_model.safetensors", path / "adapter_model.bin"]
        if config.is_file() and any(p.is_file() and p.stat().st_size for p in weights):
            try:
                data = json.loads(config.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not data.get("peft_type"):
                    continue
            except (ValueError, OSError):
                continue
            return path.resolve()

    raise ValueError(
        f"LLM-Auction checkpoint missing or incomplete: {candidates}. "
        "Train first: bash scripts/train.sh llm_auction; "
        "or pass --checkpoint /path/to/ckpt_dpo. Evaluation never starts training."
    )


def load_benchmark_config(path=DEFAULT_BENCHMARK_CONFIG) -> BenchmarkConfig:
    return BenchmarkConfig.from_file(path)


def load_efficiency_dataset(dataset_path: str = EFFICIENCY_DATASET) -> Tuple[DatasetModule, List[Sample]]:
    module = DatasetModule()
    samples = module.load_dataset(dataset_path)
    if not samples:
        raise ValueError(f"Efficiency dataset is empty: {dataset_path}")
    module.test_set = samples
    print(f"Efficiency dataset loaded: {len(samples)} samples (from {dataset_path})")
    return module, samples


def load_property_dataset(dataset_path: str = PROPERTY_DATASET) -> Tuple[DatasetModule, List[PropertyCase]]:
    module = DatasetModule()
    cases = module.load_property_dataset(dataset_path)
    print(f"Property dataset loaded: {len(cases)} cases (from {dataset_path})")
    return module, cases


def print_efficiency_metrics(eff_metrics) -> None:
    print("Efficiency metrics:")
    print(f"  - Avg revenue: {eff_metrics.revenue_avg:.4f}")
    print(f"  - Avg social welfare: {eff_metrics.social_welfare_avg:.4f}")
    print(f"  - Global CTR: {eff_metrics.ctr_global:.4f}")
    print(f"  - Avg CPC: {eff_metrics.cpc_global:.4f}")
    print(f"  - Avg read depth: {eff_metrics.read_depth_avg:.4f}")
    print(f"  - Avg ad count: {eff_metrics.ad_count_avg:.4f}")
    print(f"  - Format compliance rate: {eff_metrics.format_compliance_rate:.4f}")


def print_property_metrics(prop_metrics: dict) -> None:
    print("\nProperty metrics:")
    print(f"  - Allocation monotonicity rate: {prop_metrics['monotonicity_rate']:.4f}")
    print(f"  - General regret (abs): {prop_metrics['average_regret']:.4f}")
    print(f"  - General regret (rel): {prop_metrics.get('average_relative_regret', 0.0):.4f}")
    if "ir_satisfaction_rate" in prop_metrics:
        print(f"  - IR satisfaction rate: {prop_metrics['ir_satisfaction_rate']:.4f}")
    if prop_metrics.get("average_vf_regret", 0.0) > 0:
        print(f"  - VF regret (abs): {prop_metrics['average_vf_regret']:.4f}")
        print(f"  - VF regret (rel): {prop_metrics.get('average_vf_relative_regret', 0.0):.4f}")
