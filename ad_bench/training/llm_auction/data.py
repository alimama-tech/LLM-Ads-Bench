"""
Data helpers for the LLM-Auction IRPO pipeline.
"""

import json
import os
import random
from typing import Dict, Iterable, Iterator, List, Optional

from ...constants import Sample
from ...core.dataset import DatasetModule


def load_samples(
    input_path: str,
    shuffle_seed: Optional[int] = None,
) -> List[Sample]:
    """Load pre-split JSONL benchmark samples (e.g., data/train.jsonl), optionally shuffled."""
    samples = DatasetModule().load_dataset(input_path)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(samples)
    return samples


def write_jsonl(path: str, rows: Iterable[Dict]) -> int:
    """Write an iterable of dicts to a JSONL file; returns the row count."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(paths) -> Iterator[Dict]:
    """Yield dict rows from one or more JSONL files (comma-separated or list)."""
    if isinstance(paths, str):
        paths = [p.strip() for p in paths.split(",") if p.strip()]
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def count_jsonl(paths) -> int:
    return sum(1 for _ in read_jsonl(paths))
