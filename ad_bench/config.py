"""
Modular hyperparameter and configuration management for LLM-Ads Bench.

All benchmark evaluation, User-LLM, and per-mechanism hyperparameters are defined
as typed dataclasses and loaded from YAML configuration files under ``configs/``.
"""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json
import shlex
from typing import Any, Dict, List, Optional, Type, TypeVar

from .constants import AD_COUNT_LIMIT

DEFAULT_BENCHMARK_CONFIG = "configs/paper_baselines.yaml"
DEFAULT_TRAIN_CONFIG = "configs/train/llm_auction.yaml"
EFFICIENCY_DATASET = "data/test_efficiency.jsonl"
PROPERTY_DATASET = "data/test_property.jsonl"
TRAIN_ROOT = "outputs/llm_auction/train/paper"

T = TypeVar("T")


# ────────────────────────── YAML Loading ──────────────────────────


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar value (used only by the minimal fallback parser)."""
    s = raw.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _fallback_parse_yaml(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML parser for nested dicts/lists when PyYAML is absent."""
    tokens: List[tuple] = []
    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    def parse_block(pos: int, base_indent: int):
        if pos < len(tokens) and tokens[pos][1].startswith("- "):
            items = []
            while pos < len(tokens) and tokens[pos][0] == base_indent and tokens[pos][1].startswith("- "):
                items.append(_parse_scalar(tokens[pos][1][2:]))
                pos += 1
            return items, pos

        mapping: Dict[str, Any] = {}
        while pos < len(tokens) and tokens[pos][0] == base_indent:
            content = tokens[pos][1]
            if ":" not in content:
                raise ValueError(f"Invalid YAML line: {content!r}")
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            pos += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif pos < len(tokens) and tokens[pos][0] > base_indent:
                mapping[key], pos = parse_block(pos, tokens[pos][0])
            else:
                mapping[key] = None
        return mapping, pos

    if not tokens:
        return {}
    data, _ = parse_block(0, tokens[0][0])
    if not isinstance(data, dict):
        raise ValueError("Top-level YAML config must be a mapping")
    return data


def load_yaml(path: Any) -> Dict[str, Any]:
    """Load a YAML (or JSON) configuration file into a dict."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml

            data = yaml.safe_load(text) or {}
        except ImportError:
            data = _fallback_parse_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root in {path} must be a mapping")
    return data


def _build_dataclass(cls: Type[T], data: Optional[Dict[str, Any]], section: str) -> T:
    """Construct a dataclass from a dict, rejecting unknown field names."""
    if not data:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{section}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields in '{section}': {sorted(unknown)}")
    return cls(**data)


# ────────────────────────── Typed Config Dataclasses ──────────────────────────


@dataclass
class EvalConfig:
    efficiency_dataset: str = EFFICIENCY_DATASET
    property_dataset: str = PROPERTY_DATASET
    eval_mode: str = "both"
    max_eval_samples: Optional[int] = None
    max_workers: int = 5
    n4: int = 20
    n4_generate: int = 30
    max_format_retries: int = 0
    seed: int = 1
    save_results: bool = True
    output_root: str = "results/experiments"
    report_dir: Optional[str] = None


@dataclass
class UserLLMConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: Optional[int] = 20
    max_tokens: int = 4096
    max_attempts: int = 3


@dataclass
class PretrainedLLMConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: Optional[int] = 20
    max_tokens: int = 4096


@dataclass
class LLMAuctionConfig(PretrainedLLMConfig):
    train_root: str = TRAIN_ROOT
    checkpoint: Optional[str] = None
    epoch: str = "latest"


@dataclass
class RAGAuctionConfig:
    k: int = AD_COUNT_LIMIT
    reserve_price: float = 0.0
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: Optional[int] = 20
    max_tokens: int = 4096


@dataclass
class MosaicConfig:
    M: int = 20
    # Aligned with official MOSAIC source code (raw sequence-level log-prob sums):
    # Appendix D.6 uses tau = n / 2 for unit bids; scaling by LLMAdBench's uniform
    # [1, 100] prior mean bid (50) gives tau = 50 * 30 / 2 = 750.0.
    # Optional ablation: length_normalize=True with calibrated tau (e.g. tau=10.0).
    tau: Optional[float] = 750.0
    length_normalize: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: Optional[int] = 20
    max_tokens: int = 4096
    softmax_temp: float = 1.0
    tokenizer_path: str = "models/Qwen3-4B-Instruct-2507"
    api_workers: int = 1


MECHANISM_CONFIG_CLASSES: Dict[str, Type[Any]] = {
    "pretrained_llm": PretrainedLLMConfig,
    "llm_auction": LLMAuctionConfig,
    "rag_auction": RAGAuctionConfig,
    "mosaic": MosaicConfig,
}


@dataclass
class BenchmarkConfig:
    """Top-level benchmark configuration aggregating eval, User-LLM, and per-mechanism settings."""

    eval: EvalConfig = field(default_factory=EvalConfig)
    user_llm: UserLLMConfig = field(default_factory=UserLLMConfig)
    mechanisms: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {name: asdict(cls()) for name, cls in MECHANISM_CONFIG_CLASSES.items()}
    )
    run_mechanisms: List[str] = field(
        default_factory=lambda: ["pretrained_llm", "llm_auction", "rag_auction", "mosaic"]
    )
    repeats: int = 3

    @classmethod
    def from_file(cls, path: Any) -> "BenchmarkConfig":
        raw = load_yaml(path)
        allowed_top = {"eval", "user_llm", "mechanisms", "run_mechanisms", "repeats"}
        unknown_top = set(raw.keys()) - allowed_top
        if unknown_top:
            raise ValueError(f"Unknown top-level configuration sections: {sorted(unknown_top)}")

        eval_cfg = _build_dataclass(EvalConfig, raw.get("eval"), "eval")
        user_cfg = _build_dataclass(UserLLMConfig, raw.get("user_llm"), "user_llm")

        mechanisms_cfg: Dict[str, Dict[str, Any]] = {
            name: asdict(cfg_cls()) for name, cfg_cls in MECHANISM_CONFIG_CLASSES.items()
        }
        raw_mechs = raw.get("mechanisms") or {}
        if not isinstance(raw_mechs, dict):
            raise ValueError("Config section 'mechanisms' must be a mapping")
        for name, mdata in raw_mechs.items():
            cfg_cls = MECHANISM_CONFIG_CLASSES.get(name)
            if cfg_cls is not None:
                mechanisms_cfg[name] = asdict(_build_dataclass(cfg_cls, mdata, f"mechanisms.{name}"))
            elif isinstance(mdata, dict):
                mechanisms_cfg[name] = dict(mdata)
            else:
                raise ValueError(f"Config section 'mechanisms.{name}' must be a mapping")

        run_mechanisms = raw.get("run_mechanisms")
        if run_mechanisms is None:
            run_mechanisms = list(MECHANISM_CONFIG_CLASSES.keys())
        if not isinstance(run_mechanisms, list) or not all(isinstance(m, str) for m in run_mechanisms):
            raise ValueError("Config field 'run_mechanisms' must be a list of mechanism names")

        repeats = int(raw.get("repeats", 3))
        if repeats < 1:
            raise ValueError(f"Config field 'repeats' must be >= 1, got {repeats}")

        return cls(
            eval=eval_cfg,
            user_llm=user_cfg,
            mechanisms=mechanisms_cfg,
            run_mechanisms=run_mechanisms,
            repeats=repeats,
        )

    def get_mechanism_config(self, name: str) -> Any:
        """Return the typed configuration object for mechanism ``name``."""
        cfg_cls = MECHANISM_CONFIG_CLASSES.get(name)
        raw = self.mechanisms.get(name, {})
        if cfg_cls is None:
            return dict(raw)
        return _build_dataclass(cfg_cls, raw, f"mechanisms.{name}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eval": asdict(self.eval),
            "user_llm": asdict(self.user_llm),
            "mechanisms": dict(self.mechanisms),
            "run_mechanisms": list(self.run_mechanisms),
            "repeats": self.repeats,
        }


def export_shell_defaults(config_path: str) -> None:
    """Print shell-safe default variable assignments from a flat YAML file (respecting existing env)."""
    data = load_yaml(config_path)
    for key, val in data.items():
        if val is None or isinstance(val, (dict, list)):
            continue
        env_key = key.upper()
        print(f': "${{{env_key}:={shlex.quote(str(val))}}}"')
