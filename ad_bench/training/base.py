"""Abstract base class and config override utilities for modular mechanism trainers."""

from abc import ABC, abstractmethod
from copy import deepcopy
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

from ..config import _parse_scalar, load_yaml
from .runtime import Stage, ensure_gpus_free, execute


def coerce_value(value: Any, target_type: Any, key_name: str = "") -> Any:
    """Coerce a YAML/env/CLI scalar to ``target_type`` (handles YAML 1.1 scientific-notation strings)."""
    if value is None:
        return None
    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("1", "true", "yes"):
                return True
            if low in ("0", "false", "no"):
                return False
        raise ValueError(f"Invalid boolean for {key_name!r}: {value!r}")
    if target_type is int:
        if isinstance(value, bool):
            raise ValueError(f"Expected int for {key_name!r}, got bool {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            return int(value.strip())
        raise ValueError(f"Expected int for {key_name!r}, got {value!r}")
    if target_type is float:
        if isinstance(value, bool):
            raise ValueError(f"Expected float for {key_name!r}, got bool {value!r}")
        return float(value)
    if target_type is str:
        return str(value)
    if target_type is list:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            parsed = _parse_scalar(value)
            if isinstance(parsed, list):
                return parsed
        raise ValueError(f"Expected list for {key_name!r}, got {value!r}")
    return value


def parse_set_override(spec: str) -> Tuple[str, str, Any]:
    """Parse ``section.key=value`` into ``(section, key, parsed_scalar)``."""
    if "=" not in spec:
        raise ValueError(f"Invalid --set override {spec!r}; expected section.key=value")
    lhs, rhs = spec.split("=", 1)
    lhs = lhs.strip()
    if "." not in lhs:
        raise ValueError(f"Invalid --set key {lhs!r}; expected section.key (e.g. loop.epochs=3)")
    section, key = lhs.split(".", 1)
    section, key = section.strip(), key.strip()
    if not section or not key or "." in key:
        raise ValueError(f"Invalid --set key {lhs!r}; expected section.key")
    return section, key, _parse_scalar(rhs)


class BaseTrainer(ABC):
    """Base orchestrator for process-isolated multi-GPU mechanism training."""

    name: str = ""
    default_config: str = ""
    description: str = ""

    # Subclasses define:
    #   SECTION_SCHEMA: Dict[section, Dict[key, Tuple[default, type]]]
    #   LEGACY_ENV_MAP: Dict[UPPER_ENV, Tuple[section, key]]
    #   LEGACY_FLAT_YAML_MAP: Dict[flat_key, Tuple[section, key]]
    SECTION_SCHEMA: Dict[str, Dict[str, Tuple[Any, Optional[Type[Any]]]]] = {}
    LEGACY_ENV_MAP: Dict[str, Tuple[str, str]] = {}
    LEGACY_FLAT_YAML_MAP: Dict[str, Tuple[str, str]] = {}

    def default_config_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            section: {k: deepcopy(default) for k, (default, _) in fields.items()}
            for section, fields in self.SECTION_SCHEMA.items()
        }

    def _set_validated(self, cfg: Dict[str, Dict[str, Any]], section: str, key: str, value: Any) -> None:
        if section not in self.SECTION_SCHEMA:
            raise ValueError(
                f"Unknown config section {section!r} for trainer {self.name!r}. "
                f"Allowed sections: {sorted(self.SECTION_SCHEMA.keys())}"
            )
        if key not in self.SECTION_SCHEMA[section]:
            raise ValueError(
                f"Unknown config key '{section}.{key}' for trainer {self.name!r}. "
                f"Allowed keys in '{section}': {sorted(self.SECTION_SCHEMA[section].keys())}"
            )
        _, expected_type = self.SECTION_SCHEMA[section][key]
        cfg[section][key] = (
            coerce_value(value, expected_type, f"{section}.{key}")
            if expected_type is not None
            else value
        )

    def load_config(
        self,
        config_path: Optional[str] = None,
        set_overrides: Sequence[str] = (),
        env: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Load sectioned (or legacy flat) YAML config, then apply legacy env vars and ``--set`` overrides."""
        cfg = self.default_config_dict()
        path = config_path or self.default_config
        if path:
            p = Path(path)
            if not p.is_file():
                raise FileNotFoundError(f"Training config file not found: {path}")
            raw = load_yaml(p)
            is_sectioned = any(
                k in self.SECTION_SCHEMA and isinstance(v, dict) for k, v in raw.items()
            )
            if is_sectioned:
                for section, sdata in raw.items():
                    if section not in self.SECTION_SCHEMA:
                        raise ValueError(
                            f"Unknown config section {section!r} in {path}. "
                            f"Allowed: {sorted(self.SECTION_SCHEMA.keys())}"
                        )
                    if sdata is None:
                        continue
                    if not isinstance(sdata, dict):
                        raise ValueError(f"Config section {section!r} in {path} must be a mapping")
                    for key, val in sdata.items():
                        self._set_validated(cfg, section, key, val)
            else:
                # Legacy flat YAML compatibility (e.g., old configs/train_llm_auction.yaml)
                for flat_key, val in raw.items():
                    target = self.LEGACY_FLAT_YAML_MAP.get(flat_key)
                    if target is None:
                        raise ValueError(
                            f"Unknown legacy flat configuration key {flat_key!r} in {path}"
                        )
                    self._set_validated(cfg, target[0], target[1], val)

        environ = os.environ if env is None else env
        for env_name, (section, key) in self.LEGACY_ENV_MAP.items():
            if env_name in environ and environ[env_name] != "":
                print(
                    f"[deprecated] Environment override {env_name} is deprecated; "
                    f"use --set {section}.{key}=... instead.",
                    file=sys.stderr,
                )
                self._set_validated(cfg, section, key, _parse_scalar(environ[env_name]))

        for spec in set_overrides:
            section, key, val = parse_set_override(spec)
            self._set_validated(cfg, section, key, val)

        return cfg

    @abstractmethod
    def validate(self, config: Dict[str, Dict[str, Any]]) -> None:
        """Validate required files/paths before launching GPU stages."""

    @abstractmethod
    def plan(
        self,
        config: Dict[str, Dict[str, Any]],
        gpus: List[str],
        only_stage: Optional[str] = None,
        only_epoch: Optional[int] = None,
    ) -> List[Stage]:
        """Return the ordered list of stages to execute."""

    def run(
        self,
        config: Dict[str, Dict[str, Any]],
        gpus: List[str],
        only_stage: Optional[str] = None,
        only_epoch: Optional[int] = None,
    ) -> None:
        """Validate inputs, plan stages, and execute them sequentially with process isolation."""
        self.validate(config)
        runtime_cfg = config.get("runtime", {})
        gpu_wait = float(runtime_cfg.get("gpu_wait_seconds", 120.0))
        gpu_thresh = int(runtime_cfg.get("gpu_mem_threshold_mb", 2000))
        retry_sleep = float(runtime_cfg.get("retry_sleep_seconds", 10.0))

        stages = self.plan(config, gpus, only_stage=only_stage, only_epoch=only_epoch)
        for stage in stages:
            execute(
                stage,
                gpu_wait_seconds=gpu_wait,
                gpu_mem_threshold_mb=gpu_thresh,
                retry_sleep_seconds=retry_sleep,
            )

        ensure_gpus_free(gpus, threshold_mb=gpu_thresh, wait_seconds=gpu_wait)
