#!/usr/bin/env bash
# Unified training entry point for trainable LLM-Ads Bench mechanisms.
#
# Usage:
#   bash scripts/train.sh --list
#   bash scripts/train.sh <trainer> [--config <yaml>] [--gpus 0,1,...] [--set section.key=val ...]
#   bash scripts/train.sh llm_auction --only simulate --epoch 2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$(command -v python || command -v python3)}"

exec "$PYTHON" -m ad_bench.training.launcher "$@"
