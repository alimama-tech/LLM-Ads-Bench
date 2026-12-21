#!/usr/bin/env bash
# One-click reproduction of all paper baselines with automatic Pareto summary.
#
# Reads fixed paper hyperparameters from configs/paper_baselines.yaml, evaluates
# every mechanism in run_mechanisms across the configured repeats, and writes
# runs.csv, summary.csv, summary.md (with Pareto ranks), and excluded_runs.csv.
#
# Usage:
#   bash scripts/reproduce_paper.sh [extra evaluate CLI flags...]
#
# Examples:
#   bash scripts/reproduce_paper.sh
#   bash scripts/reproduce_paper.sh --checkpoint models/llm_auction_lora
#   bash scripts/reproduce_paper.sh --eval-mode efficiency --repeats 1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
CONFIG="${CONFIG:-configs/paper_baselines.yaml}"

exec "$PYTHON" -m ad_bench.cli.evaluate \
  --config "$CONFIG" \
  --mechanism all \
  "$@"
