#!/usr/bin/env bash
# Evaluate a single auction mechanism using the unified YAML configuration.
#
# Usage:
#   bash scripts/eval.sh <mechanism> [extra CLI flags...]
#
# Examples:
#   bash scripts/eval.sh pretrained_llm
#   bash scripts/eval.sh llm_auction --checkpoint models/llm_auction_lora
#   bash scripts/eval.sh rag_auction --eval-mode efficiency --max-eval-samples 50
#   CONFIG=configs/custom.yaml bash scripts/eval.sh mosaic --repeats 3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
CONFIG="${CONFIG:-configs/paper_baselines.yaml}"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  echo "Usage: bash scripts/eval.sh <mechanism> [extra evaluate CLI flags...]"
  echo ""
  echo "Available mechanisms: pretrained_llm | llm_auction | rag_auction | mosaic | all"
  echo "Environment: CONFIG=<yaml path> (default: configs/paper_baselines.yaml)"
  echo ""
  exec "$PYTHON" -m ad_bench.cli.evaluate --help
fi

MECHANISM="$1"
shift

exec "$PYTHON" -m ad_bench.cli.evaluate \
  --config "$CONFIG" \
  --mechanism "$MECHANISM" \
  "$@"
