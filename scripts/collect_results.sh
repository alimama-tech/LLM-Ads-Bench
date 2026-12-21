#!/usr/bin/env bash
# Aggregate structured benchmark runs into runs.csv, summary.csv, summary.md
# (with Pareto ranks), and excluded_runs.csv.
#
# Usage:
#   bash scripts/collect_results.sh [input_root] [output_dir]
#   bash scripts/collect_results.sh --input-root results/experiments --output-dir results/paper_report
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$(command -v python || command -v python3)}"

if [[ "${1:-}" == -* ]]; then
  exec "$PYTHON" -m ad_bench.cli.collect "$@"
else
  INPUT_ROOT="${1:-results/experiments}"
  OUTPUT_DIR="${2:-results/paper_report}"
  shift $(( $# >= 2 ? 2 : $# ))
  exec "$PYTHON" -m ad_bench.cli.collect \
    --input-root "$INPUT_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    "$@"
fi
