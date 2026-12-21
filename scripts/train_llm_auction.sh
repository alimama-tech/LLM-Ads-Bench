#!/usr/bin/env bash
# Deprecated compatibility wrapper; delegates to scripts/train.sh llm_auction.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[deprecated] scripts/train_llm_auction.sh is superseded by: bash scripts/train.sh llm_auction ..." >&2
exec bash "$SCRIPT_DIR/train.sh" llm_auction "$@"
