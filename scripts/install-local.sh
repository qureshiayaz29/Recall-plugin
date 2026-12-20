#!/usr/bin/env bash
# Install the built package into your Sublime Text Packages folder.
# Run scripts/build-macos.sh first (ARCHS=aarch64 for a faster local build).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/dist/Recall"
DEST="$HOME/Library/Application Support/Sublime Text/Packages/Recall"
[[ -x "$SRC/bin/recall-helper" ]] || { echo "Build first: ARCHS=aarch64 scripts/build-macos.sh" >&2; exit 1; }
mkdir -p "$DEST"
rsync -a --delete "$SRC/" "$DEST/"
echo "Installed to $DEST"
echo "Sublime Text reloads it automatically. Try ctrl+option+F."
