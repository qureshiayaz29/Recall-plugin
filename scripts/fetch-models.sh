#!/usr/bin/env bash
# Download the model files into .models/ and verify their checksums.
#   scripts/fetch-models.sh            # embedder only (bundled in the package)
#   scripts/fetch-models.sh --answerer # also the 1.3 GB Ask Mode model (for tests)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=models.env
source "$ROOT/scripts/models.env"
OUT="$ROOT/.models"
mkdir -p "$OUT"

sha() {
  if command -v shasum >/dev/null; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi
}

fetch() { # url file expected_sha
  local url="$1" file="$OUT/$2" want="$3"
  if [[ ! -f "$file" ]]; then
    echo "Downloading $2"
    curl -fL --retry 3 -C - -o "$file.partial" "$url"
    mv "$file.partial" "$file"
  fi
  local got; got="$(sha "$file")"
  echo "$2 sha256 $got"
  if [[ -n "$want" && "$got" != "$want" ]]; then
    echo "error: checksum mismatch for $2 (expected $want)" >&2
    rm -f "$file"
    exit 1
  fi
}

fetch "$EMBEDDER_URL" "$EMBEDDER_FILE" "$EMBEDDER_SHA256"
if [[ "${1:-}" == "--answerer" ]]; then
  fetch "$ANSWERER_URL" "answerer.gguf" "$ANSWERER_SHA256"
fi
