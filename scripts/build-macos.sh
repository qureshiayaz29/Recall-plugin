#!/usr/bin/env bash
# Build the Recall package for macOS: universal helper + bundled embedder.
# Output: dist/Recall/ (the package folder), dist/Recall.sublime-package, dist/Recall-<version>-macos.zip
#
# Optional signing (needs your Apple Developer ID):
#   DEVELOPER_ID="Developer ID Application: Your Name (TEAMID)" NOTARY_PROFILE=recall scripts/build-macos.sh
# Create the notary profile once with:
#   xcrun notarytool store-credentials recall --apple-id you@example.com --team-id TEAMID
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VERSION="$(grep -m1 '^version' helper/Cargo.toml | cut -d'"' -f2)"
ARCHS="${ARCHS:-aarch64 x86_64}"
DIST="$ROOT/dist"
PKG="$DIST/Recall"

echo "==> Recall $VERSION ($ARCHS)"
rm -rf "$DIST"
mkdir -p "$PKG/bin/models"

bins=()
for arch in $ARCHS; do
  target="$arch-apple-darwin"
  rustup target add "$target" >/dev/null
  echo "==> Building helper for $target"
  MACOSX_DEPLOYMENT_TARGET=12.0 cargo build --manifest-path helper/Cargo.toml --release --target "$target"
  bins+=("helper/target/$target/release/recall-helper")
done
if [[ ${#bins[@]} -gt 1 ]]; then
  lipo -create -output "$PKG/bin/recall-helper" "${bins[@]}"
else
  cp "${bins[0]}" "$PKG/bin/recall-helper"
fi
chmod +x "$PKG/bin/recall-helper"
lipo -info "$PKG/bin/recall-helper"

echo "==> Fetching embedder"
scripts/fetch-models.sh
# shellcheck source=models.env
source scripts/models.env
cp ".models/$EMBEDDER_FILE" "$PKG/bin/models/$EMBEDDER_FILE"

echo "==> Copying plugin"
rsync -a --exclude '__pycache__' --exclude '*.pyc' package/ "$PKG/"
cp LICENSE "$PKG/LICENSE"

if [[ -n "${DEVELOPER_ID:-}" ]]; then
  echo "==> Signing"
  codesign --force --options runtime --timestamp --sign "$DEVELOPER_ID" "$PKG/bin/recall-helper"
  codesign --verify --strict --verbose=2 "$PKG/bin/recall-helper"
  if [[ -n "${NOTARY_PROFILE:-}" ]]; then
    echo "==> Notarizing"
    ditto -c -k "$PKG/bin/recall-helper" "$DIST/helper-notarize.zip"
    xcrun notarytool submit "$DIST/helper-notarize.zip" --keychain-profile "$NOTARY_PROFILE" --wait
    rm "$DIST/helper-notarize.zip"
  fi
else
  echo "==> Not signing (set DEVELOPER_ID to sign)"
fi

echo "==> Packaging"
(cd "$PKG" && zip -qry -X "$DIST/Recall.sublime-package" .)
(cd "$DIST" && zip -qry -X "Recall-$VERSION-macos.zip" Recall)
du -sh "$PKG" "$DIST"/*.zip "$DIST"/*.sublime-package
echo "==> Done: $DIST"
