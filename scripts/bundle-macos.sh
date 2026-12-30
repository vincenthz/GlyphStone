#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="GlyphStone"
BIN_NAME="glyphstone"
PROFILE="${1:-release}"

if [[ "$PROFILE" == "debug" ]]; then
  CARGO_FLAGS=()
  TARGET_DIR="$ROOT_DIR/target/debug"
else
  CARGO_FLAGS=(--release)
  TARGET_DIR="$ROOT_DIR/target/release"
fi

BUNDLE_DIR="$TARGET_DIR/bundle/${APP_NAME}.app"
ICON_SRC="$ROOT_DIR/assets/icon.png"
ICNS_PATH="$ROOT_DIR/assets/AppIcon.icns"

echo "Building ${APP_NAME} (${PROFILE})..."
cargo build --manifest-path "$ROOT_DIR/Cargo.toml" "${CARGO_FLAGS[@]}"

# Regenerate AppIcon.icns if icon.png is newer or AppIcon.icns is missing.
if [[ -f "$ICON_SRC" && ( ! -f "$ICNS_PATH" || "$ICON_SRC" -nt "$ICNS_PATH" ) ]]; then
  echo "Generating AppIcon.icns from assets/icon.png..."
  ICONSET_DIR="$ROOT_DIR/target/AppIcon.iconset"
  rm -rf "$ICONSET_DIR"
  mkdir -p "$ICONSET_DIR"
  for sz in 16 32 128 256 512; do
    sips -z "$sz" "$sz" "$ICON_SRC" --out "$ICONSET_DIR/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -z "$sz2" "$sz2" "$ICON_SRC" --out "$ICONSET_DIR/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  if ! iconutil -c icns "$ICONSET_DIR" -o "$ICNS_PATH" 2>/dev/null; then
    python3 - "$ICONSET_DIR" "$ICNS_PATH" <<'PY'
import pathlib, struct, sys
iconset, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
mapping = [
    (b"icp4", "icon_16x16.png"), (b"ic11", "icon_16x16@2x.png"),
    (b"icp5", "icon_32x32.png"), (b"ic12", "icon_32x32@2x.png"),
    (b"ic07", "icon_128x128.png"), (b"ic13", "icon_128x128@2x.png"),
    (b"ic08", "icon_256x256.png"), (b"ic14", "icon_256x256@2x.png"),
    (b"ic09", "icon_512x512.png"), (b"ic10", "icon_512x512@2x.png"),
]
chunks = bytearray()
for tag, name in mapping:
    data = (iconset / name).read_bytes()
    chunks += tag + struct.pack(">I", len(data) + 8) + data
out.write_bytes(b"icns" + struct.pack(">I", len(chunks) + 8) + chunks)
PY
  fi
  rm -rf "$ICONSET_DIR"
fi

echo "Assembling ${BUNDLE_DIR}..."
rm -rf "$BUNDLE_DIR"
mkdir -p "$BUNDLE_DIR/Contents/MacOS" "$BUNDLE_DIR/Contents/Resources"

cp "$TARGET_DIR/$BIN_NAME" "$BUNDLE_DIR/Contents/MacOS/$APP_NAME"
cp "$ROOT_DIR/macos/Info.plist" "$BUNDLE_DIR/Contents/Info.plist"
if [[ -f "$ICNS_PATH" ]]; then
  cp "$ICNS_PATH" "$BUNDLE_DIR/Contents/Resources/AppIcon.icns"
fi

if command -v codesign >/dev/null 2>&1; then
  echo "Ad-hoc signing ${BUNDLE_DIR}..."
  codesign --force --deep --sign - "$BUNDLE_DIR"
fi

echo ""
echo "Done! Launch with:"
echo "  open \"$BUNDLE_DIR\""
echo "Or install to /Applications:"
echo "  cp -R \"$BUNDLE_DIR\" /Applications/"
