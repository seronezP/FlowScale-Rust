#!/usr/bin/env bash
# Build the release binary and package a standalone, double-clickable FlowScale.app bundle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cargo build --release

BIN="$ROOT/target/release/flowscale-macos"
APP_DIR="$ROOT/dist/FlowScale.app"
CONTENTS="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RESOURCES_DIR="$CONTENTS/Resources"

if [[ ! -f "$BIN" ]]; then
  echo "error: release binary not found at $BIN" >&2
  exit 1
fi

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR/models"

cp "$BIN" "$MACOS_DIR/FlowScale"
chmod +x "$MACOS_DIR/FlowScale"

if [[ -f "$ROOT/models/neural_hlsl_weights.bin" ]]; then
  cp "$ROOT/models/neural_hlsl_weights.bin" "$RESOURCES_DIR/models/neural_hlsl_weights.bin"
fi

cat > "$CONTENTS/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>FlowScale</string>
    <key>CFBundleIdentifier</key>
    <string>com.flowscale.macos</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>FlowScale</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>0.1.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
PLIST

echo "Created $APP_DIR"
