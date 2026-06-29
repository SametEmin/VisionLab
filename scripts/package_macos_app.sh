#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target report_pdf mcp_video_server VisionLab -j
APP="$ROOT/build/VisionLab.app"
DEST="${1:-$HOME/Desktop/VisionLab.app}"
rm -rf "$DEST"
cp -R "$APP" "$DEST"
# ad-hoc sign for Gatekeeper friendliness on local Mac
codesign --force --deep --sign - "$DEST" 2>/dev/null || true
echo "Installed: $DEST"
echo "Double-click VisionLab on your Desktop (allow Camera when prompted)."
open "$DEST" || true
