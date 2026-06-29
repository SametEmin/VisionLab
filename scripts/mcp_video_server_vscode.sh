#!/bin/bash
# Wrapper for VS Code MCP — absolute paths, stable cwd, unbuffered where possible.
set -euo pipefail
ROOT="/Users/sameteminozen/Desktop/cpp_model_inference"
cd "$ROOT" || exit 1
export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:/usr/local/lib:${DYLD_FALLBACK_LIBRARY_PATH:-}"
BIN="$ROOT/build/mcp_video_server"
if [[ ! -x "$BIN" ]]; then
  echo "[mcp wrapper] missing $BIN — build with: cmake --build build --target mcp_video_server -j" >&2
  exit 1
fi
# Prefer stdbuf if present (Homebrew coreutils)
if command -v stdbuf >/dev/null 2>&1; then
  exec stdbuf -i0 -o0 -e0 "$BIN"
else
  exec "$BIN"
fi
