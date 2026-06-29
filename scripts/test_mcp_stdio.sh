#!/usr/bin/env bash
# Minimal stdio smoke test for mcp_video_server
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/mcp_video_server"
cd "$ROOT"

send() {
  local body="$1"
  local n=${#body}
  printf 'Content-Length: %s\r\n\r\n%s' "$n" "$body"
}

{
  send '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0"}}}'
  send '{"jsonrpc":"2.0","method":"notifications/initialized"}'
  send '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
  send '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ping","arguments":{}}}'
} | "$BIN" 2>/tmp/mcp_err.txt | head -c 8000
echo
echo "--- stderr ---"
cat /tmp/mcp_err.txt
