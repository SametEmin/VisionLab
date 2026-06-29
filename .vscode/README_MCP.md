# VS Code + C++ MCP video server

## 1. Build the server (once)

```bash
cd /Users/sameteminozen/Desktop/cpp_model_inference
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mcp_video_server -j
```

Binary: `build/mcp_video_server`

## 2. Open this folder in VS Code

**File → Open Folder…** → `cpp_model_inference`

## 3. Enable MCP in VS Code

You need a recent VS Code with MCP support (e.g. **GitHub Copilot** / agent features that list MCP servers).

### Option A — Workspace file (recommended)

This repo includes:

`.vscode/mcp.json`

VS Code should discover the **cpp-video** server when the workspace is open.

1. Command Palette (`Cmd+Shift+P`) → **MCP: List Servers** (or **MCP: Open User Configuration**)
2. Confirm **cpp-video** appears and is running / can start
3. If prompted, allow the server for this workspace

### Option B — User `settings.json`

`Cmd+Shift+P` → **Preferences: Open User Settings (JSON)** and merge:

```json
"mcp": {
  "servers": {
    "cpp-video": {
      "type": "stdio",
      "command": "/Users/sameteminozen/Desktop/cpp_model_inference/build/mcp_video_server",
      "cwd": "/Users/sameteminozen/Desktop/cpp_model_inference"
    }
  }
}
```

Use **absolute paths** in user settings (`${workspaceFolder}` may not expand there).

## 4. Use the tools in chat

In Copilot Chat / Agent mode, ask something like:

- *Use process_pose_video on 21uf66tfhxrv.mp4*
- *Run the cpp-video MCP tool process_hand_video on my video at …*

Tools exposed by this server:

| Tool | Purpose |
| --- | --- |
| `process_pose_video` | Body pose + smooth → MP4, CSV, JSON under `mcp_out/` |
| `process_hand_video` | Hand landmarks on video → MP4 |
| `ping` | Health check |

Example arguments for pose:

```json
{
  "video_path": "/Users/sameteminozen/Desktop/cpp_model_inference/21uf66tfhxrv.mp4",
  "out_dir": "mcp_out",
  "smooth": "one_euro"
}
```

`video_path` should be an **absolute path** or relative to `cwd` (project root).

## 5. Smoke test outside VS Code

```bash
./scripts/test_mcp_stdio.sh
```

## Troubleshooting

| Issue | Fix |
| --- | --- |
| Server not listed | Update VS Code; install/enable Copilot; reload window |
| Spawn fails | Rebuild `mcp_video_server`; `chmod +x build/mcp_video_server` |
| Model not found | Set `cwd` to project root; ensure `models/yolov8n-pose.onnx` exists |
| No output files | Check `mcp_out/` under the project; paths in tool result text |
| macOS blocks binary | System Settings → Privacy; run once from Terminal |

Logs from the server go to the MCP output channel / stderr, not the chat.

Full guide: [docs/MCP.md](../docs/MCP.md)

