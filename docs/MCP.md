# MCP video server (C++)

VisionLab exposes an **MCP (Model Context Protocol)** server implemented entirely in **C++17**.  
Clients (VS Code, Copilot, Claude Desktop, etc.) send **video paths** over stdio; the server runs the same offline pipelines as the CLI apps and returns **output paths + summaries**.

## Binary

```bash
cmake --build build --target mcp_video_server -j
./build/mcp_video_server   # stdio; logs on stderr only
```

## Tools

| Tool | Arguments (main) | Outputs |
| --- | --- | --- |
| `process_pose_video` | `video_path`, optional `model_path`, `smooth`, `out_dir`, `conf` | `mcp_out/*_pose_smooth.mp4`, `*_poses.csv`, `*_poses.json` |
| `process_hand_video` | `video_path`, optional `smooth`, `filter_gray`, model paths | `mcp_out/*_hands.mp4` |
| `ping` | — | Health string |

Default models (relative to project / `cwd`):

- Pose: `models/yolov8n-pose.onnx`
- Hands: `models/hand/palm_detection_mediapipe_2023feb.onnx`, `handpose_estimation_mediapipe_2023feb.onnx`

## Protocol

- **Transport:** stdio  
- **Framing:** `Content-Length: <n>\r\n\r\n` + JSON-RPC 2.0 body  
- **Methods:** `initialize`, `notifications/initialized`, `tools/list`, `tools/call`  
- **Protocol version:** `2024-11-05`

Stdout is reserved for MCP messages; diagnostics go to **stderr**.

## VS Code

Workspace config: [`.vscode/mcp.json`](../.vscode/mcp.json) (absolute paths via wrapper script).

Wrapper: [`scripts/mcp_video_server_vscode.sh`](../scripts/mcp_video_server_vscode.sh)  
Smoke test: [`scripts/test_mcp_stdio.sh`](../scripts/test_mcp_stdio.sh)

User `settings.json` (if workspace MCP is not picked up):

```json
"mcp": {
  "servers": {
    "cpp-video": {
      "type": "stdio",
      "command": "/ABSOLUTE/PATH/TO/VisionLab/scripts/mcp_video_server_vscode.sh",
      "cwd": "/ABSOLUTE/PATH/TO/VisionLab"
    }
  }
}
```

Reload the window after editing MCP config. Prefer **absolute** `video_path` values in tool calls.

## Example `tools/call`

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "process_pose_video",
    "arguments": {
      "video_path": "/path/to/clip.mp4",
      "out_dir": "mcp_out",
      "smooth": "one_euro"
    }
  }
}
```

## Implementation

| Path | Role |
| --- | --- |
| `apps/mcp_server/main.cpp` | MCP loop + tool handlers |
| `libs/pose/*` | Pose pipeline (ONNX Runtime) |
| `libs/hand/*` | Hand tracking on video frames |

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Server stuck “Starting…” in VS Code | Absolute command path; unbuffered stdio (built-in `setvbuf`); Camera not required for MCP |
| Model not found | Set `cwd` to repo root; models committed as `*.onnx` |
| No output files | Read tool result text for `out_video` / `mcp_out/` paths |
