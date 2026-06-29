# VisionLab

Professional C++17 computer-vision toolkit for **macOS**: live hand interaction, offline body pose, MCP video tools, and PDF session reports.

## Project layout

```
VisionLab/
├── apps/                      # Executables only
│   ├── visionlab/             # Main GUI app (VisionLab.app)
│   ├── pose_estimate/         # CLI pose on image/video/webcam
│   ├── pose_pipeline/         # CLI extract → track → smooth → export
│   ├── hand_webcam/           # CLI live hands
│   ├── mcp_server/            # MCP stdio server (videos in / out)
│   └── report_pdf/            # libharu PDF from screenshots
├── libs/                      # Static libraries
│   ├── core/                  # paths, resource root
│   ├── pose/                  # ONNX pose estimator, tracker, smoother, pipeline
│   ├── hand/                  # MediaPipe-style hand tracker, gestures, effects
│   └── platform/              # session capture, macOS Cocoa dialogs
├── cmake/                     # Dependencies + compiler options (LTO in Release)
├── models/                    # ONNX weights (bundled into .app)
├── macos/                     # Info.plist for app bundle
├── scripts/                   # package_macos_app.sh, MCP helpers
└── CMakeLists.txt
```

Public headers live under `libs/*/include/visionlab/...` (e.g. `visionlab/hand/tracker.hpp`).

## Build (Mac)

```bash
brew install cmake opencv onnxruntime libharu   # once
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./scripts/package_macos_app.sh                 # → ~/Desktop/VisionLab.app
open ~/Desktop/VisionLab.app
```

Release builds use **-O3** and **LTO** when the compiler supports it.

## Targets

| Target | Description |
| --- | --- |
| **VisionLab** | Complete app: live (blur + zoom + gray), pose video, hand video, PDF |
| `pose_estimate` | Quick pose CLI |
| `pose_pipeline` | Full smooth + CSV/JSON/video |
| `hand_webcam` | Live hands CLI |
| `mcp_video_server` | MCP tools `process_pose_video`, `process_hand_video` |
| `report_pdf` | Screenshots → PDF |

## Live controls (menu **1**)

- **Pinch** thumb+index → toggle **blur**
- **Two hands** apart → **zoom**
- **`g`** → **grayscale** on/off (single filter)
- **`q`** menu · **`p`** screenshot

## VS Code MCP

See **[docs/MCP.md](docs/MCP.md)** for tools, protocol, VS Code setup, and examples.

Quick config: `.vscode/mcp.json` and `scripts/mcp_video_server_vscode.sh`.

## License / notes

Research / portfolio project. Models: Ultralytics YOLOv8-pose, OpenCV Zoo MediaPipe hand ONNX.
