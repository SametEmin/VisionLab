# VisionLab — run on Mac

## Easiest

Double-click **VisionLab** on your Desktop (created by `scripts/package_macos_app.sh`).

Or:

```bash
cd /Users/sameteminozen/Desktop/cpp_model_inference
./scripts/package_macos_app.sh
open ~/Desktop/VisionLab.app
```

Allow **Camera** when macOS asks (System Settings → Privacy & Security → Camera).

## Menu (main window)

| Key | Action |
| --- | --- |
| **1** | Live hand webcam (gestures, filters, zoom, screenshots → PDF) |
| **2** | Pick a video → body pose + smooth (MP4/CSV/JSON in `mcp_out`) |
| **3** | Pick a video → hand tracking MP4 |
| **4** | Reveal outputs in Finder |
| **5** | Build PDF from `report_shots` |
| **Q** | Quit |

## Live mode keys

`q` back to menu · `p` screenshot · `f` filter · `s` smooth mode

## Rebuild

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target VisionLab report_pdf mcp_video_server -j
./scripts/package_macos_app.sh
```

## Also included

- CLI tools: `build/hand_webcam`, `build/pose_pipeline`, `build/mcp_video_server`
- VS Code MCP: `.vscode/mcp.json`
