#!/usr/bin/env bash
# Run hand webcam (capture shots on features / P), then build PDF with C++ report_pdf.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hand_webcam report_pdf -j
echo "=== Try gestures & press P for extra shots. Quit with q ==="
./build/hand_webcam --camera 0 --width 640 --height 480 --smooth one_euro || true
./build/report_pdf --shots report_shots --out project_report.pdf
echo "PDF: $ROOT/project_report.pdf"
open project_report.pdf 2>/dev/null || true
