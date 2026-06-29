#!/usr/bin/env python3
"""Export Ultralytics YOLOv8-pose to ONNX for the C++ runner.

Usage:
  pip install ultralytics
  python scripts/export_yolov8_pose.py
  python scripts/export_yolov8_pose.py --model yolov8s-pose.pt --imgsz 640

The ONNX file is written under models/ and is ready for:
  ./build/pose_estimate --model models/yolov8n-pose.onnx --image photo.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="yolov8n-pose.pt",
        help="Ultralytics pose checkpoint (n/s/m/l/x-pose)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models",
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    # opset 12 is widely supported by ONNX Runtime
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    src = Path(exported)
    dst = args.out_dir / src.name
    if src.resolve() != dst.resolve():
        dst.write_bytes(src.read_bytes())
        # keep original next to weights too; C++ uses models/
    print(f"ONNX ready: {dst}")
    print(
        "Run:\n"
        f"  ./build/pose_estimate --model {dst} --image your_photo.jpg"
    )


if __name__ == "__main__":
    main()
