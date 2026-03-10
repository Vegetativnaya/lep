from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="FP16 where applicable")
    args = parser.parse_args()

    model = YOLO(args.weights)
    exported_path = model.export(
        format="tflite",
        int8=True,
        imgsz=args.imgsz,
        half=args.half,
    )
    print(f"Exported: {exported_path}")


if __name__ == "__main__":
    main()
