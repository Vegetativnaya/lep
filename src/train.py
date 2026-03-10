from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ycfg = cfg["yolo"]

    model = YOLO(ycfg["model"])

    common_args = {
        "data": ycfg["data"],
        "imgsz": ycfg.get("imgsz", 640),
        "batch": ycfg.get("batch", 16),
        "device": ycfg.get("device", 0),
        "workers": ycfg.get("workers", 8),
        "project": cfg.get("project", "runs"),
        "name": cfg.get("name", "powerline_defect"),
    }

    if args.val_only:
        metrics = model.val(**common_args)
        print(metrics)
        return

    train_args = {
        **common_args,
        "epochs": ycfg.get("epochs", 100),
        "patience": ycfg.get("patience", 25),
        "pretrained": ycfg.get("pretrained", True),
        "optimizer": ycfg.get("optimizer", "auto"),
        "lr0": ycfg.get("lr0", 0.01),
        "cos_lr": ycfg.get("cos_lr", True),
        "hsv_h": ycfg.get("hsv_h", 0.015),
        "hsv_s": ycfg.get("hsv_s", 0.7),
        "hsv_v": ycfg.get("hsv_v", 0.4),
        "degrees": ycfg.get("degrees", 0.0),
        "translate": ycfg.get("translate", 0.1),
        "scale": ycfg.get("scale", 0.5),
        "fliplr": ycfg.get("fliplr", 0.5),
        "mosaic": ycfg.get("mosaic", 1.0),
    }

    model.train(**train_args)

    run_dir = Path(cfg.get("project", "runs")) / cfg.get("name", "powerline_defect")
    best_weights = run_dir / "weights" / "best.pt"

    if best_weights.exists():
        best_model = YOLO(str(best_weights))
        metrics = best_model.val(**common_args)
        print(metrics)


if __name__ == "__main__":
    main()
