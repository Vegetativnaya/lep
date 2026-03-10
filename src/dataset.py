from __future__ import annotations

from pathlib import Path


def validate_yolo_detection_dataset(data_yaml_path: str) -> None:
    data_yaml = Path(data_yaml_path)
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data yaml not found: {data_yaml}")
