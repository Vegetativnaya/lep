from __future__ import annotations


def recommended_model(for_raspberry_pi: bool = True) -> str:
    return "yolov8n.pt" if for_raspberry_pi else "yolov8s.pt"
