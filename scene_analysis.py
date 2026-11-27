"""Detekcja na pełnej scenie i klasyfikacja wycinków w skali oryginału."""
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / "modul_YOLO/model_yolo_gotowy/v1/weights/best.pt"


@dataclass
class DetectedSign:
    box: tuple
    confidence: float
    prediction: object
    assessment: object


def crop_bounds(coords, width, height):
    if not all(isfinite(value) for value in coords):
        return None
    left, top, right, bottom = coords
    left, top = max(0, floor(left)), max(0, floor(top))
    right, bottom = min(width, ceil(right)), min(height, ceil(bottom))
    if right > left and bottom > top:
        return left, top, right, bottom
    return None


class SceneAnalyzer:
    def __init__(self):
        self.detector = None

    def analyze(self, scene, classify):
        if self.detector is None:
            from ultralytics import YOLO
            self.detector = YOLO(str(WEIGHTS))
        result, = self.detector.predict(scene, imgsz=1280, verbose=False)
        height, width = scene.shape[:2]
        signs = []
        for coords, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            box = crop_bounds(coords, width, height)
            if box is None:
                continue
            left, top, right, bottom = box
            prediction, assessment = classify(scene[top:bottom, left:right].copy())
            signs.append(DetectedSign(box, confidence, prediction, assessment))
        return sorted(signs, key=lambda sign: sign.box[:2])
