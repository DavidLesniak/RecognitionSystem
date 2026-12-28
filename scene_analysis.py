"""Detekcja na pełnej scenie i klasyfikacja wycinków w skali oryginału."""
from dataclasses import dataclass
from math import ceil, floor, isfinite, pi
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "modul_YOLO/model_yolo_gotowy"
WEIGHTS = MODELS / "v3/weights/best.pt"
BACKUP_WEIGHTS = MODELS / "v1/weights/best.pt"
FALLBACK_CANVAS = (1103, 897)
FALLBACK_CONTENT_HEIGHT = 0.63
SECONDARY_FALLBACK_CONTENT_HEIGHT = 0.50
SMALL_DETECTION_SIZE = 64


@dataclass
class DetectedSign:
    box: tuple
    confidence: float | None
    prediction: object
    assessment: object
    source: str = "yolo"
    detector_version: str | None = "v3"


def crop_bounds(coords, width, height):
    if not all(isfinite(value) for value in coords):
        return None
    left, top, right, bottom = coords
    left, top = max(0, floor(left)), max(0, floor(top))
    right, bottom = min(width, ceil(right)), min(height, ceil(bottom))
    if right > left and bottom > top:
        return left, top, right, bottom
    return None


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_first = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_second = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union else 0


def prepare_fallback_scene(scene, content_height=FALLBACK_CONTENT_HEIGHT):
    """Zmniejsz zdjęcie na białym płótnie; zwróć skalę i przesunięcie."""
    height, width = scene.shape[:2]
    canvas_width, canvas_height = FALLBACK_CANVAS
    scale = min(
        content_height * canvas_height / height,
        0.9 * canvas_width / width,
        1.0,
    )
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(scene, (resized_width, resized_height),
                         interpolation=interpolation)
    canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    left = (canvas_width - resized_width) // 2
    top = (canvas_height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas, scale, left, top


def looks_like_sign_closeup(scene):
    """Sprawdź, czy dominujący kształt przypomina tarczę znaku oglądaną z bliska."""
    if (getattr(scene, "ndim", None) != 3 or scene.shape[2] != 3
            or min(scene.shape[:2]) < 16):
        return False

    height, width = scene.shape[:2]
    if max(height, width) / min(height, width) > 4:
        return False
    scale = min(1.0, 640 / max(height, width))
    if scale < 1.0:
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        image = cv2.resize(scene, (resized_width, resized_height),
                           interpolation=cv2.INTER_AREA)
    else:
        image = scene
    height, width = image.shape[:2]
    image_area = height * width
    # Edycja gamma może mocno przyciemnić podgląd, mimo że barwa i geometria
    # tarczy nadal są czytelne. Rozjaśniamy tylko kopię używaną przez tę
    # heurystykę; klasyfikator nadal dostaje niezmieniony obraz użytkownika.
    value_p90 = float(np.percentile(np.max(image, axis=2), 90))
    dark_input = 0 < value_p90 < 150
    if dark_input:
        image = cv2.convertScaleAbs(
            image, alpha=min(4.0, 220.0 / value_p90))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red = (cv2.inRange(hsv, (0, 100, 70), (12, 255, 255))
           | cv2.inRange(hsv, (165, 100, 70), (179, 255, 255)))
    blue = cv2.inRange(hsv, (95, 100, 50), (130, 255, 255))
    yellow = cv2.inRange(hsv, (15, 100, 100), (38, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 130), (179, 70, 255))
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 60))
    strong_colours = red | blue | yellow
    candidates = (
        (red, white | dark | blue | yellow, 1.8, 0.55, False),
        (blue, white | dark | red | yellow, 1.8, 0.55, False),
        (yellow, white | dark | red | blue, 1.8, 0.55, False),
        # Prostokątne tablice mogą mieć jasne tło z ciemnym lub kolorowym symbolem.
        (white, dark | strong_colours, 3.5, 0.35, True),
    )
    kernel_size = max(3, int(min(height, width) * 0.01) // 2 * 2 + 1)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_kernel_size = max(
        3, round(min(height, width) * 0.027) // 2 * 2 + 1)
    clean_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (clean_kernel_size, clean_kernel_size))

    for mask, contrast_mask, max_aspect, min_circularity, light_board in candidates:
        # Na małym wycinku filtr 3 px może usunąć obwódkę lub symbol.
        if min(height, width) >= 64:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN,
                clean_kernel if dark_input or light_board else open_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 0.12 * image_area:
                continue
            left, top, box_width, box_height = cv2.boundingRect(contour)
            if box_width < 0.45 * width or box_height < 0.45 * height:
                continue
            edge_tolerance = max(1, round(0.01 * min(width, height)))
            if (left <= edge_tolerance and top <= edge_tolerance
                    and left + box_width >= width - edge_tolerance
                    and top + box_height >= height - edge_tolerance):
                continue
            centre_x = (left + box_width / 2) / width
            centre_y = (top + box_height / 2) / height
            if abs(centre_x - 0.5) > 0.18 or abs(centre_y - 0.5) > 0.18:
                continue
            aspect = box_width / box_height
            if not 0.4 <= aspect <= max_aspect:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            perimeter = cv2.arcLength(contour, True)
            if hull_area <= 0 or perimeter <= 0:
                continue
            solidity = area / hull_area
            circularity = 4 * pi * area / perimeter ** 2
            vertices = len(cv2.approxPolyDP(contour, 0.02 * perimeter, True))
            if (solidity < 0.88 or circularity < min_circularity
                    or not 3 <= vertices <= 12):
                continue

            interior = np.zeros_like(mask)
            cv2.drawContours(interior, [contour], -1, 255, thickness=-1)
            detail_kernel_size = max(
                3, int(min(box_width, box_height) * 0.03) // 2 * 2 + 1)
            detail_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (detail_kernel_size, detail_kernel_size))
            interior = cv2.erode(interior, detail_kernel)
            interior_area = cv2.countNonZero(interior)
            if (interior_area > 0 and cv2.countNonZero(
                    cv2.bitwise_and(contrast_mask, interior))
                    >= 0.01 * interior_area):
                return True
    return False


def load_detector(weights):
    if not weights.is_file():
        raise FileNotFoundError(f"Brak wag YOLO {weights.parents[1].name}. Rozpakuj ponownie całe archiwum.")
    from ultralytics import YOLO
    return YOLO(str(weights))


def predict_boxes(detector, image):
    result, = detector.predict(image, imgsz=960, conf=0.25, device="cpu", verbose=False)
    return zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())


def detect_with_padding(detector, scene):
    """Zachowaj ramki z wcześniejszych skal. IoU licz przed zaokrągleniem."""
    height, width = scene.shape[:2]
    detections = [(coords, score) for coords, score in predict_boxes(detector, scene)
                  if crop_bounds(coords, width, height) is not None]
    for fraction in (FALLBACK_CONTENT_HEIGHT, SECONDARY_FALLBACK_CONTENT_HEIGHT):
        if any(max(r - x, b - y) >= SMALL_DETECTION_SIZE for (x, y, r, b), _ in detections):
            break
        canvas, scale, dx, dy = prepare_fallback_scene(scene, fraction)
        for (x, y, r, b), score in predict_boxes(detector, canvas):
            mapped = ((x - dx) / scale, (y - dy) / scale, (r - dx) / scale, (b - dy) / scale)
            if (crop_bounds(mapped, width, height) is not None
                    and not any(box_iou(mapped, other) > 0.5 for other, _ in detections)):
                detections.append((mapped, score))
    return sorted((crop_bounds(coords, width, height), score) for coords, score in detections)


def verified_backup(scene, boxes, classify):
    """Wariant empty: tylko po pustym v3, w kolejności pewności v1."""
    height, width = scene.shape[:2]
    selected = []
    for box, score in sorted(boxes, key=lambda item: -item[1]):
        if any(box_iou(box, sign.box) >= 0.30 for sign in selected):
            continue
        x, y, r, b = box
        prediction, assessment = classify(scene[y:b, x:r].copy())
        if assessment["decision"] != "ACCEPT":
            continue
        dx = max(1, round(0.08 * (r - x)))
        dy = max(1, round(0.08 * (b - y)))
        wide = scene[max(0, y-dy):min(height, b+dy), max(0, x-dx):min(width, r+dx)]
        second, check = classify(wide.copy())
        if check["decision"] == "ACCEPT" and second.class_name == prediction.class_name:
            selected.append(DetectedSign(box, score, prediction, assessment, detector_version="v1"))
    return selected


class SceneAnalyzer:
    def __init__(self):
        self.detector = None
        self.backup_detector = None

    def analyze(self, scene, classify):
        if self.detector is None:
            self.detector = load_detector(WEIGHTS)
        primary = detect_with_padding(self.detector, scene)
        if primary:
            signs = []
            for box, score in primary:
                x, y, r, b = box
                prediction, assessment = classify(scene[y:b, x:r].copy())
                signs.append(DetectedSign(box, score, prediction, assessment))
            return signs

        if self.backup_detector is None:
            self.backup_detector = load_detector(BACKUP_WEIGHTS)
        signs = verified_backup(scene, detect_with_padding(self.backup_detector, scene), classify)
        if not signs and looks_like_sign_closeup(scene):
            height, width = scene.shape[:2]
            prediction, assessment = classify(scene.copy())
            signs.append(DetectedSign((0, 0, width, height), None, prediction, assessment,
                                      source="closeup", detector_version=None))
        return signs
