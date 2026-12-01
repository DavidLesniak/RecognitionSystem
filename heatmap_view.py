"""Prezentacja wartości Grad-CAM zwróconych przez moduł weryfikacji CNN."""

import cv2
import numpy as np


def heat_colors(heat, size):
    """Odwzoruj stałą skalę 0–1 na kolory przy docelowej szerokości i wysokości."""
    resized = cv2.resize(heat, size, interpolation=cv2.INTER_LINEAR)
    levels = np.rint(np.clip(resized, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO)


def overlay_heat(image, heat):
    colors = heat_colors(heat, (image.shape[1], image.shape[0]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    context = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(context, 0.35, colors, 0.65, 0)
