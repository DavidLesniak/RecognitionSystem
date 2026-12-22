"""Ocena prawdopodobieństw CNN według progów v7."""

import numpy as np

from modul_weryfikacji.v7.reguly_weryfikacji_v7 import verify_prediction


def evaluate_prediction(probabilities):
    probabilities = np.asarray(probabilities)
    if (probabilities.ndim != 1 or probabilities.size < 2
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Oczekiwano wektora prawdopodobieństw softmax.")
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    margin = confidence - float(np.sort(probabilities)[-2])
    positive = probabilities[probabilities > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    return {
        "class_index": index,
        "confidence": confidence,
        "margin": margin,
        "entropy": entropy,
        "decision": verify_prediction(confidence, margin, entropy),
    }
