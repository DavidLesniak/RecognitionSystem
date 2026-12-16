import os
import cv2
import numpy as np
import multiprocessing as mp

# --- KONFIGURACJA ---
YOLO_PATH = os.path.join(os.getcwd(), "model_yolo_gotowy", "v1", "weights", "best.pt")
CNN_PATH = os.path.join(os.getcwd(), "..", "modul_CNN", "model_cnn_gotowy", "v3", "znaki", "best_cnn_znaki_v3.keras")
IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    'A-1', 'A-11', 'A-11a', 'A-12a', 'A-12b', 'A-12c', 'A-14', 'A-15', 'A-16', 'A-17', 'A-18b',
    'A-2', 'A-20', 'A-21', 'A-24', 'A-29', 'A-3', 'A-30', 'A-32', 'A-4', 'A-6a', 'A-6b', 'A-6c',
    'A-6d', 'A-6e', 'A-7', 'A-8', 'B-1', 'B-18', 'B-2', 'B-20', 'B-21', 'B-22', 'B-25', 'B-26',
    'B-27', 'B-33', 'B-34', 'B-36', 'B-41', 'B-42', 'B-43', 'B-44', 'B-5', 'B-6-B-8-B-9', 'B-8',
    'B-9', 'C-10', 'C-12', 'C-13', 'C-13-C-16', 'C-13a', 'C-13a-C-16a', 'C-16', 'C-2', 'C-4',
    'C-5', 'C-6', 'C-7', 'C-9', 'D-1', 'D-14', 'D-15', 'D-18', 'D-18b', 'D-2', 'D-21', 'D-23',
    'D-23a', 'D-24', 'D-26', 'D-26b', 'D-26c', 'D-27', 'D-28', 'D-29', 'D-3', 'D-34b', 'D-40',
    'D-41', 'D-42', 'D-43', 'D-4a', 'D-4b', 'D-51', 'D-52', 'D-53', 'D-6', 'D-6b', 'D-7', 'D-8',
    'D-9', 'G-1a', 'G-3'
]


# 1. FUNKCJA: Wykrywanie i wycinanie znaków (YOLO - PyTorch)
def wytnij_znaki(sciezka_zdjecia: str, conf: float = 0.45, margines: float = 0.05) -> list:
    from ultralytics import YOLO  # Import wewnątrz funkcji izoluje PyTorch od TensorFlow

    img_bgr = cv2.imread(sciezka_zdjecia)
    if img_bgr is None:
        raise FileNotFoundError(f"Nie można wczytać pliku: {sciezka_zdjecia}")

    h, w = img_bgr.shape[:2]
    yolo_model = YOLO(YOLO_PATH)
    results = yolo_model.predict(img_bgr, imgsz=1280, conf=conf, verbose=False)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    wycinki = []
    for box in results[0].boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) * margines, (y2 - y1) * margines

        crop = img_rgb[
            max(0, int(y1 - pad_y)) : min(h, int(y2 + pad_y)),
            max(0, int(x1 - pad_x)) : min(w, int(x2 + pad_x))
        ]
        wycinki.append(crop)

    return wycinki


# Pomocnicza funkcja uruchamiana w osobnym procesie dla TensorFlow
def _cnn_proces(wycinki: list, kolejka: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf  # Importowany TYLKO w tym czystym procesie

    cnn_model = tf.keras.models.load_model(CNN_PATH, compile=False)
    wyniki = []

    for wycinek in wycinki:
        crop_resized = cv2.resize(wycinek, IMAGE_SIZE)
        img_array = np.expand_dims(crop_resized.astype("float32"), axis=0)

        predictions = cnn_model.predict(img_array, verbose=0)
        predicted_idx = int(np.argmax(predictions[0]))

        sign_name = CLASS_NAMES[predicted_idx]
        confidence = float(100 * np.max(predictions[0]))
        wyniki.append((sign_name, confidence))

    kolejka.put(wyniki)


# 2. FUNKCJA: Klasyfikacja wycinków (Keras CNN w odizolowanym procesie)
def rozpoznaj_wycinki(wycinki: list) -> list:
    if not wycinki:
        return []

    ctx = mp.get_context("spawn")  # Tworzy czysty proces bez bibliotek PyTorch
    kolejka = ctx.Queue()
    p = ctx.Process(target=_cnn_proces, args=(wycinki, kolejka))
    p.start()
    wyniki = kolejka.get()
    p.join()

    return wyniki


# --- PRZYKŁAD UŻYCIA ---
if __name__ == "__main__":
    wyciete_znaki = wytnij_znaki("testowe_zdjecia/test2.jpg")
    rozpoznane_znaki = rozpoznaj_wycinki(wyciete_znaki)

    for i, (nazwa, pewnosc) in enumerate(rozpoznane_znaki):
        print(f"Znak #{i+1}: {nazwa} ({pewnosc:.2f}% pewności)")
