import csv
from pathlib import Path

import numpy as np
import tensorflow as tf


project_path = Path(__file__).resolve().parent
root_path = project_path.parent.parent
train_path = root_path / "modul_CNN" / "model_cnn_gotowy" / "v7" / "PTSD_znaki_v7 ZIP" / "PTSD_znaki_v7" / "train"
val_path = root_path / "modul_CNN" / "model_cnn_gotowy" / "v7" / "PTSD_znaki_v7 ZIP" / "PTSD_znaki_v7" / "val"
model_path = root_path / "modul_CNN" / "model_cnn_gotowy" / "v7" / "CNN_7 ZIP" / "CNN_v7.keras"
output_path = project_path / "wyniki_walidacji_v7.csv"

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    val_path,
    seed=13,
    image_size=(160, 160),
    batch_size=32,
)
class_names = validation_dataset.class_names

model = tf.keras.models.load_model(model_path, compile=False)
if len(class_names) != model.output_shape[-1]:
    raise ValueError("Liczba klas w folderze val nie zgadza się z modelem.")

results = []
correct_count = 0

for images, labels in validation_dataset:
    # Model sam skaluje piksele przez warstwę Rescaling.
    predictions = model(images, training=False).numpy()

    for probabilities, true_index in zip(predictions, labels.numpy()):
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
        sorted_probabilities = np.sort(probabilities)
        margin = confidence - float(sorted_probabilities[-2])
        positive = probabilities[probabilities > 0]
        entropy = float(-np.sum(positive * np.log(positive)))

        correct = int(true_index == predicted_index)
        correct_count += correct
        results.append([
            class_names[true_index],
            class_names[predicted_index],
            correct,
            confidence,
            margin,
            entropy,
        ])

    print(f"Przeanalizowano zdjęć: {len(results)}", end="\r", flush=True)

if not results:
    raise ValueError("Zbiór walidacyjny jest pusty.")

with output_path.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file, delimiter=";")
    writer.writerow([
        "prawdziwa_klasa",
        "przewidziana_klasa",
        "poprawna",
        "confidence",
        "margin",
        "entropy",
    ])
    writer.writerows(results)

total = len(results)
print("\n\n--- ANALIZA WALIDACYJNA V7 ---")
print(f"Zdjęcia: {total}")
print(f"Zgodne z etykietami: {correct_count}")
print(f"Niezgodne z etykietami: {total - correct_count}")
print(f"Zgodność z etykietami: {100 * correct_count / total:.2f}%")
print(f"Wyniki zapisano do: {output_path}")
