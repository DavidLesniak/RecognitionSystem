import json
import time
from pathlib import Path
from typing import Tuple

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DATA_DIR = Path("PTSD_znaki_v7")          # train, val, test
OUTPUT_DIR = Path("results_models")

IMG_SIZE = (160, 160)
BATCH_SIZE = 256
SEED = 42

EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 15
LR_STAGE1 = 1e-3
LR_STAGE2 = 2e-5
FINE_TUNE_RATIO = 0.75

MODELS_TO_TRAIN = ["MobileNetV2", "ConvNeXtTiny", "ResNet50V2"]


def load_datasets(data_dir: Path):
    train_ds = keras.utils.image_dataset_from_directory(
        data_dir / "train",
        labels="inferred",
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )
    class_names = list(train_ds.class_names)

    val_ds = keras.utils.image_dataset_from_directory(
        data_dir / "val",
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_ds = keras.utils.image_dataset_from_directory(
        data_dir / "test",
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
        class_names,
    )


def get_backbone_and_rescaling(model_name: str, input_shape: Tuple[int, int, int]):
    if model_name == "MobileNetV2":
        backbone = keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        rescale = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)
    elif model_name == "ResNet50V2":
        backbone = keras.applications.ResNet50V2(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        rescale = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)
    elif model_name == "ConvNeXtTiny":
        backbone = keras.applications.ConvNeXtTiny(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        rescale = layers.Rescaling(scale=1.0, offset=0.0)
    else:
        raise ValueError(f"Nieznany model: {model_name}")

    return backbone, rescale


def build_model(model_name: str, num_classes: int):
    input_shape = (*IMG_SIZE, 3)
    backbone, rescale = get_backbone_and_rescaling(model_name, input_shape)
    backbone.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = rescale(inputs)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name=model_name), backbone


def unfreeze_top_layers(backbone: keras.Model, ratio: float = 0.75) -> None:
    backbone.trainable = True
    cutoff = int(len(backbone.layers) * ratio)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = (i >= cutoff) and not isinstance(layer, layers.BatchNormalization)


def merge_histories(h1: dict, h2: dict) -> dict:
    keys = set(h1) | set(h2)
    return {k: list(h1.get(k, [])) + list(h2.get(k, [])) for k in keys}


def save_training_plot(hist: dict, stage1_epochs: int, out_path: Path, name: str) -> None:
    epochs = range(1, len(hist.get("loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, hist.get("accuracy", []), label="train")
    ax1.plot(epochs, hist.get("val_accuracy", []), label="val")
    ax1.axvline(stage1_epochs, color="gray", linestyle="--", label="fine-tune")
    ax1.set_title(f"{name} - Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, hist.get("loss", []), label="train")
    ax2.plot(epochs, hist.get("val_loss", []), label="val")
    ax2.axvline(stage1_epochs, color="gray", linestyle="--", label="fine-tune")
    ax2.set_title(f"{name} - Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], out_path: Path, name: str) -> None:
    size = max(6, min(18, len(class_names) * 0.4))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("Pred")
    ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_per_class_f1_plot(report_dict: dict, class_names: list[str], out_path: Path, name: str) -> None:
    scores = [report_dict.get(c, {}).get("f1-score", 0.0) for c in class_names]
    fig, ax = plt.subplots(figsize=(9, max(4, min(16, len(class_names) * 0.3))))
    ax.barh(class_names, scores)
    ax.set_xlim(0, 1.0)
    ax.set_title(f"{name} - F1 per class")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def measure_latency_ms(model: keras.Model, runs: int = 50) -> float:
    dummy = tf.zeros((1, *IMG_SIZE, 3), dtype=tf.float32)
    for _ in range(10):
        _ = model(dummy, training=False)

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy, training=False)
    return ((time.perf_counter() - t0) / runs) * 1000.0


def train_and_evaluate(model_name: str, train_ds, val_ds, test_ds, class_names) -> dict:
    out_dir = OUTPUT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.keras"

    model, backbone = build_model(model_name, len(class_names))
    t0 = time.perf_counter()

    # Etap 1: zamrożony backbone
    model.compile(
        optimizer=keras.optimizers.Adam(LR_STAGE1),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE1,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True),
        ],
        verbose=1,
    )
    pd.DataFrame(h1.history).to_csv(out_dir / "history_stage1.csv", index=False)

    # Etap 2: fine-tuning
    unfreeze_top_layers(backbone, FINE_TUNE_RATIO)
    model.compile(
        optimizer=keras.optimizers.Adam(LR_STAGE2),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE2,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
            keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True),
        ],
        verbose=1,
    )
    train_time_s = time.perf_counter() - t0
    pd.DataFrame(h2.history).to_csv(out_dir / "history_stage2.csv", index=False)

    combined = merge_histories(h1.history, h2.history)
    (out_dir / "history_combined.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    save_training_plot(combined, len(h1.history.get("loss", [])), out_dir / "training_curves.png", model_name)

    # Ewaluacja najlepszego checkpointu
    best_model = keras.models.load_model(best_path)
    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = best_model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    save_confusion_matrix_plot(cm, class_names, out_dir / "confusion_matrix.png", model_name)

    report_txt = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    save_per_class_f1_plot(report_dict, class_names, out_dir / "per_class_f1.png", model_name)

    metrics = {
        "model": model_name,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "test_macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "best_val_accuracy": float(max(combined.get("val_accuracy", [0.0]))),
        "latency_batch1_ms": float(measure_latency_ms(best_model)),
        "params_total": int(best_model.count_params()),
        "train_time_sec": float(train_time_s),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def save_comparison_plot(df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.2))
    ax1.bar(df["model"], df["test_accuracy"])
    ax1.set_title("Test Accuracy")
    ax1.set_ylim(0, 1.0)

    ax2.bar(df["model"], df["test_macro_f1"])
    ax2.set_title("Test Macro F1")
    ax2.set_ylim(0, 1.0)

    ax3.bar(df["model"], df["latency_batch1_ms"])
    ax3.set_title("Latency batch=1 (ms)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, class_names = load_datasets(DATA_DIR)
    (OUTPUT_DIR / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = [
        train_and_evaluate(name, train_ds, val_ds, test_ds, class_names)
        for name in MODELS_TO_TRAIN
    ]
    summary = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    summary.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)
    save_comparison_plot(summary, OUTPUT_DIR / "comparison_models.png")

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()