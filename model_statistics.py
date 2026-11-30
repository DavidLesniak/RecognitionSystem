"""Macierz pomyłek CNN v3 na rzeczywistych wycinkach bez filtrów."""
import csv
import gzip
import tkinter as tk
from tkinter import ttk

from classifier_adapter import V3_CLASSES, load_class_names
from metric_help import HelpButton
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "docs/filter-evaluation/pelny-test/predykcje.csv.gz"


def read_matrix():
    classes = load_class_names(V3_CLASSES)
    indices = {code: index for index, code in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    with gzip.open(RESULTS, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["filter"] == "Bez filtra" and row["condition"] == "real":
                matrix[indices[row["expected"]]][indices[row["predicted"]]] += 1
    return classes, matrix


def build_statistics(parent):
    codes, matrix = read_matrix()
    total = sum(map(sum, matrix))
    correct = sum(row[i] for i, row in enumerate(matrix))
    ttk.Label(parent, text="Klasyfikacja CNN v3 na wycinkach znaków", font=("Segoe UI", 16, "bold")).pack(anchor="w")
    summary = tk.Frame(parent, bg="#080f1b")
    summary.pack(anchor="w", pady=8)
    ttk.Label(summary, text=f"PTSD · bez filtrów    |    {correct} / {total} poprawnych    |    Trafność {correct / total:.2%}").pack(side="left")
    HelpButton(summary, "Trafność", background="#080f1b").pack(side="left", padx=(6, 0))
    axes = tk.Frame(parent, bg="#080f1b")
    axes.pack(anchor="w")
    ttk.Label(axes, text="Wiersze: rzeczywisty znak     •     Kolumny: klasa wskazana przez CNN").pack(side="left")
    HelpButton(axes, "Macierz pomyłek", background="#080f1b").pack(side="left", padx=(6, 0))
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True, pady=8)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    canvas = tk.Canvas(frame, background="#101c2b", highlightthickness=0)
    canvas.grid(row=0, column=0, sticky="nsew")
    for orient, axis, row, col in [("horizontal", "x", 1, 0), ("vertical", "y", 0, 1)]:
        bar = ttk.Scrollbar(frame, orient=orient, style=f"History.{orient.title()}.TScrollbar",
                            command=getattr(canvas, axis + "view"))
        bar.grid(row=row, column=col, sticky="ew" if row else "ns")
        canvas.configure(**{axis + "scrollcommand": bar.set})
    cell_w, cell_h = 48, 27
    for i, code in enumerate(codes, 1):
        canvas.create_text(i * cell_w + cell_w / 2, cell_h / 2, text=code, fill="#c9dae9")
        canvas.create_text(cell_w / 2, i * cell_h + cell_h / 2, text=code, fill="#c9dae9")
    for row, values in enumerate(matrix, 1):
        for col, count in enumerate(values, 1):
            if count:
                x, y = col * cell_w, row * cell_h
                canvas.create_rectangle(x, y, x + cell_w - 1, y + cell_h - 1, outline="",
                                        fill="#235b60" if row == col else "#814c32")
                canvas.create_text(x + cell_w / 2, y + cell_h / 2, text=str(count), fill="white")
    canvas.configure(scrollregion=(0, 0, (len(codes) + 1) * cell_w, (len(codes) + 1) * cell_h))
    errors = sorted(((count, codes[i], codes[j]) for i, row in enumerate(matrix)
                     for j, count in enumerate(row) if i != j and count), reverse=True)
    ttk.Label(parent, text="Najczęstsze pomyłki   " + "     ·     ".join(
        f"{actual} → {predicted} ({count})" for count, actual, predicted in errors[:4])).pack(anchor="w")
