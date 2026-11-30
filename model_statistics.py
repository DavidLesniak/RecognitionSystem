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
    class_metrics = []
    for i, row in enumerate(matrix):
        predicted = sum(other_row[i] for other_row in matrix)
        precision = row[i] / predicted if predicted else 0
        recall = row[i] / sum(row) if sum(row) else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        class_metrics.append((precision, recall, f1))
    macro = [sum(column) / len(codes) for column in zip(*class_metrics)]
    metrics = zip(
        ("Trafność", "Precyzja", "Czułość", "F1"),
        [correct / total if total else 0, *macro],
    )

    background = parent.cget("bg")
    panel_color = "#172331"
    accent = "#65b5ff"
    text_color = "#e8f0f7"
    dim_color = "#a8b7c5"

    title = tk.Frame(parent, bg=background)
    title.pack(fill="x")
    tk.Label(title, text="Statystyki modelu", bg=background, fg=text_color,
             font=("Segoe UI", 16, "bold")).pack(side="left")
    tk.Label(title, text=f"CNN v3  ·  PTSD  ·  {total} wycinków bez filtrów", bg=background,
             fg=dim_color, font=("Segoe UI", 10)).pack(side="right")
    metric_panel = tk.Frame(parent, bg=panel_color, padx=14, pady=12)
    metric_panel.pack(fill="x", pady=(10, 8))
    for column, (name, value) in enumerate(metrics):
        metric_panel.columnconfigure(column, weight=1, uniform="metric")
        cell = tk.Frame(metric_panel, bg=panel_color)
        cell.grid(row=0, column=column, sticky="ew")
        heading = tk.Frame(cell, bg=panel_color)
        heading.pack()
        tk.Label(heading, text=name, bg=panel_color, fg=dim_color,
                 font=("Segoe UI", 10)).pack(side="left")
        HelpButton(heading, name, background=panel_color).pack(side="left", padx=(3, 0))
        tk.Label(cell, text=f"{value:.1%}".replace(".", ","), bg=panel_color,
                 fg=accent, font=("Segoe UI", 19, "bold")).pack(pady=(2, 0))
    average = tk.Frame(metric_panel, bg=panel_color)
    average.grid(row=1, column=0, columnspan=4, pady=(8, 0))
    tk.Label(average, text="Precyzja, czułość i F1: średnia makro", bg=panel_color,
             fg=dim_color, font=("Segoe UI", 9)).pack(side="left")
    HelpButton(average, "Średnia makro", background=panel_color).pack(side="left", padx=(3, 0))

    matrix_panel = tk.Frame(parent, bg=panel_color, padx=12, pady=10)
    matrix_panel.pack(fill="both", expand=True)
    axes = tk.Frame(matrix_panel, bg=panel_color)
    axes.pack(fill="x", pady=(0, 7))
    tk.Label(axes, text="Macierz pomyłek", bg=panel_color, fg=text_color,
             font=("Segoe UI", 11, "bold")).pack(side="left")
    HelpButton(axes, "Macierz pomyłek", background=panel_color).pack(side="left", padx=(4, 0))
    tk.Label(axes, text="Wiersze: znak rzeczywisty  ·  Kolumny: wskazanie CNN",
             bg=panel_color, fg=dim_color, font=("Segoe UI", 9)).pack(side="right")
    frame = tk.Frame(matrix_panel, bg=panel_color)
    frame.pack(fill="both", expand=True)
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
    counts = tk.Frame(parent, bg=background)
    counts.pack(fill="x", pady=(7, 0))
    tk.Label(counts, text=f"Poprawne: {correct} / {total}", bg=background, fg=text_color,
             font=("Segoe UI", 9, "bold")).pack(side="left")
    tk.Label(counts, text="Najczęstsze pomyłki: " + "  ·  ".join(
        f"{actual} → {predicted} ({count})" for count, actual, predicted in errors[:4]),
        bg=background, fg=dim_color, font=("Segoe UI", 9)).pack(side="right")
