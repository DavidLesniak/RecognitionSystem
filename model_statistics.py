"""Macierz pomyłek CNN v7 ze zbioru testowego."""
import tkinter as tk

from classifier_adapter import V7_CLASSES, load_class_names
from confusion_view import build_confusion_view
from metric_help import HelpButton
from ui_background import GradientCanvas
from ui_icons import icon


RESULTS = V7_CLASSES.with_name("confusion_matrix_cnn_znaki_v7.txt")


def _read_predictions():
    classes = load_class_names(V7_CLASSES)
    lines = RESULTS.read_text(encoding="utf-8-sig").splitlines()
    header = next(line.split() for line in lines if line.startswith("KLASA"))
    if header[1:-1] != list(classes):
        raise ValueError("Kolejność klas macierzy v7 jest niezgodna z modelem.")
    rows = {parts[0]: parts[1:] for line in lines
            if (parts := line.split()) and parts[0] in classes}
    matrix = []
    for code in classes:
        values = rows[code]
        if len(values) != len(classes) + 1:
            raise ValueError("Nieprawidłowy wiersz macierzy v7.")
        matrix.append([int(value) for value in values[:-1]])
    return classes, matrix


def read_statistics():
    classes, matrix = _read_predictions()
    # Macierz v7 nie zawiera ścieżek zdjęć ani pewności predykcji.
    return classes, matrix, {}


def read_matrix():
    return _read_predictions()

def build_statistics(parent):
    codes, matrix, examples = read_statistics()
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
    metrics = (
        ("Trafność", correct / total if total else 0, "accuracy", "#78c2ff"),
        ("Precyzja", macro[0], "precision", "#64ddce"),
        ("Czułość", macro[1], "recall", "#9aaeff"),
        ("F1", macro[2], "f1", "#f0bf79"),
    )

    header = GradientCanvas(parent, colors=("#325b7b", "#244957", "#253d56", "#20334c",
                                            "#233e55", "#1a3441", "#1e3046", "#1b2c40"))
    header.pack(fill="x", padx=14, pady=(12, 8))
    title = header.create_text(16, 10, text="Skuteczność rozpoznawania",
                               anchor="nw", fill="#f3f8ff", font=("Segoe UI", 18, "bold"))
    subtitle_y = header.bbox(title)[3] + 2
    subtitle = header.create_text(17, subtitle_y, text=f"CNN v7   ·   Zbiór testowy PTSD   ·   "
                                  f"{len(codes)} klas", anchor="nw",
                                  fill="#c6d9e7", font=("Segoe UI", 10))
    cards_top = header.bbox(subtitle)[3] + 10
    for column, (name, value, glyph, color) in enumerate(metrics):
        header.columnconfigure(column, weight=1, uniform="metric")
        cell = tk.Frame(header, bg="#192b3d", padx=10, pady=6,
                        highlightthickness=1, highlightbackground="#395069")
        cell.grid(row=0, column=column, sticky="nsew", pady=(cards_top, 8),
                  padx=(14 if column == 0 else 4, 14 if column == len(metrics) - 1 else 4))
        cell.columnconfigure(1, weight=1)
        tk.Label(cell, image=icon(parent, glyph, 28, color), bg=cell["bg"]).grid(
            row=0, column=0, rowspan=2, padx=(0, 8))
        tk.Label(cell, text=name, font=("Segoe UI", 10), bg=cell["bg"],
                 fg="#c1d0df").grid(row=0, column=1, sticky="w")
        tk.Label(cell, text=f"{value:.1%}".replace(".", ","), font=("Segoe UI", 18, "bold"),
                 bg=cell["bg"], fg="#f0f6ff").grid(row=1, column=1, sticky="w")
        HelpButton(cell, name, background=cell["bg"]).grid(row=0, column=2, sticky="ne")

    note = header.create_text(0, subtitle_y, text="Precyzja, czułość i F1 to średnie makro.",
                              anchor="ne", fill="#c6d9e7", font=("Segoe UI", 9))
    note_bounds = header.bbox(note)
    note_width = note_bounds[2] - note_bounds[0]
    macro_help = HelpButton(header, "Średnia makro", background="#20334c")
    macro_help.place(relx=1, x=-14, y=subtitle_y, anchor="ne")

    def fit_note(event):
        x = event.width - macro_help.winfo_reqwidth() - 19
        header.coords(note, x, subtitle_y)
        # Na wąskim ekranie wyjaśnienie nadal otwiera się pod znakiem zapytania.
        overlaps = x - note_width < header.bbox(subtitle)[2] + 8
        header.itemconfigure(note, state="hidden" if overlaps else "normal")

    header.bind("<Configure>", fit_note, add="+")

    view = build_confusion_view(parent, codes, matrix, examples)
    view.pack_configure(padx=14, pady=(0, 12))
