"""Czytelna prezentacja macierzy pomyłek modelu CNN v3."""

import csv
import tkinter as tk
from tkinter import ttk

from classifier_adapter import V3_CLASSES, load_sign_labels
from history_view import install_history_styles
from metric_help import HelpButton


PANEL = "#172331"
SURFACE = "#101c2b"
TEXT = "#edf5fc"
DIM = "#9fb1c1"
ACCENT = "#65b5ff"
AMBER = "#d79a5b"


def _mode_button(parent, text, command, name):
    return ttk.Button(parent, name=name, text=text, command=command,
                      style="Nav.TButton", cursor="hand2", takefocus=True)


def build_confusion_view(parent, codes, matrix):
    """Spakuj do *parent* widok podsumowania i pełnej macierzy pomyłek."""
    codes = tuple(str(code) for code in codes)
    values = tuple(tuple(int(value) for value in row) for row in matrix)
    if len(values) != len(codes) or any(len(row) != len(codes) for row in values):
        raise ValueError("Macierz pomyłek musi być kwadratowa i zgodna z listą klas.")
    if any(value < 0 for row in values for value in row):
        raise ValueError("Macierz pomyłek nie może zawierać liczb ujemnych.")

    try:
        labels = load_sign_labels(V3_CLASSES.with_name("etykiety_znaki.csv"))
    except (OSError, ValueError, csv.Error):
        labels = {}
    total = sum(sum(row) for row in values)
    correct = sum(values[index][index] for index in range(len(codes)))
    errors = sorted(
        ((count, codes[row], codes[col])
         for row in range(len(codes)) for col in range(len(codes))
         if row != col and (count := values[row][col]) > 0),
        key=lambda item: (-item[0], item[1], item[2]),
    )

    view = tk.Frame(parent, name="confusion_view", bg=PANEL, padx=14, pady=12)
    view.pack(fill="both", expand=True)

    header = tk.Frame(view, bg=PANEL)
    header.pack(fill="x")
    heading = tk.Frame(header, bg=PANEL)
    heading.pack(side="left")
    tk.Label(heading, text="Które znaki myli model?", bg=PANEL, fg=TEXT,
             font=("Segoe UI", 14, "bold")).pack(side="left")
    HelpButton(heading, "Macierz pomyłek", background=PANEL).pack(side="left", padx=(5, 0))

    summary = tk.Frame(header, bg=PANEL)
    summary.pack(side="right")
    tk.Label(summary, text=f"Poprawne: {correct:,} / {total:,}".replace(",", " "),
             bg=PANEL, fg=DIM, font=("Segoe UI", 10)).pack(side="left", padx=(0, 12))
    tk.Label(summary, text=f"Błędne: {total - correct:,}".replace(",", " "),
             bg="#3b3028", fg="#ffca86", padx=8, pady=3,
             font=("Segoe UI", 10, "bold")).pack(side="left")

    mode_bar = tk.Frame(view, name="confusion_mode_bar", bg=PANEL)
    mode_bar.pack(fill="x", pady=(8, 9))
    caption = tk.Label(mode_bar, bg=PANEL, fg=DIM, font=("Segoe UI", 9))
    caption.pack(side="right")
    content = tk.Frame(view, name="confusion_content", bg=SURFACE)
    content.pack(fill="both", expand=True)

    buttons = {}
    matrix_frame = None

    def show_mode(mode):
        nonlocal matrix_frame
        for child in content.winfo_children():
            child.pack_forget()
        if mode == "matrix" and matrix_frame is None:
            matrix_frame = _build_full_matrix(content, codes, values)
        target = list_panel if mode == "summary" else matrix_frame
        target.pack(fill="both", expand=True)
        caption.configure(text=(f"Pary pomyłek: {min(6, len(errors))} z {len(errors)}" if mode == "summary"
                                else "Wiersze: znak rzeczywisty   ·   Kolumny: wskazanie CNN"))
        for key, button in buttons.items():
            button.configure(style="Selected.Nav.TButton" if key == mode else "Nav.TButton")

    buttons["summary"] = _mode_button(
        mode_bar, "Najczęstsze pomyłki", lambda: show_mode("summary"),
        "confusion_summary_mode")
    buttons["summary"].pack(side="left")
    buttons["matrix"] = _mode_button(
        mode_bar, "Pełna macierz", lambda: show_mode("matrix"),
        "confusion_matrix_mode")
    buttons["matrix"].pack(side="left", padx=(6, 0))

    list_panel = tk.Frame(content, name="confusion_list", bg=SURFACE)
    list_panel.columnconfigure(0, weight=1)
    list_panel.rowconfigure(0, weight=1)
    list_canvas = tk.Canvas(list_panel, name="confusion_list_canvas", bg=SURFACE,
                            highlightthickness=0)
    list_canvas.grid(row=0, column=0, sticky="nsew")
    install_history_styles(view.winfo_toplevel())
    list_scroll = ttk.Scrollbar(list_panel, orient="vertical", command=list_canvas.yview,
                                style="History.Vertical.TScrollbar")
    list_scroll.grid(row=0, column=1, sticky="ns")
    def update_list_scroll(first, last):
        list_scroll.set(first, last)
        if float(first) <= 0.0 and float(last) >= 1.0:
            list_scroll.grid_remove()
        else:
            list_scroll.grid()

    list_canvas.configure(yscrollcommand=update_list_scroll)
    top_frame = tk.Frame(list_canvas, name="confusion_rows", bg=SURFACE, padx=10, pady=4)
    list_window = list_canvas.create_window(0, 0, window=top_frame, anchor="nw")
    top_frame.bind("<Configure>",
                   lambda event: list_canvas.configure(scrollregion=list_canvas.bbox("all")))
    list_canvas.bind("<Configure>",
                     lambda event: list_canvas.itemconfigure(list_window, width=event.width))
    top_frame.columnconfigure(1, weight=1, uniform="sign")
    top_frame.columnconfigure(3, weight=1, uniform="sign")
    tk.Label(top_frame, text="LICZBA", bg=SURFACE, fg=DIM,
             font=("Segoe UI", 8, "bold")).grid(row=0, column=0, padx=(0, 12), sticky="w")
    tk.Label(top_frame, text="RZECZYWISTY ZNAK", bg=SURFACE, fg=DIM,
             font=("Segoe UI", 8, "bold")).grid(row=0, column=1, sticky="w")
    tk.Label(top_frame, text="WSKAZANIE CNN", bg=SURFACE, fg=DIM,
             font=("Segoe UI", 8, "bold")).grid(row=0, column=3, sticky="w")

    if not errors:
        tk.Label(top_frame, text="Brak pomyłek w tym zestawie.", bg=SURFACE, fg=ACCENT,
                 font=("Segoe UI", 12, "bold")).grid(row=1, column=0, columnspan=4,
                                                       sticky="w", pady=24)
    for rank, (count, actual, predicted) in enumerate(errors[:6], start=1):
        row = tk.Frame(top_frame, name=f"confusion_{rank}", bg="#182a3b", padx=8, pady=3)
        row.grid(row=rank, column=0, columnspan=4, sticky="ew", pady=(3, 0))
        row.columnconfigure(1, weight=1, uniform="sign")
        row.columnconfigure(3, weight=1, uniform="sign")
        tk.Label(row, text=str(count), bg="#182a3b", fg=AMBER,
                 font=("Segoe UI", 13, "bold"), width=4, anchor="w").grid(row=0, column=0)
        _sign_cell(row, actual, labels.get(actual), 1)
        tk.Label(row, text="→", bg="#182a3b", fg=AMBER,
                 font=("Segoe UI", 13, "bold")).grid(row=0, column=2, padx=12)
        _sign_cell(row, predicted, labels.get(predicted), 3)

    def scroll_list(event):
        list_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def bind_list_wheel(widget):
        widget.bind("<MouseWheel>", scroll_list)
        for child in widget.winfo_children():
            bind_list_wheel(child)

    bind_list_wheel(list_canvas)
    show_mode("summary")
    return view


def _sign_cell(parent, code, label, column):
    cell = tk.Frame(parent, bg="#182a3b")
    cell.grid(row=0, column=column, sticky="ew")
    tk.Label(cell, text=code, bg="#182a3b", fg=TEXT,
             font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
    description = tk.Label(cell, text=label or "Brak opisu", bg="#182a3b", fg=DIM,
                           font=("Segoe UI", 8), anchor="w", justify="left",
                           wraplength=480)
    description.pack(fill="x")
    cell.bind("<Configure>",
              lambda event: description.configure(wraplength=max(160, event.width - 4)))


def _build_full_matrix(parent, codes, matrix):
    frame = tk.Frame(parent, name="confusion_full_matrix", bg=SURFACE, padx=8, pady=8)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(1, weight=1)
    cell_w, cell_h, row_header_w = 55, 30, 82

    corner = tk.Canvas(frame, width=row_header_w, height=cell_h, bg="#203447",
                       highlightthickness=0)
    corner.grid(row=0, column=0, sticky="nsew")
    corner.create_text(row_header_w / 2, cell_h / 2, text="Rzeczywisty ↓",
                       fill=DIM, font=("Segoe UI", 8, "bold"))
    columns = tk.Canvas(frame, height=cell_h, bg="#203447", highlightthickness=0)
    columns.grid(row=0, column=1, sticky="ew")
    rows = tk.Canvas(frame, width=row_header_w, bg="#203447", highlightthickness=0)
    rows.grid(row=1, column=0, sticky="ns")
    body = tk.Canvas(frame, name="confusion_matrix_canvas", bg=SURFACE, highlightthickness=0)
    body.grid(row=1, column=1, sticky="nsew")

    width, height = len(codes) * cell_w, len(codes) * cell_h
    for index, code in enumerate(codes):
        columns.create_text(index * cell_w + cell_w / 2, cell_h / 2, text=code,
                            fill=TEXT, font=("Segoe UI", 8, "bold"))
        rows.create_text(row_header_w - 8, index * cell_h + cell_h / 2, text=code,
                         fill=TEXT, anchor="e", font=("Segoe UI", 8, "bold"))
    for row_index, row in enumerate(matrix):
        for col_index, count in enumerate(row):
            if not count:
                continue
            x, y = col_index * cell_w, row_index * cell_h
            if row_index == col_index:
                fill, foreground = "#244e68", "#eaf6ff"
            else:
                fill, foreground = "#674629", "#ffd8aa"
            body.create_rectangle(x, y, x + cell_w, y + cell_h,
                                  fill=fill, outline="")
            body.create_text(x + cell_w / 2, y + cell_h / 2, text=str(count),
                             fill=foreground, font=("Segoe UI", 8, "bold"))
    for index in range(len(codes) + 1):
        body.create_line(index * cell_w, 0, index * cell_w, height, fill="#25384a")
        body.create_line(0, index * cell_h, width, index * cell_h, fill="#25384a")

    columns.configure(scrollregion=(0, 0, width, cell_h))
    rows.configure(scrollregion=(0, 0, row_header_w, height))
    body.configure(scrollregion=(0, 0, width, height))

    horizontal = ttk.Scrollbar(frame, orient="horizontal", command=body.xview,
                               style="History.Horizontal.TScrollbar")
    horizontal.grid(row=2, column=1, sticky="ew")
    vertical = ttk.Scrollbar(frame, orient="vertical", command=body.yview,
                             style="History.Vertical.TScrollbar")
    vertical.grid(row=1, column=2, sticky="ns")
    def scroll(event):
        axis = body.xview_scroll if event.state & 1 else body.yview_scroll
        axis(-1 if event.delta > 0 else 1, "units")
        return "break"

    for viewport in (body, rows, columns):
        viewport.bind("<MouseWheel>", scroll)
    body.configure(xscrollcommand=lambda first, last: _sync_scroll(horizontal, columns, "x", first, last),
                   yscrollcommand=lambda first, last: _sync_scroll(vertical, rows, "y", first, last))
    return frame


def _sync_scroll(scrollbar, header, axis, first, last):
    scrollbar.set(first, last)
    getattr(header, axis + "view_moveto")(first)
