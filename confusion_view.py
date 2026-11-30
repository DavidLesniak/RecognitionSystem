"""Czytelna macierz pomyłek i prawdziwe przykłady błędów CNN v3."""
import csv
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from classifier_adapter import V3_CLASSES, load_sign_labels
from history_view import install_history_styles
from metric_help import HelpButton

PANEL, SURFACE, TEXT, DIM = "#172331", "#101c2b", "#edf5fc", "#9fb1c1"
ACCENT, AMBER = "#65b5ff", "#d79a5b"


def _button(parent, text, command, name):
    return ttk.Button(parent, name=name, text=text, command=command,
                      style="Nav.TButton", cursor="hand2", takefocus=True)


def build_confusion_view(parent, codes, matrix, examples=None):
    codes = tuple(map(str, codes))
    values = tuple(tuple(map(int, row)) for row in matrix)
    if len(values) != len(codes) or any(len(row) != len(codes) for row in values):
        raise ValueError("Macierz pomyłek musi być kwadratowa i zgodna z listą klas.")
    if any(value < 0 for row in values for value in row):
        raise ValueError("Macierz pomyłek nie może zawierać liczb ujemnych.")
    examples = examples or {}
    try:
        labels = load_sign_labels(V3_CLASSES.with_name("etykiety_znaki.csv"))
    except (OSError, ValueError, csv.Error):
        labels = {}
    errors = sorted(((values[r][c], codes[r], codes[c]) for r in range(len(codes))
                     for c in range(len(codes)) if r != c and values[r][c]),
                    key=lambda item: (-item[0], item[1], item[2]))
    focused_set = {code for _, actual, predicted in errors[:3]
                   for code in (actual, predicted)}
    focused_codes = tuple(code for code in codes if code in focused_set) or codes
    total = sum(map(sum, values))
    correct = sum(values[i][i] for i in range(len(codes)))

    view = tk.Frame(parent, name="confusion_view", bg=PANEL, padx=14, pady=12)
    view.pack(fill="both", expand=True)
    view._images = []
    header = tk.Frame(view, bg=PANEL)
    header.pack(fill="x")
    heading = tk.Frame(header, bg=PANEL)
    heading.pack(side="left")
    tk.Label(heading, text="Które znaki myli model?", bg=PANEL, fg=TEXT,
             font=("Segoe UI", 14, "bold")).pack(side="left")
    HelpButton(heading, "Macierz pomyłek", background=PANEL).pack(side="left", padx=5)
    tk.Label(header, text=f"Poprawne: {correct} / {total}   ·   Błędne: {total-correct}",
             bg=PANEL, fg=DIM, font=("Segoe UI", 10)).pack(side="right")

    bar = tk.Frame(view, name="confusion_mode_bar", bg=PANEL)
    bar.pack(fill="x", pady=(8, 9))
    caption = tk.Label(bar, bg=PANEL, fg=DIM, font=("Segoe UI", 9))
    caption.pack(side="right")
    content = tk.Frame(view, name="confusion_content", bg=SURFACE)
    content.pack(fill="both", expand=True)
    panels, buttons = {}, {}

    def show(mode):
        for child in content.winfo_children():
            child.pack_forget()
        if mode in ("focused", "all") and mode not in panels:
            shown = focused_codes if mode == "focused" else codes
            panels[mode] = _matrix_panel(content, codes, values, shown)
        (example_panel if mode == "examples" else panels[mode]).pack(fill="both", expand=True)
        captions = {"focused": f"Najczęściej mylone klasy: {len(focused_codes)} z {len(codes)}",
                    "all": f"Wszystkie klasy: {len(codes)} · przewiń w obu kierunkach",
                    "examples": f"Pary pomyłek: {min(6, len(errors))} z {len(errors)}"}
        caption.configure(text=captions[mode])
        for key, button in buttons.items():
            button.configure(style="Selected.Nav.TButton" if key == mode else "Nav.TButton")

    buttons["focused"] = _button(bar, "Najczęściej mylone", lambda: show("focused"),
                                  "confusion_focused_mode")
    buttons["all"] = _button(bar, f"Wszystkie ({len(codes)})", lambda: show("all"),
                              "confusion_all_mode")
    buttons["examples"] = _button(bar, "Przykłady błędów", lambda: show("examples"),
                                   "confusion_examples_mode")
    for index, key in enumerate(("focused", "all", "examples")):
        buttons[key].pack(side="left", padx=(6 if index else 0, 0))
    _button(bar, "Pełny ekran", lambda: _fullscreen(view, codes, values),
            "confusion_fullscreen").pack(side="left", padx=(14, 0))
    example_panel = _examples_panel(content, errors[:6], labels, examples, view._images)
    install_history_styles(view.winfo_toplevel())
    # Strona Statystyki jest zachowywana między przejściami po zakładkach.
    # Każde ponowne wejście zaczyna więc ponownie od czytelnej, skupionej macierzy.
    view.bind("<Map>", lambda _event: show("focused"), add="+")
    show("focused")
    return view


def _matrix_panel(parent, all_codes, matrix, shown_codes):
    panel = tk.Frame(parent, bg=SURFACE)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(1, weight=1)
    legend = tk.Frame(panel, bg=SURFACE)
    legend.grid(row=0, column=0, pady=(8, 0))
    tk.Label(legend, text="Wiersz: znak rzeczywisty  →  kolumna: wskazanie CNN",
             bg=SURFACE, fg=DIM, font=("Segoe UI", 9)).pack(side="left", padx=(0, 20))
    tk.Label(legend, text="■ poprawne", bg=SURFACE, fg=ACCENT,
             font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 12))
    tk.Label(legend, text="■ pomyłka", bg=SURFACE, fg=AMBER,
             font=("Segoe UI", 9, "bold")).pack(side="left")
    compact = len(shown_codes) <= 6
    target_width = len(shown_codes) * 82 + 130 if compact else 880
    target_height = len(shown_codes) * 44 + 62 if compact else 400
    holder = tk.Frame(panel, bg=SURFACE, width=target_width, height=target_height)
    holder.grid(row=1, column=0)
    holder.grid_propagate(False)
    _matrix(holder, all_codes, matrix, shown_codes).grid(row=0, column=0, sticky="nsew")
    holder.columnconfigure(0, weight=1)
    holder.rowconfigure(0, weight=1)
    panel.bind("<Configure>", lambda e: holder.configure(
        width=max(360, min(target_width, e.width-18)),
        height=max(220, min(target_height, e.height-46))))
    return panel


def _fullscreen(owner, codes, matrix):
    existing = owner.children.get("confusion_fullscreen_window")
    if existing is not None:
        existing.lift()
        existing.focus_set()
        return
    window = tk.Toplevel(owner, name="confusion_fullscreen_window", bg=PANEL)
    window.title("Pełna macierz pomyłek — Esc zamyka")
    window.attributes("-fullscreen", True)
    bar = tk.Frame(window, bg=PANEL, padx=14, pady=10)
    bar.pack(fill="x")
    tk.Label(bar, text=f"Pełna macierz · liczba klas: {len(codes)}", bg=PANEL, fg=TEXT,
             font=("Segoe UI", 13, "bold")).pack(side="left")
    tk.Label(bar, text="Esc — wyjście", bg=PANEL, fg=DIM).pack(side="right", padx=12)
    ttk.Button(bar, text="Zamknij", command=window.destroy,
               style="Nav.TButton").pack(side="right")
    _matrix(window, codes, matrix, codes).pack(fill="both", expand=True, padx=14, pady=(0, 14))
    window.bind("<Escape>", lambda _e: window.destroy())
    window.focus_force()


def _examples_panel(parent, errors, labels, examples, images):
    panel = tk.Frame(parent, name="confusion_list", bg=SURFACE)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(0, weight=1)
    canvas = tk.Canvas(panel, name="confusion_list_canvas", bg=SURFACE, highlightthickness=0)
    canvas.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview,
                           style="History.Vertical.TScrollbar")
    scroll.grid(row=0, column=1, sticky="ns")
    canvas.configure(yscrollcommand=scroll.set)
    rows = tk.Frame(canvas, name="confusion_rows", bg=SURFACE, padx=10, pady=5)
    item = canvas.create_window(0, 0, window=rows, anchor="nw")
    rows.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))
    for rank, (count, actual, predicted) in enumerate(errors, 1):
        row = tk.Frame(rows, name=f"confusion_{rank}", bg="#182a3b", padx=10, pady=8)
        row.pack(fill="x", pady=(0, 6))
        row.columnconfigure(0, weight=1, uniform="example")
        row.columnconfigure(1, weight=1, uniform="example")
        tk.Label(row, text=f"#{rank}   {count} ×  {actual} → {predicted}", bg="#182a3b",
                 fg=AMBER, font=("Segoe UI", 12, "bold")).grid(row=0, column=0,
                                                                 columnspan=2, sticky="w")
        data = examples.get((actual, predicted))
        if not data:
            tk.Label(row, text="Zdjęcia dla tej pary są niedostępne.", bg="#182a3b", fg=DIM).grid(row=1)
            continue
        sample = _photo(data["sample"], (92, 68), images)
        reference = _photo(data["reference"], (68, 68), images)
        _image_cell(row, sample,
                    f"BŁĘDNIE ROZPOZNANE ZDJĘCIE\nRzeczywisty: {actual} — "
                    f"{labels.get(actual, 'Brak opisu')}\nCNN: {predicted}", 0)
        _image_cell(row, reference,
                    f"INNE, POPRAWNIE ROZPOZNANE ZDJĘCIE\n{predicted} — "
                    f"{labels.get(predicted, 'Brak opisu')}\nCNN: {predicted}", 1)
        name = str(data["source"]).replace("\\", "/").rsplit("/", 1)[-1]
        reference_name = str(data["reference_source"]).replace("\\", "/").rsplit("/", 1)[-1]
        confidence = f"{data['confidence']:.1%}".replace(".", ",")
        reference_confidence = f"{data['reference_confidence']:.1%}".replace(".", ",")
        tk.Label(row, text=f"Błąd: {name} ({confidence})   ·   Referencja: "
                           f"{reference_name} ({reference_confidence})",
                 bg="#182a3b", fg=DIM, font=("Segoe UI", 8)).grid(row=2, column=0,
                                                                   columnspan=2, sticky="w")
    def wheel(event):
        canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"
    def bind(widget):
        widget.bind("<MouseWheel>", wheel)
        for child in widget.winfo_children():
            bind(child)
    bind(panel)
    return panel


def _photo(path, bounds, images):
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail(bounds, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
    images.append(photo)
    return photo


def _image_cell(parent, photo, text, column):
    cell = tk.Frame(parent, bg="#182a3b")
    cell.grid(row=1, column=column, sticky="ew", pady=6)
    tk.Label(cell, image=photo, bg="#0c1621", width=100, height=74).pack(side="left")
    tk.Label(cell, text=text, bg="#182a3b", fg=TEXT, justify="left", anchor="w",
             font=("Segoe UI", 8, "bold"), wraplength=130).pack(side="left", padx=8)


def _matrix(parent, all_codes, matrix, shown_codes):
    frame = tk.Frame(parent, name=f"confusion_matrix_{len(shown_codes)}",
                     bg=SURFACE, padx=8, pady=8)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(1, weight=1)
    compact = len(shown_codes) <= 6
    cw, ch, rh = (82, 44, 104) if compact else (55, 30, 82)
    indices = {code: i for i, code in enumerate(all_codes)}
    corner = tk.Canvas(frame, width=rh, height=ch, bg="#203447", highlightthickness=0)
    corner.grid(row=0, column=0, sticky="nsew")
    corner.create_text(rh/2, ch/2, text="Rzeczywisty ↓", fill=DIM, font=("Segoe UI", 8, "bold"))
    columns = tk.Canvas(frame, height=ch, bg="#203447", highlightthickness=0)
    rows = tk.Canvas(frame, width=rh, bg="#203447", highlightthickness=0)
    body = tk.Canvas(frame, name="confusion_matrix_canvas", bg=SURFACE, highlightthickness=0)
    columns.grid(row=0, column=1, sticky="ew")
    rows.grid(row=1, column=0, sticky="ns")
    body.grid(row=1, column=1, sticky="nsew")
    width, height = len(shown_codes)*cw, len(shown_codes)*ch
    for pos, code in enumerate(shown_codes):
        columns.create_text(pos*cw+cw/2, ch/2, text=code, fill=TEXT, font=("Segoe UI", 8, "bold"))
        rows.create_text(rh-8, pos*ch+ch/2, text=code, fill=TEXT, anchor="e",
                         font=("Segoe UI", 8, "bold"))
    for rpos, actual in enumerate(shown_codes):
        for cpos, predicted in enumerate(shown_codes):
            count = matrix[indices[actual]][indices[predicted]]
            if count:
                x, y = cpos*cw, rpos*ch
                fill, fg = (("#244e68", "#eaf6ff") if actual == predicted
                            else ("#674629", "#ffd8aa"))
                body.create_rectangle(x, y, x+cw, y+ch, fill=fill, outline="")
                body.create_text(x+cw/2, y+ch/2, text=str(count), fill=fg,
                                 font=("Segoe UI", 8, "bold"))
    for i in range(len(shown_codes)+1):
        body.create_line(i*cw, 0, i*cw, height, fill="#25384a")
        body.create_line(0, i*ch, width, i*ch, fill="#25384a")
    columns.configure(scrollregion=(0, 0, width, ch))
    rows.configure(scrollregion=(0, 0, rh, height))
    body.configure(scrollregion=(0, 0, width, height))
    if compact:
        # Cała siatka pozostaje widoczna, również przy zmianie wysokości okna.
        drawn_height = height

        def fit_rows(event):
            nonlocal drawn_height
            new_height = min(height, max(1, event.height))
            if drawn_height != new_height:
                for canvas in (body, rows):
                    canvas.scale("all", 0, 0, 1, new_height / drawn_height)
                body.configure(scrollregion=(0, 0, width, new_height))
                rows.configure(scrollregion=(0, 0, rh, new_height))
                drawn_height = new_height

        body.bind("<Configure>", fit_rows)
    else:
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=body.xview,
                                   style="History.Horizontal.TScrollbar")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=body.yview,
                                 style="History.Vertical.TScrollbar")
        horizontal.grid(row=2, column=1, sticky="ew")
        vertical.grid(row=1, column=2, sticky="ns")
        body.configure(xscrollcommand=lambda a, b: _sync(horizontal, columns, "x", a, b),
                       yscrollcommand=lambda a, b: _sync(vertical, rows, "y", a, b))
    def wheel(event):
        (body.xview_scroll if event.state & 1 else body.yview_scroll)(
            -1 if event.delta > 0 else 1, "units")
        return "break"
    if not compact:
        for viewport in (body, rows, columns):
            viewport.bind("<MouseWheel>", wheel)
    return frame


def _sync(scrollbar, header, axis, first, last):
    scrollbar.set(first, last)
    getattr(header, axis+"view_moveto")(first)
