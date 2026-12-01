"""Czytelna macierz pomyłek i prawdziwe przykłady błędów CNN v3."""
import csv
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from classifier_adapter import V3_CLASSES, load_sign_labels
from history_view import install_history_styles
from metric_help import HelpButton
from ui_display import pixels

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
        row = tk.Frame(rows, name=f"confusion_{rank}", bg="#182a3b", padx=14, pady=10)
        row.pack(fill="x", pady=(0, 7))
        row.columnconfigure((0, 1), weight=1, uniform="example")
        header = tk.Frame(row, bg=row["bg"])
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(header, text=f"Model wskazał {predicted} zamiast {actual}",
                 bg=row["bg"], fg=TEXT, font=("Segoe UI", 13, "bold")).pack(side="left")
        count_box = tk.Frame(header, bg="#3b3028", padx=8, pady=3)
        count_box.pack(side="right")
        tk.Label(count_box, text=f"Liczba takich pomyłek dla znaku {actual}", fg="#f0c699", bg=count_box["bg"],
                 font=("Segoe UI", 9)).pack(side="left")
        tk.Label(count_box, text=str(count), fg="#302417", bg="#f0c699", padx=6,
                 font=("Segoe UI", 12, "bold")).pack(side="left", padx=(9, 0))
        tk.Frame(row, bg="#304454", height=1).grid(row=1, column=0, columnspan=2,
                                                   sticky="ew", pady=(8, 9))
        data = examples.get((actual, predicted))
        if not data:
            tk.Label(row, text="Zdjęcia dla tej pary są niedostępne.", bg=row["bg"],
                     fg=DIM).grid(row=2, column=0, columnspan=2, sticky="w")
            continue
        bounds = pixels(row, 88), pixels(row, 70)
        for column, (role, code, picture, source, confidence) in enumerate((
            ("Przykład pomyłki", actual, data["sample"], data["source"], data["confidence"]),
            ("Przykład poprawnego rozpoznania", predicted, data["reference"],
             data["reference_source"], data["reference_confidence"]),
        )):
            photo = _photo(picture, bounds, images)
            filename = str(source).replace("\\", "/").rsplit("/", 1)[-1]
            _image_cell(row, column, photo, bounds, role, code, labels.get(code, ""),
                        predicted, confidence, filename)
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


def _image_cell(parent, column, photo, bounds, role, code, name, predicted, confidence, filename):
    cell = tk.Frame(parent, bg=parent["bg"])
    cell.grid(row=2, column=column, sticky="nsew", padx=(0, 12) if column == 0 else (12, 0))
    cell.columnconfigure(1, weight=1)
    tk.Label(cell, image=photo, bg="#0c1621", width=bounds[0], height=bounds[1],
             bd=0).grid(row=0, column=0, sticky="nw", padx=(0, 10))
    detail = tk.Frame(cell, bg=cell["bg"])
    detail.grid(row=0, column=1, sticky="nsew")
    score = f"{confidence:.1%}".replace(".", ",")
    lines = (
        (role, AMBER if column == 0 else "#93cbb5", 9, "normal"),
        (f"{code} · {name}" if name else code, TEXT, 11, "bold"),
        (f"Wskazanie modelu: {predicted} ({score})", TEXT, 9, "normal"),
        (filename, DIM, 8, "normal"),
    )
    for text, color, size, weight in lines:
        tk.Label(detail, text=text, width=1, justify="left", anchor="w", bg=cell["bg"],
                 fg=color, font=("Segoe UI", size, weight)).pack(fill="x")

    def fit_text(event):
        for line in detail.winfo_children():
            line.configure(wraplength=max(1, event.width - 4))
    detail.bind("<Configure>", fit_text)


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
