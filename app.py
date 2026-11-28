"""Wybór, edycja i klasyfikacja zdjęć."""

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from scene_analysis import SceneAnalyzer
from classifier_adapter import ClassifierAdapter, V3_MODEL
from image_processing import EditSettings, apply_adjustments, experiment_metadata, save_experiment
from modul_weryfikacji.v3.ocena_predykcji_v3 import evaluate_prediction


DECISION_LABELS = {
    "ACCEPT": "wynik spełnia progi akceptacji",
    "WARN": "wynik wymaga ostrożności",
    "REJECT": "niska wiarygodność",
}
DECISION_COLORS = {
    "ACCEPT": ("#e7f4eb", "#205b39"),
    "WARN": ("#fff3d4", "#704b00"),
    "REJECT": ("#fae8e6", "#8c2f28"),
}
NO_PREDICTION = "Kliknij „Klasyfikuj zdjęcie”, aby zobaczyć wynik."
SIGN_LABELS_PATH = V3_MODEL.with_name("etykiety_znaki.csv")
WORKSPACE = "#0c1523"
SURFACE = "#152436"
INK = "#edf5fc"
MUTED = "#acc1d4"
EDGE = "#33495e"
ACCENT = "#176686"


def read_image(path):
    """Odczytaj obraz, także ze ścieżki zawierającej polskie znaki."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if not data.size:
            raise ValueError("Plik jest pusty.")
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as error:
        raise ValueError("Nie można otworzyć lub odczytać pliku.") from error
    if image is None:
        raise ValueError("Plik jest uszkodzony lub ma nieobsługiwany format obrazu.")
    return image


def make_preview(image, max_width=850, max_height=480, *, enlarge=False):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    if scale < 1 or (enlarge and scale > 1):
        return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return image


def load_sign_labels(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        if not {"Znak", "Etykieta"}.issubset(reader.fieldnames or ()):
            raise ValueError("Plik etykiet musi zawierać kolumny Znak i Etykieta.")
        return {row["Znak"].strip(): row["Etykieta"].strip()
                for row in reader if row["Znak"] and row["Etykieta"]}


def configure_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background=WORKSPACE)
    style.configure("TFrame", background=SURFACE)
    style.configure("TLabel", background=SURFACE, foreground=INK)
    style.configure("Workspace.TFrame", background=WORKSPACE)
    style.configure("Workspace.TLabel", background=WORKSPACE, foreground=MUTED)
    style.configure("Title.TLabel", background=WORKSPACE, foreground=INK, font=("Segoe UI", 19, "bold"))
    style.configure("TLabelframe", background=SURFACE, bordercolor=EDGE,
                    lightcolor=SURFACE, darkcolor=SURFACE, relief="solid")
    style.configure("TLabelframe.Label", background=SURFACE, foreground=INK, font=("Segoe UI", 11, "bold"))
    style.configure("Preview.TLabel", background="#101c2b", foreground=MUTED, font=("Segoe UI", 11))
    style.configure("FilterValue.TLabel", background="#213449", foreground=INK,
                    padding=(4, 2), font=("Segoe UI", 9, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("TCheckbutton", background=SURFACE, foreground=INK)
    style.map("TCheckbutton", background=[("active", SURFACE), ("disabled", SURFACE)])
    style.configure("TCombobox", padding=(4, 2), arrowcolor=INK)
    style.map("TCombobox", fieldbackground=[("readonly", SURFACE)], foreground=[("readonly", INK)])
    style.configure("TNotebook", background=WORKSPACE, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(15, 6), background=SURFACE, foreground=MUTED)
    style.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#ffffff")])
    style.configure("TButton", padding=(9, 5), foreground=INK, background=SURFACE,
                    bordercolor=EDGE, lightcolor=SURFACE, darkcolor=SURFACE, focuscolor=ACCENT)
    style.map("TButton", background=[("disabled", "#192738"), ("pressed", "#25445a"),
                                     ("active", "#27455d")],
              foreground=[("disabled", "#6e7f95")])
    style.configure("Primary.TButton", font=("Segoe UI", 9, "bold"), foreground="#ffffff",
                    background=ACCENT, bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT,
                    focuscolor=SURFACE)
    style.map("Primary.TButton",
              background=[("disabled", "#253548"), ("pressed", "#133c88"), ("active", "#184da7")],
              foreground=[("disabled", "#536a89")],
              bordercolor=[("disabled", "#253548"), ("pressed", "#133c88"), ("active", "#184da7")],
              lightcolor=[("disabled", "#253548"), ("pressed", "#133c88"), ("active", "#184da7")],
              darkcolor=[("disabled", "#253548"), ("pressed", "#133c88"), ("active", "#184da7")])


class DecisionPanel(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="Decyzja modelu", padding=12)
        self.message = ttk.Label(self, justify="left", anchor="nw", style="Muted.TLabel")
        self.body = ttk.Frame(self)
        self.body.pack(fill="x")
        # Stałe miejsce na nazwę i drugi wynik także przy dłuższych etykietach.
        self.sign = tk.Label(self.body, font=("Segoe UI", 12, "bold"), height=3,
                             background=SURFACE, foreground=INK, anchor="nw",
                             justify="left", borderwidth=0, padx=0, pady=0)
        self.sign.pack(fill="x", pady=(0, 6))

        verdict = ttk.Frame(self.body)
        verdict.pack(fill="x")
        self.badge = tk.Label(verdict, font=("Segoe UI", 9, "bold"), padx=8, pady=3)
        self.badge.pack(side="left")
        self.explanation = ttk.Label(verdict)
        self.explanation.pack(side="left", padx=(8, 0))

        metrics = ttk.Frame(self.body)
        metrics.pack(fill="x", pady=10)
        self.values = {}
        for column, title in enumerate(("Pewność", "Margines", "Entropia")):
            metrics.columnconfigure(column, weight=1, uniform="metric")
            tile = tk.Frame(metrics, background="#213449", highlightbackground="#344b62",
                            highlightthickness=1, padx=7, pady=5)
            tile.grid(row=0, column=column, sticky="nsew", padx=(0, 6) if column < 2 else 0)
            tk.Label(tile, text=title, background="#213449", foreground="#acc1d4").pack(anchor="w")
            value = tk.Label(tile, background="#213449", foreground="#edf5fc",
                             font=("Segoe UI", 12, "bold"))
            value.pack(anchor="w")
            self.values[title] = value

        self.alternative = tk.Label(self.body, font="TkDefaultFont", height=2,
                                    background=SURFACE, foreground=INK, anchor="nw",
                                    justify="left", borderwidth=0, padx=0, pady=0)
        self.alternative.pack(fill="x")
        self.bind("<Configure>", self.wrap_text)
        self.show_message(NO_PREDICTION)

    def wrap_text(self, event):
        if event.width > 32:
            for label in (self.message, self.sign, self.alternative):
                label.configure(wraplength=event.width - 30)

    def show_message(self, message):
        self.message.configure(text=message)
        self.message.place(relwidth=1, relheight=1)
        self.message.lift()

    def show_result(self, prediction, assessment, class_names, sign_labels):
        def sign_text(code):
            name = sign_labels.get(code)
            return f"{code} — {name}" if name else code

        decision = assessment["decision"]
        background, foreground = DECISION_COLORS[decision]
        self.sign.configure(text=sign_text(prediction.class_name))
        self.badge.configure(text=decision, background=background, foreground=foreground)
        self.explanation.configure(text=DECISION_LABELS[decision])
        self.values["Pewność"].configure(text=f'{assessment["confidence"]:.1%}'.replace(".", ","))
        self.values["Margines"].configure(text=f'{assessment["margin"] * 100:.1f}'.replace(".", ",") + " p.p.")
        self.values["Entropia"].configure(text=f'{assessment["entropy"]:.3f}'.replace(".", ","))

        if decision in ("WARN", "REJECT"):
            probabilities = prediction.probabilities
            runner_up = max((index for index in range(len(probabilities))
                             if index != prediction.class_index), key=probabilities.__getitem__)
            probability = f"{probabilities[runner_up]:.1%}".replace(".", ",")
            self.alternative.configure(text=f"Drugi wynik: {sign_text(class_names[runner_up])} ({probability})")
        else:
            self.alternative.configure(text="")

        self.message.place_forget()


class ImageViewer:
    def __init__(self, root):
        self.root = root
        self.image = self.result = self.source_path = self.applied_settings = None
        self.source_sha256 = None
        self.heatmap = None
        self.heat_future = None
        self.heat_job = None
        self.current_prediction = None
        self.scene = None
        self.signs = []
        self.selected_sign = None
        self.scene_analyzer = SceneAnalyzer()
        self.scene_future = None
        self.scene_job = None
        self.photo = None
        self.future = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.classifier = None
        self.sign_labels = None
        self.classification_executor = ThreadPoolExecutor(max_workers=1)
        self.classification_future = None
        self.classification_job = None
        self.resize_job = None
        self.edit_job = None
        self.resetting = False
        self.last_observed_settings = None
        root.title("RecognitionSystem — rozpoznawanie znaków drogowych")
        root.geometry("1220x820")
        root.minsize(900, 700)
        root.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(root)

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True)
        content = ttk.Frame(notebook, padding=12, style="Workspace.TFrame")
        stats = ttk.Frame(notebook, padding=16)
        notebook.add(content, text="Analiza zdjęcia")
        notebook.add(stats, text="Statystyki")
        def on_tab_change(event):
            if notebook.select() == str(stats) and not stats.winfo_children():
                from model_statistics import build_statistics
                try:
                    build_statistics(stats)
                except (ValueError, OSError, KeyError) as error:
                    ttk.Label(stats, text=f"Nie można odczytać statystyk: {error}").pack()
        notebook.bind("<<NotebookTabChanged>>", on_tab_change)
        ttk.Label(content, text="Rozpoznawanie znaków drogowych", style="Title.TLabel").pack(anchor="w")
        toolbar = ttk.Frame(content, style="Workspace.TFrame")
        toolbar.pack(fill="x", pady=(8, 0))
        self.mode = tk.StringVar(value="Pojedynczy znak")
        self.mode_box = ttk.Combobox(toolbar, textvariable=self.mode, state="readonly",
                                     values=("Całe zdjęcie", "Pojedynczy znak"), width=18)
        self.mode_box.pack(side="left")
        self.mode_box.bind("<<ComboboxSelected>>", lambda event: self.activate_mode())
        self.open_button = ttk.Button(toolbar, text="Wczytaj zdjęcie", command=self.choose_image)
        self.open_button.pack(side="left", padx=(8, 0))
        self.detect_button = ttk.Button(toolbar, text="Wykryj znaki", command=self.detect_scene)
        self.detect_button.pack(side="left", padx=8)
        ttk.Label(toolbar, text="YOLO v1  /  CNN v3", style="Workspace.TLabel").pack(side="right")
        review = ttk.Frame(content, style="Workspace.TFrame")
        review.pack(fill="both", expand=True, pady=(12, 0))
        review.columnconfigure(0, weight=7, uniform="review")
        review.columnconfigure(1, weight=5, minsize=385, uniform="review")
        review.rowconfigure(0, weight=1)
        panel = ttk.LabelFrame(review, text="Podgląd zdjęcia", padding=10)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.preview = ttk.Label(panel, text="Nie wybrano zdjęcia", anchor="center", style="Preview.TLabel")
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind("<Configure>", self.schedule_preview)

        self.preview.bind("<Button-1>", self.select_at_pointer)
        self.strip = tk.Canvas(panel, height=72, highlightthickness=0, background=SURFACE)
        self.strip.grid(row=1, column=0, sticky="ew")
        self.strip_bar = ttk.Scrollbar(panel, orient="horizontal", command=self.strip.xview)
        def scroll_thumbnails(first, last):
            self.strip_bar.set(first, last)
            if self.signs and float(last) - float(first) < 0.999:
                self.strip_bar.grid()
            else:
                self.strip_bar.grid_remove()
        self.strip.configure(xscrollcommand=scroll_thumbnails)
        self.strip_bar.grid(row=2, column=0, sticky="ew")
        self.thumb_photos = []
        self.thumbnail_widgets = []
        self.preview_size = None
        self.refresh_strip()

        side_area = ttk.Frame(review, style="Workspace.TFrame")
        side_area.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        side_canvas = tk.Canvas(side_area, highlightthickness=0, background=WORKSPACE)
        side_scroll = ttk.Scrollbar(side_area, command=side_canvas.yview)
        side_canvas.configure(yscrollcommand=side_scroll.set)
        side_canvas.pack(side="left", fill="both", expand=True)
        sidebar = ttk.Frame(side_canvas, style="Workspace.TFrame")
        side_window = side_canvas.create_window(0, 0, anchor="nw", window=sidebar)

        def fit_sidebar(event=None):
            width, height = side_canvas.winfo_width(), side_canvas.winfo_height()
            needed = sidebar.winfo_reqheight()
            if needed > height:
                side_scroll.pack(side="right", fill="y")
            else:
                side_scroll.pack_forget()
                side_canvas.yview_moveto(0)
            side_canvas.itemconfigure(side_window, width=width)
            side_canvas.coords(side_window, 0, max(0, (height - needed) // 2))
            side_canvas.configure(scrollregion=(0, 0, width, max(height, needed)))

        sidebar.bind("<Configure>", fit_sidebar)
        side_canvas.bind("<Configure>", fit_sidebar)
        self.show_heat = tk.BooleanVar()
        self.heat_button = ttk.Checkbutton(sidebar, text="Grad-CAM dla wybranej klasy",
                                          variable=self.show_heat, command=self.toggle_heat, state="disabled")
        self.heat_button.pack(anchor="w")
        crop_slot = ttk.Frame(sidebar, height=106)
        # Panel wycinka pojawia się po wybraniu trybu całej sceny.
        crop_slot.pack_propagate(False)
        self.crop_slot = crop_slot
        self.crop_preview = ttk.Label(crop_slot, anchor="center", text="Wycinek wykrytego znaku")
        self.crop_preview.pack(fill="both", expand=True)

        self.info = tk.StringVar(value="Wybierz zdjęcie, aby rozpocząć.")
        info_label = ttk.Label(sidebar, textvariable=self.info, wraplength=370, style="Workspace.TLabel")
        self.info_label = info_label
        info_label.pack(fill="x", pady=(5, 10))
        self.decision_panel = DecisionPanel(sidebar)
        self.decision_panel.pack(fill="x", pady=(0, 10))

        self.filter_toggle = ttk.Button(sidebar, text="Pokaż filtry", command=self.toggle_filters)
        self.filter_toggle.pack(anchor="w")
        controls = ttk.LabelFrame(sidebar, text="Filtry wycinka", padding=8)
        self.controls = controls
        controls.columnconfigure(1, weight=1)
        self.variables, self.widgets = {}, []
        defaults = asdict(EditSettings())
        specs = [("brightness", "Jasność", -100, 100, 1),
                 ("contrast", "Kontrast", 0.5, 2, 0.05),
                 ("saturation", "Nasycenie", 0, 2, 0.05),
                 ("gamma", "Gamma", 0.3, 3, 0.05),
                 ("sharpen", "Wyostrzanie", 0, 2, 0.05)]
        for row, (key, title, low, high, step) in enumerate(specs):
            ttk.Label(controls, text=title).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.DoubleVar(value=defaults[key])
            self.variables[key] = var
            slider = tk.Scale(controls, from_=low, to=high, resolution=step,
                              orient="horizontal", variable=var, showvalue=False,
                              width=11, sliderlength=18, borderwidth=1,
                              relief="flat", sliderrelief="raised", highlightthickness=0,
                              foreground=INK, background=SURFACE, troughcolor="#324b62", activebackground="#68c8e8")
            slider.grid(row=row, column=1, sticky="ew", padx=10, pady=2)
            value = tk.StringVar(value=f"{var.get():.2f}")
            ttk.Label(controls, textvariable=value, width=6, anchor="e",
                      style="FilterValue.TLabel").grid(row=row, column=2, sticky="e")
            var.trace_add("write", lambda *args, v=var, text=value: self.changed(v, text))
            self.widgets.append(slider)
        ttk.Label(controls, text="Odszumianie").grid(row=5, column=0, sticky="w", pady=(4, 0))
        self.denoise = tk.StringVar(value="Wyłączone")
        self.combo = ttk.Combobox(controls, textvariable=self.denoise,
                                 values=["Wyłączone", "Słabe", "Średnie", "Mocne"],
                                 state="readonly", width=15)
        self.combo.grid(row=5, column=1, sticky="w", padx=10, pady=(4, 0))
        self.denoise.trace_add("write", lambda *args: self.mark_dirty())
        self.clahe = tk.BooleanVar(value=False)
        check = ttk.Checkbutton(controls, text="Lokalna poprawa kontrastu (CLAHE)",
                                variable=self.clahe, command=self.mark_dirty)
        check.grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.widgets.append(check)
        ttk.Label(controls, text="Podgląd na żywo. Gamma poniżej 1 rozjaśnia.", style="Muted.TLabel").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(6, 0))
        actions = ttk.Frame(sidebar, style="Workspace.TFrame")
        self.actions = actions
        actions.pack(fill="x", pady=(10, 6))
        self.classify_button = ttk.Button(actions, text="Klasyfikuj zdjęcie",
                                         command=self.start_classification, style="Primary.TButton")
        self.classify_button.pack(side="left", padx=(0, 8))
        self.reset_button = ttk.Button(actions, text="Przywróć oryginał", command=self.reset)
        self.reset_button.pack(side="left", padx=(0, 8))
        self.save_button = ttk.Button(actions, text="Zapisz wynik", command=self.save)
        self.save_button.pack(side="left")
        self.status = tk.StringVar(value="Gotowe.")
        status_label = ttk.Label(sidebar, textvariable=self.status, wraplength=370, style="Workspace.TLabel")
        status_label.pack(fill="x")
        def wrap_sidebar_text(event):
            info_label.configure(wraplength=event.width)
            status_label.configure(wraplength=event.width)

        sidebar.bind("<Configure>", wrap_sidebar_text, add="+")
        self.set_busy(False)

    def toggle_filters(self):
        if self.controls.winfo_manager():
            self.controls.pack_forget()
            self.filter_toggle.configure(text="Pokaż filtry")
        else:
            self.controls.pack(fill="x", before=self.actions)
            self.filter_toggle.configure(text="Ukryj filtry")

    def settings(self):
        values = {key: round(var.get(), 2) for key, var in self.variables.items()}
        values["brightness"] = int(values["brightness"])
        return EditSettings(**values, denoise={"Wyłączone": 0, "Słabe": 3, "Średnie": 7, "Mocne": 10}[
            self.denoise.get()], clahe=self.clahe.get())

    def changed(self, var, text):
        text.set(f"{var.get():.2f}")
        self.mark_dirty()

    def mark_dirty(self):
        if self.image is not None and not self.resetting:
            current = self.settings()
            # Tk może zapisać tę samą wartość suwaka po zmianie jego stanu.
            # Taki sygnał nie oznacza edycji i nie powinien uruchamiać obliczeń.
            if current == self.last_observed_settings:
                return
            self.last_observed_settings = current
            self.clear_classification()
            self.status.set("Aktualizowanie podglądu…")
            self.save_button.configure(state="disabled")
            if self.edit_job is not None:
                self.root.after_cancel(self.edit_job)
            self.edit_job = self.root.after(180, self.apply)
            self.update_classify_button()

    def set_busy(self, busy):
        self.open_button.configure(state="disabled" if busy else "normal")
        self.mode_box.configure(state="disabled" if busy or self.scene_future else "readonly")
        self.detect_button.configure(state="normal" if self.scene is not None and self.mode.get() == "Całe zdjęcie" and not busy and not self.scene_future else "disabled")
        if self.scene_future:
            self.open_button.configure(state="disabled")
        enabled = self.image is not None
        for widget in self.widgets:
            widget.configure(state="normal" if enabled else "disabled")
        self.combo.configure(state="readonly" if enabled else "disabled")
        self.reset_button.configure(state="normal" if enabled and not busy else "disabled")
        valid = enabled and not busy and self.edit_job is None and self.result is not None and self.settings() == self.applied_settings
        self.save_button.configure(state="normal" if valid else "disabled")
        self.update_classify_button()

    def update_classify_button(self):
        available = self.can_classify()
        self.classify_button.configure(state="normal" if available else "disabled")

    def can_classify(self):
        return (self.image is not None and self.result is not None
                and self.future is None and self.edit_job is None
                and self.settings() == self.applied_settings
                and self.classification_future is None)

    def toggle_heat(self):
        if not self.show_heat.get() or self.heatmap is not None:
            self.render_preview()
            return
        if self.heat_future is not None or self.current_prediction is None:
            return
        self.heat_button.configure(state="disabled")
        image, prediction = self.result, self.current_prediction
        self.heat_future = self.classification_executor.submit(self.make_heat, image, prediction)
        self.heat_job = self.root.after(60, self.finish_heat, image, prediction)

    def make_heat(self, image, prediction):
        from modul_weryfikacji.v3.grad_cam import grad_cam
        batch = self.classifier.prepare(image, self.classifier.image_size)
        index, _, heat = grad_cam(self.classifier.model, batch)
        if index != prediction.class_index:
            raise ValueError("Mapa dotyczy innej klasy niż wyświetlona.")
        mask = cv2.resize(heat, (image.shape[1], image.shape[0]))[:, :, None] * 0.65
        red = np.array([0, 0, 255], dtype=np.float32)
        return (image * (1 - mask) + red * mask).astype(np.uint8)

    def finish_heat(self, image, prediction):
        if not self.heat_future.done():
            self.heat_job = self.root.after(60, self.finish_heat, image, prediction)
            return
        future, self.heat_future = self.heat_future, None
        self.heat_job = None
        if self.current_prediction is not None:
            self.heat_button.configure(state="normal")
        if self.result is not image or self.current_prediction is not prediction:
            return
        try:
            self.heatmap = future.result()
        except Exception as error:
            self.show_heat.set(False)
            self.status.set(f"Błąd Grad-CAM: {error}")
        self.render_preview()

    def display_prediction(self, prediction, assessment):
        self.current_prediction = prediction
        self.heat_button.configure(state="disabled" if self.heat_future else "normal")
        self.decision_panel.show_result(prediction, assessment, self.classifier.class_names,
                                        self.sign_labels)

    def clear_classification(self):
        self.current_prediction = self.heatmap = None
        self.show_heat.set(False)
        self.heat_button.configure(state="disabled")
        if self.result is not None:
            self.schedule_preview()
        self.decision_panel.show_message(NO_PREDICTION)

    def classify_image(self, image):
        if self.classifier is None:
            self.sign_labels = load_sign_labels(SIGN_LABELS_PATH)
            self.classifier = ClassifierAdapter.from_v3()
        prediction = self.classifier.predict(image)
        assessment = evaluate_prediction(prediction.probabilities)
        return prediction, assessment

    def start_classification(self):
        if not self.can_classify():
            return
        image = self.result
        self.clear_classification()
        self.decision_panel.show_message("Klasyfikowanie…")
        self.classification_future = self.classification_executor.submit(self.classify_image, image)
        self.update_classify_button()
        self.classification_job = self.root.after(50, self.poll_classification, image)

    def poll_classification(self, image):
        if not self.classification_future.done():
            self.classification_job = self.root.after(50, self.poll_classification, image)
            return
        future, self.classification_future = self.classification_future, None
        self.classification_job = None
        self.update_classify_button()
        if image is not self.result or not self.can_classify():
            return
        try:
            prediction, assessment = future.result()
        except Exception as error:
            self.decision_panel.show_message(f"Błąd klasyfikacji: {error}")
            return
        self.display_prediction(prediction, assessment)

    def choose_image(self):
        path = filedialog.askopenfilename(parent=self.root, title="Wybierz zdjęcie", filetypes=[
            ("Obrazy", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.ppm"),
            ("Wszystkie pliki", "*.*")])
        if not path:
            return
        try:
            data = Path(path).read_bytes()
            if not data:
                raise ValueError("Plik jest pusty.")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Plik jest uszkodzony lub ma nieobsługiwany format obrazu.")
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror("Błąd odczytu", str(error), parent=self.root)
            return
        self.scene, self.source_path = image, Path(path)
        self.source_sha256 = hashlib.sha256(data).hexdigest()
        height, width = image.shape[:2]
        self.info.set(f"Plik: {self.source_path.name}  |  Wymiary: {width} × {height} px")
        self.activate_mode()

    def activate_mode(self):
        if self.future is not None or self.scene_future is not None:
            return
        if self.edit_job:
            self.root.after_cancel(self.edit_job)
            self.edit_job = None
        self.signs = []
        self.selected_sign = None
        self.refresh_strip()
        self.clear_classification()
        self.crop_preview.configure(image="", text="Wycinek wykrytego znaku")
        if self.mode.get() == "Całe zdjęcie":
            self.crop_slot.pack(before=self.info_label, fill="x", pady=(2, 6))
        else:
            self.crop_slot.pack_forget()
        self.image = self.scene if self.mode.get() == "Pojedynczy znak" else None
        self.result = None
        if self.image is not None:
            self.reset()
        else:
            self.render_preview()
            self.status.set("Wybierz zdjęcie ulicy, a następnie kliknij „Wykryj znaki”.")
            self.set_busy(False)

    def detect_scene(self):
        if self.scene is None or self.scene_future or self.future:
            return
        self.activate_mode()
        self.status.set("Wykrywanie i klasyfikacja znaków…")
        self.scene_future = self.classification_executor.submit(
            self.scene_analyzer.analyze, self.scene, self.classify_image)
        self.set_busy(True)
        self.scene_job = self.root.after(60, self.finish_scene)

    def finish_scene(self):
        if not self.scene_future.done():
            self.scene_job = self.root.after(60, self.finish_scene)
            return
        future, self.scene_future = self.scene_future, None
        self.scene_job = None
        self.set_busy(False)
        try:
            self.signs = future.result()
        except Exception as error:
            self.status.set(f"Błąd analizy zdjęcia: {error}")
            return
        self.refresh_strip()
        if self.signs:
            self.select_sign(0)
        else:
            self.status.set("Nie wykryto znaków na zdjęciu.")

    def refresh_strip(self):
        self.strip.delete("all")
        for button in self.thumbnail_widgets:
            button.destroy()
        self.thumbnail_widgets.clear()
        self.thumb_photos.clear()
        self.strip.grid_remove()
        self.strip_bar.grid_remove()
        if not self.signs:
            return
        self.strip.grid()
        x = 0
        for index, sign in enumerate(self.signs):
            left, top, right, bottom = sign.box
            crop = make_preview(self.scene[top:bottom, left:right], 65, 40, enlarge=True)
            photo = tk.PhotoImage(data=cv2.imencode(".png", crop)[1].tobytes())
            self.thumb_photos.append(photo)
            button = ttk.Button(self.strip, image=photo, text=f"{index + 1} · {sign.prediction.class_name}",
                                compound="top", command=lambda i=index: self.select_sign(i))
            self.thumbnail_widgets.append(button)
            self.strip.create_window(x, 2, anchor="nw", window=button)
            x += max(65, button.winfo_reqwidth()) + 6
        self.strip.configure(scrollregion=(0, 0, x, 72))
        self.strip.xview_moveto(0)

    def select_at_pointer(self, event):
        if not self.signs or not self.preview_size:
            return
        width, height = self.preview_size
        x = (event.x - (self.preview.winfo_width() - width) / 2) * self.scene.shape[1] / width
        y = (event.y - (self.preview.winfo_height() - height) / 2) * self.scene.shape[0] / height
        matches = []
        for index, sign in enumerate(self.signs):
            left, top, right, bottom = sign.box
            if left <= x < right and top <= y < bottom:
                matches.append(((right - left) * (bottom - top), index))
        if matches:
            self.select_sign(min(matches)[1])

    def select_sign(self, index):
        if self.future or self.scene_future:
            return
        sign = self.signs[index]
        left, top, right, bottom = sign.box
        self.selected_sign = index
        for i, button in enumerate(self.thumbnail_widgets):
            button.configure(style="Primary.TButton" if i == index else "TButton")
        self.image = self.scene[top:bottom, left:right].copy()
        self.reset()
        self.display_prediction(sign.prediction, sign.assessment)
        self.status.set(f"Znak {index + 1} z {len(self.signs)} · pewność detekcji YOLO {sign.confidence:.1%}")

    def reset(self):
        if self.image is None or self.future is not None:
            return
        self.clear_classification()
        defaults = asdict(EditSettings())
        if self.edit_job is not None:
            self.root.after_cancel(self.edit_job)
            self.edit_job = None
        self.resetting = True
        for key, var in self.variables.items():
            var.set(defaults[key])
        self.denoise.set("Wyłączone")
        self.clahe.set(False)
        self.resetting = False
        self.result = self.image.copy()
        self.applied_settings = EditSettings()
        self.last_observed_settings = self.applied_settings
        self.render_preview()
        self.status.set("Przywrócono oryginał i ustawienia początkowe.")
        self.set_busy(False)

    def apply(self):
        if self.edit_job is not None:
            self.root.after_cancel(self.edit_job)
            self.edit_job = None
        if self.image is None or self.future is not None:
            return
        self.pending_settings = self.settings()
        self.status.set("Przetwarzanie…")
        self.set_busy(True)
        self.future = self.executor.submit(apply_adjustments, self.image, self.pending_settings)
        self.root.after(50, self.poll_result)

    def poll_result(self):
        if not self.future.done():
            self.root.after(50, self.poll_result)
            return
        future, self.future = self.future, None
        # Pomiń stary wynik, jeśli w trakcie obliczeń przesunięto suwaki.
        if self.settings() != self.pending_settings:
            try:
                future.result()
            except Exception:
                pass
            self.apply()
            return
        try:
            result = future.result()
            self.result = result
            self.applied_settings = self.pending_settings
            self.render_preview()
            self.status.set("Zmiany zastosowane. Możesz zapisać wynik wraz z parametrami.")
        except Exception as error:
            self.status.set("Przetwarzanie nie powiodło się.")
            messagebox.showerror("Błąd przetwarzania", str(error), parent=self.root)
        self.set_busy(False)

    def schedule_preview(self, event=None):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(120, self.render_preview)

    def render_preview(self):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
            self.resize_job = None
        scene_mode = self.mode.get() == "Całe zdjęcie"
        detail = self.heatmap if self.show_heat.get() and self.heatmap is not None else self.result
        image = self.scene if scene_mode else detail
        if scene_mode and self.result is not None:
            crop = make_preview(detail, 220, 100, enlarge=True)
            self.crop_photo = tk.PhotoImage(data=cv2.imencode(".png", crop)[1].tobytes())
            self.crop_preview.configure(image=self.crop_photo, text="")
        if image is None:
            return
        preview = make_preview(image, max(1, self.preview.winfo_width() - 12),
                               max(1, self.preview.winfo_height() - 12))
        self.preview_size = preview.shape[1], preview.shape[0]
        if scene_mode and self.signs:
            preview = preview.copy()
            scale_x = preview.shape[1] / image.shape[1]
            scale_y = preview.shape[0] / image.shape[0]
            for index, sign in enumerate(self.signs):
                left, top, right, bottom = sign.box
                start = round(left * scale_x), round(top * scale_y)
                end = round(right * scale_x), round(bottom * scale_y)
                color = (90, 230, 120) if index == self.selected_sign else (255, 190, 40)
                cv2.rectangle(preview, start, end, color, 2)
                cv2.putText(preview, str(index + 1), (start[0], max(16, start[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        success, encoded = cv2.imencode(".png", preview)
        if not success:
            raise ValueError("Nie można przygotować podglądu.")
        self.photo = tk.PhotoImage(master=self.root, data=encoded.tobytes(), format="png")
        self.preview.configure(image=self.photo, text="")

    def save(self):
        if self.result is None or self.future is not None or self.settings() != self.applied_settings:
            return
        selected = filedialog.asksaveasfilename(parent=self.root, title="Zapisz wynik i parametry",
            defaultextension=".png", initialfile=f"{self.source_path.stem}_edited.png",
            filetypes=[("Obraz PNG", "*.png")], confirmoverwrite=False)
        if not selected:
            return
        path = Path(selected).with_suffix(".png")
        metadata_path = path.with_suffix(".json")
        if self.source_path.resolve() in (path.resolve(), metadata_path.resolve()):
            messagebox.showerror("Błąd zapisu",
                                "Wybierz inną nazwę — oryginał musi pozostać bez zmian.",
                                parent=self.root)
            return
        if (path.exists() or metadata_path.exists()) and not messagebox.askyesno(
                "Potwierdzenie zapisu", "Plik PNG lub JSON już istnieje. Nadpisać istniejące pliki tej pary?",
                parent=self.root):
            return
        metadata = experiment_metadata(self.source_path.name, self.source_sha256,
                                       self.result, self.applied_settings)
        if self.selected_sign is not None:
            metadata["source_box_xyxy"] = self.signs[self.selected_sign].box
        try:
            save_experiment(path, self.result, metadata)
        except (OSError, ValueError, cv2.error) as error:
            self.status.set("Zapis nie został ukończony.")
            messagebox.showerror("Błąd zapisu", str(error), parent=self.root)
            return
        self.status.set(f"Zapisano: {path.name} i {metadata_path.name}")

    def close(self):
        for job in (self.heat_job, self.scene_job, self.edit_job, self.resize_job, self.classification_job):
            if job is not None:
                self.root.after_cancel(job)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.classification_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    ImageViewer(window)
    window.mainloop()
