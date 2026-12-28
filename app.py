"""Wybór, edycja i klasyfikacja zdjęć."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from ui_display import enable_native_dpi, pixels
from ui_icons import button_icon
from PIL import Image, ImageFilter, ImageTk
from dashboard import Dashboard, label, round_preview, BG, CARD, LINE, DIM
from metric_help import HelpButton
from heatmap_view import heat_colors, overlay_heat
from scene_analysis import SceneAnalyzer
from version import VERSION
from classifier_adapter import ClassifierAdapter, V7_MODEL, load_sign_labels
from image_processing import EditSettings, apply_adjustments, experiment_metadata, save_experiment
from prediction_assessment import evaluate_prediction


DECISION_COLORS = {
    "ACCEPT": ("#213c33", "#8ce1b3"),
    "WARN": ("#413728", "#f0ca82"),
    "REJECT": ("#402c32", "#ffafb4"),
}
NO_PREDICTION = "Wczytaj zdjęcie, a następnie kliknij „Rozpoznaj znaki”."
SIGN_LABELS_PATH = V7_MODEL.with_name("etykiety_znaki.csv")
WORKSPACE = BG
SURFACE = CARD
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


def configure_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background=WORKSPACE)
    style.configure(".", font=("Segoe UI", 10))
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
    # Rozmiar ruchomego segmentu musi być jawny także w krótkim, cienkim pasku.
    root.analysis_pulse = tk.PhotoImage(master=root, width=pixels(root, 62), height=pixels(root, 5))
    root.analysis_pulse.put("#68baff", to=(0, 0, root.analysis_pulse.width(), root.analysis_pulse.height()))
    style.element_create("Analysis.Horizontal.Progressbar.pbar", "image", root.analysis_pulse)
    style.layout("Analysis.Horizontal.TProgressbar", [
        ("Horizontal.Progressbar.trough", {"sticky": "nsew", "children": [
            ("Analysis.Horizontal.Progressbar.pbar", {"side": "left", "sticky": "ns"})]})
    ])
    style.configure("Analysis.Horizontal.TProgressbar", troughcolor="#203247", bordercolor="#203247",
                    borderwidth=0, padding=0)
    # Kształt i kolor po najechaniu rysuje zaokrąglony obraz przycisku.
    style.map("TButton", background=[("disabled", SURFACE), ("pressed", SURFACE), ("active", SURFACE)],
              foreground=[("disabled", "#6e7f95")])



class DecisionPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=CARD)
        header = tk.Frame(self, bg=CARD)
        header.pack(fill="x")
        label(header, "Wynik rozpoznania", 10, DIM).pack(side="left")
        HelpButton(header, "Decyzja", background=CARD).pack(side="left", padx=4)
        self.badge_size = (pixels(header, 76), pixels(header, 26))
        self.badge = tk.Canvas(header, bg=CARD, width=self.badge_size[0], height=self.badge_size[1],
                               bd=0, highlightthickness=0)
        self.badge.pack(side="right")
        self.title = label(self, "", 20, bold=True, justify="left", wraplength=265)
        self.title.pack(fill="x", pady=(1, 0))
        self.description = label(self, "", 10, DIM, justify="left", wraplength=265)
        self.description.pack(fill="x")

        self.metric_values = []
        for topic in ("Pewność modelu", "Margines", "Entropia"):
            row = tk.Frame(self, bg=CARD)
            row.pack(fill="x", pady=(5, 0))
            label(row, topic, 10, DIM).pack(side="left")
            HelpButton(row, topic, background=CARD).pack(side="left", padx=4)
            value = label(row, "—", 11, bold=True)
            value.pack(side="right")
            self.metric_values.append(value)

        self.detail = label(self, "", 9, DIM, justify="left", wraplength=265)
        self.detail.pack(fill="x", pady=(6, 0))
        self.bind("<Configure>", self._wrap_labels)
        self.show_message(NO_PREDICTION)

    def _wrap_labels(self, event):
        for widget in (self.title, self.description, self.detail):
            widget.configure(wraplength=max(100, event.width-6))

    def show_message(self, message, heading="Oczekiwanie na wynik"):
        self.badge.delete("all")
        self.title.configure(text=heading, font=("Segoe UI", 13, "bold"))
        self.description.configure(text=message)
        self.detail.configure(text="")
        for value in self.metric_values:
            value.configure(text="—")

    def show_result(self, prediction, assessment, class_names, sign_labels, *, closeup=False):
        code = prediction.class_name
        name, _, description = sign_labels.get(code, "").partition(" – ")
        self.title.configure(text=f"{code} · {name}" if name else code, font=("Segoe UI", 19, "bold"))
        self.description.configure(text=description[:1].upper() + description[1:])
        verdict = assessment["decision"]
        bg, fg = DECISION_COLORS[verdict]
        self.badge.delete("all")
        width, height = self.badge_size
        plate = Image.new("RGB", self.badge_size, bg)
        round_preview(plate, height // 2, CARD)
        self.badge_photo = ImageTk.PhotoImage(plate, master=self.badge)
        self.badge.create_image(0, 0, image=self.badge_photo, anchor="nw")
        self.badge.create_text(width // 2, height // 2, text=verdict, fill=fg, font=("Segoe UI", 9, "bold"))
        for widget, value in zip(self.metric_values, (
                f"{prediction.confidence:.1%}", f'{assessment["margin"]*100:.1f} p.p.', f'{assessment["entropy"]:.3f}')):
            widget.configure(text=value.replace(".", ",", 1))
        details = []
        if verdict != "ACCEPT":
            runner = sorted(range(len(class_names)), key=prediction.probabilities.__getitem__, reverse=True)[1]
            code = class_names[runner]
            probability = f"{prediction.probabilities[runner]:.1%}".replace(".", ",")
            details.append(f"Drugi wynik: {code} · {sign_labels.get(code, code)} ({probability})")
        if closeup:
            details.append("Zbliżenie · CNN ocenił cały kadr.")
        self.detail.configure(text="\n".join(details))


class ImageViewer:
    def __init__(self, root, *, history_path=None):
        self.root = root
        self.image = self.result = self.source_path = self.applied_settings = None
        self.source_sha256 = None
        self.heatmap = None
        self.heat_future = None
        self.heat_job = None
        self.current_prediction = None
        self.scene = None
        self.original_image = None
        self.scene_settings = None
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
        self.analysis_progress_running = False
        self.resize_job = None
        self.edit_job = None
        self.resetting = False
        self.last_observed_settings = None
        root.title(f"RecognitionSystem {VERSION} — rozpoznawanie znaków drogowych")
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width = min(screen_w - 24, 1360, max(900, round(screen_w * 0.71)))
        height = min(screen_h - 76, 900, max(680, round(screen_h * 0.83)))
        root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{max(0, (screen_h - height - 52) // 2)}")
        root.minsize(min(900, width), min(640, height))
        root.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(root)

        self.dashboard = Dashboard(root, history_path=history_path)
        image_card = self.dashboard.image_panel
        photo_header = tk.Frame(image_card, bg=CARD)
        photo_header.pack(fill="x", pady=(0, 10))
        label(photo_header, "Zdjęcie", 14, bold=True).pack(side="left")
        self.open_button = ttk.Button(photo_header, text="Wczytaj zdjęcie", image=button_icon(root, "folder", 17),
                                      compound="left", command=self.choose_image)
        self.open_button.pack(side="right")
        self.show_boxes = tk.BooleanVar(value=True)
        self.box_toggle = ttk.Checkbutton(photo_header, text="Ramki znaków", variable=self.show_boxes,
                                         style="Heat.TCheckbutton", command=self.render_preview)
        self.info = tk.StringVar()
        self.status = tk.StringVar()
        caption = tk.Frame(image_card, bg=CARD)
        caption.pack(side="bottom", fill="x", pady=(8, 0))
        info_label = label(caption, "", 9, DIM, textvariable=self.info, justify="left")
        info_label.pack(anchor="w", fill="x")
        status_label = label(caption, "", 9, DIM, textvariable=self.status, justify="left")
        status_label.pack(anchor="w", fill="x")
        caption.bind("<Configure>", lambda e: [item.configure(wraplength=max(100, e.width-4))
                                              for item in (info_label, status_label)])
        panel = ttk.Frame(image_card)
        panel.pack(fill="both", expand=True)
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.preview = ttk.Label(panel, text="Nie wybrano zdjęcia", anchor="center", style="Preview.TLabel")
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind("<Configure>", self.schedule_preview)

        self.preview.bind("<Button-1>", self.select_at_pointer)
        self.heat_legend = tk.Frame(self.preview, bg="#111c2c", padx=8, pady=3,
                                    highlightbackground="#394c61", highlightthickness=1)
        scale = heat_colors(np.linspace(0, 1, 84, dtype=np.float32)[None, :], (84, 6))
        self.scale_photo = tk.PhotoImage(data=cv2.imencode(".png", scale)[1].tobytes())
        label(self.heat_legend, "Słaby", 9).pack(side="left")
        tk.Label(self.heat_legend, image=self.scale_photo, bd=0, bg=self.heat_legend["bg"]).pack(side="left", padx=5)
        label(self.heat_legend, "Silny", 9).pack(side="left")
        self.heat_note = tk.Label(self.preview, bg="#111c2c", fg=INK, font=("Segoe UI", 9),
                                  padx=8, pady=4, justify="left")
        for widget in (self.heat_note, self.heat_legend, *self.heat_legend.winfo_children()):
            widget.bind("<Button-1>", self.select_at_pointer)
        self.carousel = tk.Frame(panel, bg=CARD)
        self.carousel.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.carousel.columnconfigure(1, weight=1)
        self.thumb_width = pixels(root, 68)
        self.thumb_step = self.thumb_width + pixels(root, 4)
        self.strip = tk.Canvas(self.carousel, height=pixels(root, 68), highlightthickness=0, bd=0,
                              xscrollincrement=self.thumb_step, background=CARD)
        self.strip.grid(row=0, column=1, sticky="ew")
        self.arrows = []
        for column, direction, name in ((0,-1,"back"),(2,1,"next")):
            arrow = ttk.Button(self.carousel, image=button_icon(root,name,16), style="Thumb.TButton",
                               command=lambda d=direction:self.strip.xview_scroll(d,"units"))
            arrow.grid(row=0, column=column, sticky="ns", padx=2)
            self.arrows.append(arrow)
        def scroll_thumbnails(first, last):
            for arrow, available in zip(self.arrows,(float(first)>0.001,float(last)<0.999)):
                arrow.configure(state="normal" if available else "disabled")
        self.strip.configure(xscrollcommand=scroll_thumbnails)
        self.strip.bind("<MouseWheel>", self.scroll_wheel)
        self.thumb_photos = []
        self.thumbnail_widgets = []
        self.preview_size = None
        self.refresh_strip()

        self.show_heat = tk.BooleanVar()
        self.filter_dialog = tk.Toplevel(root)
        self.filter_dialog.title("Filtry")
        self.filter_dialog.withdraw()
        self.filter_dialog.transient(root)
        self.filter_dialog.protocol("WM_DELETE_WINDOW", self.filter_dialog.withdraw)
        controls = ttk.Frame(self.filter_dialog, padding=16)
        controls.pack(fill="both", expand=True)
        self.filter_dialog.geometry(f"{pixels(root, 410)}x{pixels(root, 310)}")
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
        actions = self.dashboard.analysis_panel
        actions.columnconfigure(0, weight=1)
        self.decision_panel = DecisionPanel(actions)
        self.decision_panel.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Frame(actions, bg=LINE, height=1).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 9))

        self.filter_toggle = ttk.Button(actions, text="Filtry obrazu", style="Tool.TButton", command=self.toggle_filters,
                                        image=button_icon(root, "filters", 18), compound="left")
        self.filter_toggle.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.heat_button = ttk.Checkbutton(actions, text="Mapa Grad-CAM", style="Heat.TCheckbutton",
                                          variable=self.show_heat, command=self.toggle_heat, state="disabled")
        self.heat_button.grid(row=3, column=0, sticky="ew", pady=(2, 0))
        HelpButton(actions, "Mapa Grad-CAM", background=CARD).grid(row=3, column=1, padx=(4, 0), pady=(2, 0))
        self.analysis_progress_slot = tk.Frame(actions, bg=CARD, height=pixels(root, 9))
        self.analysis_progress_slot.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        self.analysis_progress_slot.grid_propagate(False)
        self.analysis_progress = ttk.Progressbar(
            self.analysis_progress_slot, mode="indeterminate", style="Analysis.Horizontal.TProgressbar")

        footer = tk.Frame(image_card, bg=CARD)
        footer.pack(side="bottom", before=caption, fill="x", pady=(8, 0))
        for column in (0, 1):
            footer.columnconfigure(column, weight=1, uniform="output")
        self.classify_button = ttk.Button(footer, text="Rozpoznaj znaki", style="Primary.TButton",
                                          image=button_icon(root, "detect", 21, "#102f48"), compound="left",
                                          command=self.start_classification)
        self.classify_button.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.save_button = ttk.Button(footer, text="Zapisz wynik", style="Quiet.TButton", command=self.save,
                                      image=button_icon(root, "save", 16), compound="left")
        self.save_button.grid(row=1, column=0, sticky="ew", padx=(0, 3))
        self.reset_button = ttk.Button(footer, text="Przywróć oryginał", style="Quiet.TButton", command=self.reset,
                                       image=button_icon(root, "reset", 16), compound="left")
        self.reset_button.grid(row=1, column=1, sticky="ew", padx=(3, 0))
        self.set_busy(False)

    def toggle_filters(self):
        self.filter_dialog.deiconify()
        self.filter_dialog.lift()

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
            if self.signs and self.selected_sign is None:
                self.discard_scene()
            self.clear_classification()
            self.status.set("Aktualizowanie podglądu…")
            self.save_button.configure(state="disabled")
            if self.edit_job is not None:
                self.root.after_cancel(self.edit_job)
            self.edit_job = self.root.after(180, self.apply)
            self.update_classify_button()

    def set_busy(self, busy):
        busy = busy or self.scene_future is not None
        self.open_button.configure(state="disabled" if busy else "normal")
        enabled = self.image is not None
        for widget in self.widgets:
            widget.configure(state="normal" if enabled and self.scene_future is None else "disabled")
        self.combo.configure(state="readonly" if enabled else "disabled")
        self.reset_button.configure(state="normal" if enabled and not busy else "disabled")
        valid = enabled and not busy and self.edit_job is None and self.result is not None and self.settings() == self.applied_settings
        self.save_button.configure(state="normal" if valid else "disabled")
        self.update_classify_button()

    def start_analysis_progress(self):
        if self.analysis_progress_running:
            return
        self.analysis_progress.place(x=0, y=pixels(self.root, 2), relwidth=1, height=pixels(self.root, 5))
        self.analysis_progress.start(14)
        self.analysis_progress_running = True

    def stop_analysis_progress(self):
        if not self.analysis_progress_running:
            return
        self.analysis_progress.stop()
        self.analysis_progress.place_forget()
        self.analysis_progress_running = False

    def update_classify_button(self):
        available = self.can_classify()
        self.classify_button.configure(text="Klasyfikuj wycinek" if self.selected_sign is not None else "Rozpoznaj znaki",
                                       state="normal" if available else "disabled")

    def can_classify(self):
        return (self.image is not None and self.result is not None
                and self.future is None and self.edit_job is None
                and self.settings() == self.applied_settings
                and self.scene_future is None and self.classification_future is None)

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
        self.render_preview()

    def make_heat(self, image, prediction):
        from modul_weryfikacji.v3.grad_cam import grad_cam
        batch = self.classifier.prepare(image, self.classifier.image_size)
        index, _, heat = grad_cam(self.classifier.model, batch)
        if index != prediction.class_index:
            raise ValueError("Mapa dotyczy innej klasy niż wyświetlona.")
        if heat.ndim != 2 or not heat.size or not np.isfinite(heat).all():
            raise ValueError("Model zwrócił nieprawidłową mapę Grad-CAM.")
        return heat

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

    def display_prediction(self, prediction, assessment, *, closeup=False):
        self.current_prediction = prediction
        self.heat_button.configure(state="disabled" if self.heat_future else "normal")
        self.decision_panel.show_result(prediction, assessment, self.classifier.class_names,
                                        self.sign_labels, closeup=closeup)

    def clear_classification(self):
        self.stop_analysis_progress()
        self.current_prediction = self.heatmap = None
        self.show_heat.set(False)
        self.heat_button.configure(state="disabled")
        if self.result is not None:
            self.schedule_preview()
        action = "Klasyfikuj wycinek" if self.selected_sign is not None else "Rozpoznaj znaki"
        self.decision_panel.show_message(f"Kliknij „{action}”, aby zobaczyć wynik.")

    def classify_image(self, image):
        if self.classifier is None:
            self.sign_labels = load_sign_labels(SIGN_LABELS_PATH)
            self.classifier = ClassifierAdapter.from_v7()
        prediction = self.classifier.predict(image)
        assessment = evaluate_prediction(prediction.probabilities)
        return prediction, assessment

    def start_classification(self):
        if not self.can_classify():
            return
        image = self.result
        self.clear_classification()
        if self.selected_sign is None:
            self.discard_scene()
            self.decision_panel.show_message("Trwa analiza zdjęcia…")
            self.status.set("")
            self.scene_future = self.classification_executor.submit(
                self.scene_analyzer.analyze, image, self.classify_image)
            self.start_analysis_progress()
            self.set_busy(True)
            self.scene_job = self.root.after(60, self.finish_scene, image)
            return
        self.decision_panel.show_message("Klasyfikowanie…")
        self.classification_future = self.classification_executor.submit(self.classify_image, image)
        self.start_analysis_progress()
        self.update_classify_button()
        self.classification_job = self.root.after(50, self.poll_classification, image)

    def poll_classification(self, image):
        if not self.classification_future.done():
            self.classification_job = self.root.after(50, self.poll_classification, image)
            return
        future, self.classification_future = self.classification_future, None
        self.classification_job = None
        self.stop_analysis_progress()
        self.update_classify_button()
        if image is not self.result or not self.can_classify():
            return
        try:
            prediction, assessment = future.result()
        except Exception as error:
            self.decision_panel.show_message(f"Błąd klasyfikacji: {error}")
            return
        self.display_prediction(prediction, assessment)
        self.status.set("Zakończono klasyfikację zdjęcia.")
        self.record_prediction(image, prediction, assessment)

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
        self.source_path = Path(path)
        self.source_sha256 = hashlib.sha256(data).hexdigest()
        height, width = image.shape[:2]
        self.info.set(f"{self.source_path.name}   ·   {width} × {height} px")
        self.discard_scene()
        self.show_boxes.set(True)
        self.original_image = self.image = image
        self.reset()
        self.status.set("")

    def finish_scene(self, image):
        if not self.scene_future.done():
            self.scene_job = self.root.after(60, self.finish_scene, image)
            return
        future, self.scene_future = self.scene_future, None
        self.scene_job = None
        self.stop_analysis_progress()
        self.set_busy(self.future is not None)
        if image is not self.result or not self.can_classify():
            return
        try:
            signs = future.result()
        except Exception as error:
            self.decision_panel.show_message("Możesz ponowić analizę.", "Błąd analizy")
            self.status.set(str(error))
            return
        if not signs:
            self.decision_panel.show_message(
                "Brak ramki po analizie YOLO v3 i weryfikacji wyników v1. "
                "Zdjęcie nie spełniło kryteriów zbliżenia.", "Brak rozpoznania")
            return
        if signs[0].source == "closeup":
            sign = signs[0]
            self.display_prediction(sign.prediction, sign.assessment, closeup=True)
            self.record_prediction(image, sign.prediction, sign.assessment)
            self.render_preview()
            return

        self.scene = image
        self.scene_settings = self.applied_settings
        self.signs = signs
        self.refresh_strip()
        for sign in signs:
            x1, y1, x2, y2 = sign.box
            self.record_prediction(image[y1:y2, x1:x2], sign.prediction, sign.assessment)
        self.select_sign(None if len(signs) > 1 else 0)

    def discard_scene(self):
        self.scene = self.scene_settings = None
        self.signs = []
        self.selected_sign = None
        self.refresh_strip()

    def record_prediction(self, image, prediction, assessment):
        thumb = make_preview(image, 48, 36)
        self.dashboard.record(self.source_path.name, prediction, assessment,
                              image=cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))

    def refresh_strip(self):
        self.strip.delete("all")
        for button in self.thumbnail_widgets:
            button.destroy()
        self.thumbnail_widgets.clear()
        self.thumb_photos.clear()
        self.carousel.grid_remove()
        self.box_toggle.pack_forget()
        if not self.signs:
            return
        self.carousel.grid()
        x = 0
        for slot, sign in enumerate([None, *self.signs]):
            if sign is None:
                image, title, index = self.scene, "Całość", None
            else:
                left, top, right, bottom = sign.box
                image, title, index = self.scene[top:bottom, left:right], sign.prediction.class_name, slot - 1
            thumb = make_preview(image, pixels(self.root, 65), pixels(self.root, 40), enlarge=True)
            photo = tk.PhotoImage(data=cv2.imencode(".png", thumb)[1].tobytes())
            self.thumb_photos.append(photo)
            button = ttk.Button(self.strip, image=photo, text=title,
                                style="Thumb.TButton", compound="top", command=lambda i=index: self.select_sign(i))
            self.thumbnail_widgets.append(button)
            button.bind("<MouseWheel>", self.scroll_wheel)
            button.bind("<FocusIn>", lambda event, i=slot: self.reveal_thumbnail(i))
            self.strip.create_window(x, 2, anchor="nw", width=self.thumb_width, height=pixels(self.root, 62),
                                     window=button)
            x += self.thumb_step
        self.strip.configure(scrollregion=(0, 0, x, pixels(self.root, 68)))
        self.strip.xview_moveto(0)

    def scroll_wheel(self, event):
        if event.delta:
            self.strip.xview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def reveal_thumbnail(self, index):
        left = self.strip.canvasx(0)
        right = left + self.strip.winfo_width()
        start = index * self.thumb_step
        if start < left or start + self.thumb_width > right:
            origin = start if start < left else start + self.thumb_step - self.strip.winfo_width()
            self.strip.xview_moveto(max(0, origin) / (self.thumb_step * len(self.thumbnail_widgets)))

    def select_at_pointer(self, event):
        if not self.signs or self.selected_sign is not None or not self.show_boxes.get() or not self.preview_size:
            return
        width, height = self.preview_size
        local_x = event.x_root - self.preview.winfo_rootx()
        local_y = event.y_root - self.preview.winfo_rooty()
        x = (local_x - (self.preview.winfo_width() - width) / 2) * self.scene.shape[1] / width
        y = (local_y - (self.preview.winfo_height() - height) / 2) * self.scene.shape[0] / height
        matches = []
        for index, sign in enumerate(self.signs):
            left, top, right, bottom = sign.box
            if left <= x < right and top <= y < bottom:
                matches.append(((right - left) * (bottom - top), index))
        if matches:
            self.select_sign(min(matches)[1])

    def select_sign(self, index):
        if self.future or self.scene_future or self.classification_future:
            return
        self.selected_sign = index
        slot = 0 if index is None else index + 1
        for i, button in enumerate(self.thumbnail_widgets):
            button.configure(style="Selected.Thumb.TButton" if i == slot else "Thumb.TButton")
        self.reveal_thumbnail(slot)
        if index is None:
            self.box_toggle.pack(side="right", padx=(0, 8))
            original = self.original_image if self.original_image is not None else self.scene
            self.set_editor_image(original, self.scene, self.scene_settings or EditSettings())
            self.decision_panel.show_message("Wybierz miniaturę znaku, aby zobaczyć jego wynik.",
                                            f"Wykryte znaki: {len(self.signs)}")
            self.status.set("")
            return
        self.box_toggle.pack_forget()
        sign = self.signs[index]
        left, top, right, bottom = sign.box
        crop = self.scene[top:bottom, left:right].copy()
        self.set_editor_image(crop, crop, EditSettings())
        self.display_prediction(sign.prediction, sign.assessment)
        self.status.set(f"Wycinek {index + 1} z {len(self.signs)} · {right-left} × {bottom-top} px"
                        f" · YOLO {sign.detector_version} · pewność detekcji {sign.confidence:.1%}".replace(".", ","))

    def reset(self):
        if self.image is None or self.future is not None:
            return
        if self.signs and self.selected_sign is None:
            self.discard_scene()
        self.set_editor_image(self.image, self.image, EditSettings())
        self.status.set("Przywrócono oryginał i ustawienia początkowe.")

    def set_editor_image(self, image, result, settings):
        self.clear_classification()
        if self.edit_job is not None:
            self.root.after_cancel(self.edit_job)
            self.edit_job = None
        self.resetting = True
        for key, var in self.variables.items():
            var.set(getattr(settings, key))
        self.denoise.set({0: "Wyłączone", 3: "Słabe", 7: "Średnie", 10: "Mocne"}[settings.denoise])
        self.clahe.set(settings.clahe)
        self.resetting = False
        self.image, self.result = image, result
        self.applied_settings = self.last_observed_settings = settings
        self.render_preview()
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

    def show_heat_key(self, heat, has_signal):
        if has_signal:
            self.heat_note.place_forget()
            self.heat_legend.place(relx=1, rely=1, x=-8, y=-8, anchor="se")
        else:
            self.heat_legend.place_forget()
            if self.show_heat.get() and self.current_prediction is not None:
                message = ("Obliczanie mapy Grad-CAM…" if heat is None else
                           f"Rozpoznano {self.current_prediction.class_name}. W tej warstwie Grad-CAM "
                           "nie wskazał obszaru o dodatnim wpływie na wynik klasy.")
                self.heat_note.configure(text=message, wraplength=max(80, self.preview.winfo_width()-36))
                self.heat_note.place(relx=0.5, rely=1, y=-8, anchor="s")
            else:
                self.heat_note.place_forget()

    def render_preview(self):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
            self.resize_job = None
        heat = self.heatmap if self.show_heat.get() else None
        has_signal = heat is not None and heat.any()
        self.show_heat_key(heat, has_signal)
        image = self.result
        if image is None:
            return
        preview = make_preview(image, max(1, self.preview.winfo_width() - 4),
                               max(1, self.preview.winfo_height() - 4), enlarge=True)
        self.preview_size = preview.shape[1], preview.shape[0]
        if self.signs and self.selected_sign is None and self.show_boxes.get():
            preview = preview.copy()
            scale_x = preview.shape[1] / image.shape[1]
            scale_y = preview.shape[0] / image.shape[0]
            for index, sign in enumerate(self.signs):
                left, top, right, bottom = sign.box
                start = round(left * scale_x), round(top * scale_y)
                end = round(right * scale_x), round(bottom * scale_y)
                color = (255, 190, 40)
                cv2.rectangle(preview, start, end, color, 2, cv2.LINE_AA)
                cv2.putText(preview, str(index + 1), (start[0], max(16, start[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        elif has_signal:
            preview = overlay_heat(preview, heat)
        width, height = max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())
        foreground = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        # Zachowujemy proporcje i środek zdjęcia, także przy przeliczaniu klikniętej ramki.
        matte = foreground.resize((32,32), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(4))
        matte = Image.blend(Image.new("RGB", matte.size, "#0c1626"), matte, 0.12)
        display = matte.resize((width,height), Image.Resampling.BILINEAR)
        display.paste(foreground, ((width-foreground.width)//2, (height-foreground.height)//2))
        round_preview(display, pixels(self.preview, 9), "#101c2b")
        self.photo = ImageTk.PhotoImage(display, master=self.root)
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
            if self.scene_settings != EditSettings():
                metadata["settings_before_crop"] = asdict(self.scene_settings)
        try:
            save_experiment(path, self.result, metadata)
        except (OSError, ValueError, cv2.error) as error:
            self.status.set("Zapis nie został ukończony.")
            messagebox.showerror("Błąd zapisu", str(error), parent=self.root)
            return
        self.status.set(f"Zapisano: {path.name} i {metadata_path.name}")

    def close(self):
        self.stop_analysis_progress()
        for job in (self.heat_job, self.scene_job, self.edit_job, self.resize_job, self.classification_job):
            if job is not None:
                self.root.after_cancel(job)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.classification_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    enable_native_dpi()
    window = tk.Tk()
    ImageViewer(window)
    window.mainloop()
