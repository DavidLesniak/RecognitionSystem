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

from ui_icons import icon
from PIL import Image, ImageDraw, ImageFilter, ImageTk
from dashboard import Surface, Dashboard, card, label, performance, CARD, TILE, LINE, DIM, BLUE
from metric_help import HelpButton
from heatmap_view import heat_colors, overlay_heat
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
NO_PREDICTION = "Wczytaj zdjęcie, a następnie kliknij „Rozpoznaj znaki”."
SIGN_LABELS_PATH = V3_MODEL.with_name("etykiety_znaki.csv")
WORKSPACE = "#080f1b"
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


class DecisionPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=CARD)
        self.banner = Surface(self, bg=CARD, height=110)
        self.banner.pack(fill="x")
        self.banner.bind("<Configure>", self.draw_verdict)
        score = tk.Frame(self, bg=CARD)
        score.pack(fill="x", pady=(20, 3))
        label(score,"Pewność modelu",11,bold=True).pack(side="left")
        HelpButton(score, "Pewność modelu", background=CARD).pack(side="left", padx=4)
        self.value = label(score, "", 19, bold=True)
        self.value.pack(side="right")
        self.bar = tk.Canvas(self,height=9,bg=CARD,highlightthickness=0)
        self.confidence = 0
        self.bar.bind("<Configure>",self.draw_bar)
        self.bar.pack(fill="x", pady=(4, 9))
        tk.Frame(self, bg=LINE, height=1).pack(fill="x", pady=(10, 11))
        metrics = tk.Frame(self, bg=CARD)
        metrics.pack(fill="x")
        self.metric_values = []
        for i, title in enumerate(("Margines", "Entropia")):
            metrics.columnconfigure(i, weight=1, uniform="score")
            col = tk.Frame(metrics, bg=CARD)
            col.grid(row=0,column=i,sticky="ew")
            heading = tk.Frame(col, bg=CARD)
            heading.pack(anchor="w")
            label(heading,title,10,DIM).pack(side="left")
            HelpButton(heading, title, background=CARD).pack(side="left", padx=4)
            val = label(col,"—",15,bold=True)
            val.pack(anchor="w")
            self.metric_values.append(val)
        self.detail = label(self, "", 10, DIM, justify="left")
        self.detail.pack(fill="x", pady=(4, 0))
        self.bind("<Configure>", lambda e: self.detail.configure(wraplength=max(80,e.width-4)))
        self.show_message(NO_PREDICTION)

    def draw_bar(self, event=None):
        bar = self.bar
        bar.delete("all")
        w = max(9,bar.winfo_width()-5)
        bar.create_line(5,5,w,5,width=8,capstyle="round",fill=TILE)
        if self.confidence:
            bar.create_line(5,5,5+(w-5)*self.confidence,5,width=8,capstyle="round",fill=self.banner.edge)

    def paint(self, bg, fg, heading, subtitle):
        self.banner.top, self.banner.bottom, self.banner.edge = bg, {
            "#1b7958":"#114e40", "#59421b":"#382b21", "#612d38":"#382237"}.get(bg,TILE), fg
        self.banner_text = (fg, heading, subtitle)
        self.draw_verdict()

    def draw_verdict(self, event=None):
        c = self.banner
        c.render()
        c.delete("copy")
        fg, heading, subtitle = self.banner_text
        symbol = {"#1b7958":"✓", "#59421b":"!", "#612d38":"×"}.get(c.top, "·")
        c.create_oval(14,33,53,72,fill=fg,outline="",tags="copy")
        c.create_text(34,52,text=symbol,fill=c.bottom,font=("Segoe UI",19,"bold"),tags="copy")
        title = heading.split("   ·   ")[0] if c.winfo_width() < 295 else heading
        c.create_text(66,24,text=title,anchor="nw",fill="white",font=("Segoe UI",13,"bold"),tags="copy")
        c.create_text(66,50,text=subtitle,anchor="nw",width=max(80,c.winfo_width()-77),
                      fill="white",font=("Segoe UI",11),tags="copy")

    def show_message(self, message, heading="Oczekiwanie na wynik"):
        self.paint(TILE, BLUE, heading, message)
        self.value.configure(text="—")
        self.confidence = 0
        self.draw_bar()
        for val in self.metric_values:
            val.configure(text="—")
        self.detail.configure(text="")

    def show_result(self, prediction, assessment, class_names, sign_labels, *, closeup=False):
        code = prediction.class_name
        verdict = assessment["decision"]
        bg, fg = {"ACCEPT": ("#1b7958", "#55e69f"), "WARN": ("#59421b", "#ffdc85"),
                  "REJECT": ("#612d38", "#ffa9b4")}[verdict]
        self.paint(bg, fg, verdict + "   ·   " + {"ACCEPT":"Zaakceptowano","WARN":"Ostrzeżenie",
                   "REJECT":"Odrzucono"}[verdict], code + "   " + sign_labels.get(code, ""))
        self.value.configure(text=f"{prediction.confidence:.1%}".replace(".", ","))
        self.confidence = prediction.confidence
        self.draw_bar()
        self.metric_values[0].configure(text=f'{assessment["margin"]*100:.1f} p.p.'.replace(".", ",", 1))
        self.metric_values[1].configure(text=f'{assessment["entropy"]:.3f}'.replace(".", ","))
        text = ""
        if verdict != "ACCEPT":
            runner = sorted(range(len(class_names)), key=prediction.probabilities.__getitem__, reverse=True)[1]
            code = class_names[runner]
            text = f"Drugi wynik   {code} · {sign_labels.get(code, '')} ({prediction.probabilities[runner]:.1%})"
        if closeup:
            text = "Zbliżenie · CNN ocenił cały kadr. YOLO nie wskazał ramki." + ("\n" + text if text else "")
        self.detail.configure(text=text)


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
        self.resize_job = None
        self.edit_job = None
        self.resetting = False
        self.last_observed_settings = None
        root.title("RecognitionSystem — rozpoznawanie znaków drogowych")
        root.geometry(f"{min(1500, root.winfo_screenwidth()-32)}x{min(840, root.winfo_screenheight()-88)}")
        root.minsize(900, 700)
        root.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(root)

        self.dashboard = Dashboard(root)
        review = self.dashboard.top
        image_card = card(review, "Zdjęcie", "photo", 0)
        self.open_button = ttk.Button(image_card.master, text="Wczytaj", image=icon(root,"folder",18),
                                      compound="left", command=self.choose_image)
        self.open_button.place(relx=1, x=-13, y=10, anchor="ne")
        panel = ttk.Frame(image_card)
        panel.pack(fill="both", expand=True)
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.preview = ttk.Label(panel, text="Nie wybrano zdjęcia", anchor="center", style="Preview.TLabel")
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind("<Configure>", self.schedule_preview)

        self.preview.bind("<Button-1>", self.select_at_pointer)
        self.carousel = tk.Frame(panel, bg=CARD)
        self.carousel.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.carousel.columnconfigure(1, weight=1)
        self.strip = tk.Canvas(self.carousel, height=68, highlightthickness=0, bd=0,
                               xscrollincrement=72, background=CARD)
        self.strip.grid(row=0, column=1, sticky="ew")
        self.arrows = []
        for column, direction, name in ((0,-1,"back"),(2,1,"next")):
            arrow = ttk.Button(self.carousel, image=icon(root,name,16), style="Thumb.TButton",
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

        sidebar = card(review, "Predykcja modelu", "prediction", 1, help_topic="Decyzja")
        details = performance(review)
        self.decision_panel = DecisionPanel(sidebar)
        self.decision_panel.pack(fill="x")
        self.show_heat = tk.BooleanVar()
        self.heat_button = ttk.Checkbutton(details, style="Heat.TCheckbutton", text="  Mapa Grad-CAM",
                                          variable=self.show_heat, command=self.toggle_heat, state="disabled")
        self.heat_button.pack(anchor="w")
        crop_slot = ttk.Frame(details, height=138)
        crop_slot.pack(fill="both", expand=True, pady=(4, 0))
        crop_slot.pack_propagate(False)
        self.heat_legend = ttk.Frame(crop_slot)
        scale = heat_colors(np.linspace(0, 1, 96, dtype=np.float32)[None, :], (96, 7))
        self.scale_photo = tk.PhotoImage(data=cv2.imencode(".png", scale)[1].tobytes())
        ttk.Label(self.heat_legend, text="Słaby", style="Muted.TLabel").pack(side="left")
        ttk.Label(self.heat_legend, image=self.scale_photo).pack(side="left", padx=5)
        ttk.Label(self.heat_legend, text="Silny", style="Muted.TLabel").pack(side="left")
        self.crop_preview = ttk.Label(crop_slot, anchor="center", justify="center", text="")
        self.crop_preview.pack(fill="both", expand=True)
        self.crop_preview.bind("<Configure>", self.schedule_preview)

        self.info = tk.StringVar(value="Wybierz zdjęcie, aby rozpocząć.")
        info_label = ttk.Label(sidebar, textvariable=self.info, wraplength=370, style="Muted.TLabel")
        self.info_label = info_label
        info_label.pack(fill="x", pady=(18, 8))
        self.filter_dialog = tk.Toplevel(root)
        self.filter_dialog.title("Filtry")
        self.filter_dialog.withdraw()
        self.filter_dialog.transient(root)
        self.filter_dialog.protocol("WM_DELETE_WINDOW", self.filter_dialog.withdraw)
        controls = ttk.Frame(self.filter_dialog, padding=16)
        controls.pack(fill="both", expand=True)
        self.filter_dialog.geometry("410x310")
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
        actions = self.dashboard.tools
        buttons = ttk.Frame(actions)
        buttons.pack(fill="x")
        self.classify_button = ttk.Button(buttons, text="Rozpoznaj znaki",
                                         command=self.start_classification, style="Primary.TButton")
        self.reset_button = ttk.Button(buttons, text="Przywróć oryginał", command=self.reset)
        self.save_button = ttk.Button(buttons, text="Zapisz wynik", command=self.save)
        self.filter_toggle = ttk.Button(buttons, text="Filtry", command=self.toggle_filters)
        for i, (button, glyph) in enumerate(((self.classify_button, "detect"), (self.filter_toggle, "filters"),
                                             (self.save_button, "save"), (self.reset_button, "reset"))):
            button.configure(image=icon(root,glyph,21), compound="left")
            button.grid(row=i//2,column=i%2,sticky="nsew",padx=2,pady=2)
            buttons.columnconfigure(i%2, weight=1, uniform="tools")
        buttons.pack_configure(fill="both", expand=True)
        for row in range(2):
            buttons.rowconfigure(row, weight=1)
        self.status = tk.StringVar(value="Gotowe.")
        status_label = ttk.Label(sidebar, textvariable=self.status, style="Muted.TLabel")
        status_label.pack(fill="x")
        sidebar.bind("<Configure>", lambda e: [w.configure(wraplength=max(90,e.width-28))
                                               for w in (info_label,status_label)])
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
            self.classifier = ClassifierAdapter.from_v3()
        prediction = self.classifier.predict(image)
        assessment = evaluate_prediction(prediction.probabilities)
        return prediction, assessment

    def start_classification(self):
        if not self.can_classify():
            return
        image = self.result
        self.clear_classification()
        if self.selected_sign is None:
            self.decision_panel.show_message("Trwa analiza zdjęcia…")
            self.status.set("")
            self.scene_future = self.classification_executor.submit(
                self.scene_analyzer.analyze, image, self.classify_image)
            self.set_busy(True)
            self.scene_job = self.root.after(60, self.finish_scene, image)
            return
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
        self.info.set(f"Plik: {self.source_path.name}  |  Wymiary: {width} × {height} px")
        self.scene = self.scene_settings = None
        self.signs = []
        self.selected_sign = None
        self.refresh_strip()
        self.image = image
        self.reset()
        self.status.set("")

    def finish_scene(self, image):
        if not self.scene_future.done():
            self.scene_job = self.root.after(60, self.finish_scene, image)
            return
        future, self.scene_future = self.scene_future, None
        self.scene_job = None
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
            self.decision_panel.show_message("Nie znaleziono znaku na tym zdjęciu.", "Brak rozpoznania")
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
        self.select_sign(0)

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
        if not self.signs:
            return
        self.carousel.grid()
        x = 0
        for index, sign in enumerate(self.signs):
            left, top, right, bottom = sign.box
            crop = make_preview(self.scene[top:bottom, left:right], 65, 40, enlarge=True)
            photo = tk.PhotoImage(data=cv2.imencode(".png", crop)[1].tobytes())
            self.thumb_photos.append(photo)
            button = ttk.Button(self.strip, image=photo, text=sign.prediction.class_name,
                                style="Thumb.TButton", compound="top", command=lambda i=index: self.select_sign(i))
            self.thumbnail_widgets.append(button)
            button.bind("<MouseWheel>", self.scroll_wheel)
            button.bind("<FocusIn>", lambda event, i=index: self.reveal_thumbnail(i))
            self.strip.create_window(x, 2, anchor="nw", width=68, height=62, window=button)
            x += 72
        self.strip.configure(scrollregion=(0, 0, x, 68))
        self.strip.xview_moveto(0)

    def scroll_wheel(self, event):
        if event.delta:
            self.strip.xview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def reveal_thumbnail(self, index):
        left = self.strip.canvasx(0)
        right = left + self.strip.winfo_width()
        start = index * 72
        if start < left or start + 68 > right:
            origin = start if start < left else start + 72 - self.strip.winfo_width()
            self.strip.xview_moveto(max(0, origin) / (72 * len(self.signs)))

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
            button.configure(style="Selected.Thumb.TButton" if i == index else "Thumb.TButton")
        self.reveal_thumbnail(index)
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

    def render_crop(self, heat, has_signal):
        if has_signal and not self.heat_legend.winfo_manager():
            self.heat_legend.pack(side="bottom", before=self.crop_preview)
        elif not has_signal and self.heat_legend.winfo_manager():
            self.heat_legend.pack_forget()
        width = max(1, self.crop_preview.winfo_width() - 4)
        height = max(1, self.crop_preview.winfo_height() - 4)
        if self.show_heat.get() and not has_signal:
            message = ("Obliczanie mapy Grad-CAM…" if heat is None else
                       f"Brak dodatniego sygnału Grad-CAM dla klasy {self.current_prediction.class_name}.")
            self.crop_preview.configure(image="", text=message, wraplength=width)
            return
        if self.result is None or (not self.signs and self.current_prediction is None):
            self.crop_preview.configure(image="", text="")
            return
        if has_signal:
            h, w = self.result.shape[:2]
            scale = min(width / w, height / h)
            crop = heat_colors(heat, (max(1, round(w * scale)), max(1, round(h * scale))))
        else:
            crop = make_preview(self.result, min(260, width), min(132, height), enlarge=True)
        self.crop_photo = tk.PhotoImage(data=cv2.imencode(".png", crop)[1].tobytes())
        self.crop_preview.configure(image=self.crop_photo, text="")

    def render_preview(self):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
            self.resize_job = None
        heat = self.heatmap if self.show_heat.get() else None
        has_signal = heat is not None and heat.any()
        self.render_crop(heat, has_signal)
        image = self.scene if self.signs else self.result
        if image is None:
            return
        preview = make_preview(image, max(1, self.preview.winfo_width() - 4),
                               max(1, self.preview.winfo_height() - 4), enlarge=True)
        self.preview_size = preview.shape[1], preview.shape[0]
        if self.signs:
            preview = preview.copy()
            scale_x = preview.shape[1] / image.shape[1]
            scale_y = preview.shape[0] / image.shape[0]
            if has_signal:
                # CNN analizował wybrany wycinek, także po ewentualnej edycji filtrami.
                left, top, right, bottom = self.signs[self.selected_sign].box
                x1, y1 = round(left * scale_x), round(top * scale_y)
                x2, y2 = round(right * scale_x), round(bottom * scale_y)
                if x2 > x1 and y2 > y1:
                    crop = cv2.resize(self.result, (x2-x1, y2-y1))
                    preview[y1:y2, x1:x2] = overlay_heat(crop, heat)
            for index, sign in enumerate(self.signs):
                left, top, right, bottom = sign.box
                start = round(left * scale_x), round(top * scale_y)
                end = round(right * scale_x), round(bottom * scale_y)
                color = (90, 230, 120) if index == self.selected_sign else (255, 190, 40)
                cv2.rectangle(preview, start, end, color, 2)
                cv2.putText(preview, str(index + 1), (start[0], max(16, start[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        elif has_signal:
            preview = overlay_heat(preview, heat)
        width, height = max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())
        foreground = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        # Zachowujemy proporcje i środek zdjęcia, także przy przeliczaniu klikniętej ramki.
        matte = foreground.resize((32,32), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(4))
        matte = Image.blend(Image.new("RGB", matte.size, "#0c1626"), matte, 0.12)
        display = matte.resize((width,height), Image.Resampling.BILINEAR)
        display.paste(foreground, ((width-foreground.width)//2, (height-foreground.height)//2))
        mask = Image.new("L", display.size)
        ImageDraw.Draw(mask).rounded_rectangle((0,0,width-1,height-1), radius=9, fill=255)
        display.putalpha(mask)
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
