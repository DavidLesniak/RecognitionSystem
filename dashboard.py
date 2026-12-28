"""Powierzchnie i nawigacja aplikacji RecognitionSystem."""
import sqlite3
import tkinter as tk
from tkinter import ttk
from functools import lru_cache
from PIL import Image, ImageDraw, ImageTk

from datetime import datetime
from history_view import HistoryTable
from recognition_history import RecognitionHistory
from ui_background import GradientCanvas, HEADER
from ui_display import pixels
from ui_icons import icon
from model_statistics import build_statistics

BG = "#101720"
CARD = "#172331"
TILE = "#243242"
LINE = "#2c3948"
TEXT = "#f3f6fa"
DIM = "#a9b8c9"
BLUE = "#68b3ff"


def _extend_center(image, width, height, inset):
    """Wydłuża środek tekstury, zachowując oryginalne rogi i krawędzie."""
    if image.size == (width, height):
        return image
    result = Image.new(image.mode, (width, height))
    def spans(source, target):
        if source == target:
            return [(0, source, 0, target)]
        return [(0, inset, 0, inset), (inset, source-inset, inset, target-inset),
                (source-inset, source, target-inset, target)]
    for left, right, x1, x2 in spans(image.width, width):
        for top, bottom, y1, y2 in spans(image.height, height):
            patch = image.crop((left, top, right, bottom))
            size = (x2-x1, y2-y1)
            if patch.size != size:
                patch = patch.resize(size, Image.Resampling.NEAREST)
            result.paste(patch, (x1, y1))
    return result


@lru_cache(maxsize=32)
def _rounded_masks(width, height, radius):
    # Wygładzanie jest potrzebne tylko w rogach i wzdłuż brzegu.
    scale = 4
    size = width * scale, height * scale
    bounds = (0, 0, size[0]-1, size[1]-1)
    alpha = Image.new("L", size)
    outline = Image.new("L", size)
    ImageDraw.Draw(alpha).rounded_rectangle(bounds, radius * scale, fill=255)
    ImageDraw.Draw(outline).rounded_rectangle(bounds, radius * scale, outline=255, width=scale)
    return (outline.resize((width, height), Image.Resampling.LANCZOS),
            alpha.resize((width, height), Image.Resampling.LANCZOS))


def round_preview(image, radius, background):
    """Wygładź cztery narożniki podglądu bez przeliczania całego zdjęcia."""
    side = min(radius + 3, image.width // 2, image.height // 2)
    if side <= 1:
        return
    _, mask = _rounded_masks(2 * side, 2 * side, min(radius, side))
    for x, u in ((0, 0), (image.width - side, side)):
        for y, v in ((0, 0), (image.height - side, side)):
            area = (x, y, x + side, y + side)
            corner = Image.new("RGB", (side, side), background)
            corner.paste(image.crop(area), mask=mask.crop((u, v, u + side, v + side)))
            image.paste(corner, (x, y))


def surface(width, height, radius, top, bottom, edge, *, header_height=None):
    """Antyaliasowane narożniki i pionowy gradient na przezroczystym tle."""
    width, height = max(2, width), max(2, height)
    # Boczny refleks stopniowo przechodzi w tę samą barwę, co wnętrze karty.
    high, low = rgb(top), rgb(bottom)
    gradient = Image.new("RGB", (2, 2))
    middle = tuple((a + 2*b)//3 for a,b in zip(high,low))
    gradient.putdata([high, middle, low, low])
    image = Image.new("RGBA", (width,height),bottom)
    band = min(height, header_height or height)
    image.paste(gradient.resize((width,band), Image.Resampling.BILINEAR), (0,0))
    inset = radius + 4  # zapas na sąsiednie piksele filtra Lanczos
    side = 2 * inset + 1
    outline, alpha = _rounded_masks(min(width, side), min(height, side), radius)
    image.paste(edge, (0, 0, width, height), _extend_center(outline, width, height, inset))
    image.putalpha(_extend_center(alpha, width, height, inset))
    return image


def rgb(color):
    return tuple(int(color[i:i+2], 16) for i in (1, 3, 5))


def install_buttons(root):
    style = ttk.Style(root)
    root.button_images = []
    for name, base, lower, border, pad in (
        ("TButton", "#2a3848", "#253342", "#364758", (11, 6)),
        ("Primary.TButton", "#8bc9ff", "#6db3fa", "#87c6ff", (12, 8)),
        ("Nav.TButton", "#182331", "#182331", "#182331", (11, 6)),
        ("Selected.Nav.TButton", "#2a4057", "#293e53", "#385571", (11, 6)),
        ("Thumb.TButton", "#1c293d", "#162236", "#2c3c52", (3, 2)),
        ("Selected.Thumb.TButton", "#174578", "#153453", "#4fc2ff", (3, 2)),
    ):
        states = []
        primary = name == "Primary.TButton"
        focus = ("#9ed0ff", "#76bbff", "#d0eaff") if primary else ("#2d4056", "#263748", BLUE)
        hover = ("#a5d6ff", "#88c4ff", "#c5e5ff") if primary else ("#324456", "#2b3b4e", "#475e75")
        radius = pixels(root, 10)
        inset = radius + 3
        for top, bottom, line in ((base, lower, border), ("#22303e", "#1f2c39", "#2c3b4b"), focus, hover):
            # Tk kafelkuje środek tekstury. Większy kafel ogranicza liczbę operacji rysowania.
            side = 2 * inset + 1
            shape = surface(side, side, radius, top, bottom, line)
            image = Image.new("RGB", shape.size, CARD)
            image.paste(shape, mask=shape.getchannel("A"))
            image = _extend_center(image, pixels(root, 104), pixels(root, 48), inset)
            photo = ImageTk.PhotoImage(image, master=root)
            root.button_images.append(photo)
            states.append(photo)
        element = name + ".rounded"
        style.element_create(element, "image", states[0], ("disabled", states[1]),
                             ("focus", states[2]), ("active", states[3]), border=inset,
                             width=pixels(root, 25), height=pixels(root, 25), padding=0, sticky="nsew")
        style.layout(name, [(element, {"sticky":"nsew", "children":[
            ("Button.padding", {"sticky":"nsew","children":[("Button.label", {"sticky":"nsew"})]})]})])
        style.configure(name, padding=pad, foreground=TEXT, background=CARD,
                        anchor="w" if "Nav" in name else "center",
                        font=("Segoe UI", 10, "normal" if name in ("TButton","Nav.TButton") else "bold"))
    style.configure("Primary.TButton", foreground="#0b2238", font=("Segoe UI", 11, "bold"))
    style.map("Primary.TButton", foreground=[("disabled", "#8191a1")])
    style.configure("Tool.TButton", anchor="w", padding=(11, 5))
    style.configure("Quiet.TButton", padding=(7, 4), font=("Segoe UI", 9))
    for name in ("Nav.TButton", "Selected.Nav.TButton"):
        style.configure(name, background="#182331")
        style.map(name, background=[("disabled", "#182331"), ("pressed", "#182331"),
                                    ("active", "#182331")])
    style.configure("Nav.TButton", foreground=DIM)
    style.configure("Selected.Nav.TButton", font=("Segoe UI", 10), foreground=TEXT)
    style.layout("Header.TButton", [
        ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})
    ])
    style.configure("Header.TButton", background=HEADER[-1], foreground=DIM,
                    font=("Segoe UI", 10), padding=(10, 5))
    style.map("Header.TButton", background=[("active", HEADER[-1]), ("pressed", HEADER[-1])],
              foreground=[("focus", BLUE), ("active", TEXT)])
    style.configure("Selected.Header.TButton", foreground=TEXT)


def install_heat_switch(root, style):
    images = []
    size = (pixels(root, 32), pixels(root, 18))
    for track, knob, x in (("#273a54", "#a9bbd1", 4), ("#174a76", "#64d4ff", 17),
                           ("#1e2b3e", "#536982", 4)):
        pic = Image.new("RGB", (128, 72), CARD)
        draw = ImageDraw.Draw(pic)
        draw.rounded_rectangle((0, 3, 127, 68), 32, fill=track)
        draw.ellipse((x*4, 14, x*4+43, 57), fill=knob)
        images.append(ImageTk.PhotoImage(pic.resize(size, Image.Resampling.LANCZOS), master=root))
    root.button_images.extend(images)
    style.element_create("Heat.switch","image",images[0],("disabled",images[2]),("selected",images[1]))
    style.layout("Heat.TCheckbutton",[("Checkbutton.padding",{"sticky":"ew","children":[
        ("Heat.switch",{"side":"right", "sticky": ""}),("Checkbutton.label",{"side":"left"})]})])
    style.configure("Heat.TCheckbutton",padding=(12,7),font=("Segoe UI",10))


def label(parent, text, size=10, color=TEXT, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"), **kw)


class Surface(tk.Canvas):
    RESIZE_DELAY_MS = 60

    def __init__(self, parent, **kwargs):
        super().__init__(parent, highlightthickness=0, bd=0, **kwargs)
        self.background_id = self.create_image(0, 0, anchor="nw")
        self._render_job = None
        self._render_key = None
        self.bind("<Configure>", self.render)

    def render(self, event=None):
        width, height = self.winfo_width(), self.winfo_height()
        if self._render_job is not None:
            self.after_cancel(self._render_job)
            self._render_job = None
        if min(width, height) < 3:
            return
        key = (width, height, self.top, self.bottom, self.edge)
        if key == self._render_key:
            return
        # Pierwszy render i nowy kolor werdyktu są widoczne od razu.
        if self._render_key is None or key[2:] != self._render_key[2:]:
            self._paint_surface(key)
        else:
            self._render_job = self.after(self.RESIZE_DELAY_MS, self._paint_surface, key)

    def _paint_surface(self, key):
        self._render_job = None
        width, height, top, bottom, edge = key
        radius = pixels(self, 18)
        image = surface(width, height, radius, top, bottom, edge,
                        header_height=getattr(self, "header_height", None))
        if isinstance(self.master, GradientCanvas):
            # Tk rysuje tło Canvas także tam, gdzie obraz zaokrąglonej karty jest przezroczysty.
            side = min(radius + 4, width, height)
            for x in (0, width - side):
                for y in (0, height - side):
                    corner = self.master.backdrop_region(self.winfo_x() + x, self.winfo_y() + y, side, side)
                    shape = image.crop((x, y, x + side, y + side))
                    corner.paste(shape, mask=shape.getchannel("A"))
                    image.paste(corner, (x, y))
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.itemconfigure(self.background_id, image=self.photo)
        self._render_key = key

    def destroy(self):
        if self._render_job is not None:
            self.after_cancel(self._render_job)
        super().destroy()


def panel(parent, *, inset=18):
    outer = Surface(parent, bg=BG, width=1, height=1)
    outer.top, outer.bottom, outer.edge = "#1b2937", CARD, "#293745"
    outer.header_height = 82
    content = tk.Frame(outer, bg=CARD)
    content.pack(fill="both", expand=True, padx=inset, pady=inset)
    return content


class Dashboard:
    def __init__(self, root, *, history_path=None):
        self.archive = RecognitionHistory(history_path)
        self.archive_before = None
        self.archive_error = ""
        self.active_page = None
        install_buttons(root)
        install_heat_switch(root, ttk.Style(root))
        topbar = tk.Frame(root, bg=HEADER[-1])
        topbar.pack(fill="x")
        header = GradientCanvas(topbar, HEADER, width=1, resampling=Image.Resampling.BILINEAR)
        header.pack(side="left", fill="both", expand=True)
        brand_x = pixels(root, 65)
        brand = header.create_text(brand_x, pixels(root, 10), text="RecognitionSystem", anchor="nw", fill=TEXT,
                                   font=("Segoe UI", 15, "bold"))
        models = header.create_text(brand_x + 1, header.bbox(brand)[3], text="CNN v7  /  YOLO v3  /  awaryjnie v1", anchor="nw",
                                    fill="#b5c8da", font=("Segoe UI", 9))
        height = header.bbox(models)[3] + pixels(root, 11)
        header.configure(height=height)
        header.create_image(pixels(root, 37), height//2, image=icon(root, "road", 35, BLUE))
        tabs = tk.Frame(topbar, bg=topbar["bg"])
        tabs.pack(side="right", padx=(0, 16))
        self.pages, self.buttons, self.tab_lines = {}, {}, {}
        for name, title in (("Główna", "Rozpoznawanie"), ("Statystyki", "Statystyki"), ("Historia", "Historia")):
            page = GradientCanvas(root, width=1, height=1)
            self.pages[name] = page
            tab = tk.Frame(tabs, bg=tabs["bg"])
            tab.pack(side="left", padx=(3, 0))
            btn = ttk.Button(tab, text=title, width=0, style="Header.TButton", command=lambda n=name: self.show(n))
            btn.pack()
            line = tk.Frame(tab, height=2, bg=tabs["bg"])
            line.pack(fill="x", padx=10)
            self.buttons[name] = btn
            self.tab_lines[name] = line

        self.top = self.pages["Główna"]
        self.top.columnconfigure(0, weight=3, uniform="workspace")
        self.top.columnconfigure(1, weight=2, uniform="workspace")
        self.top.rowconfigure(0, weight=1)
        self.top.rowconfigure(1, weight=2, minsize=160)

        self.image_panel = panel(self.top, inset=14)
        self.image_panel.master.pack_propagate(False)
        self.image_panel.master.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(14, 8), pady=12)
        self.analysis_panel = panel(self.top)
        self.analysis_panel.master.grid(row=0, column=1, sticky="nsew", padx=(2, 14), pady=(12, 0))
        history = self.history_panel = panel(self.top, inset=12)
        history.master.pack_propagate(False)
        history.master.grid(row=1, column=1, sticky="nsew", padx=(2, 14), pady=(10, 12))
        label(history, "Historia tej sesji", 12, bold=True).pack(anchor="w", pady=(0, 6))
        archive_page = self.pages["Historia"]
        bar = tk.Frame(archive_page, bg=CARD, padx=10, pady=5)
        bar.pack(side="bottom", fill="x", padx=14, pady=(0, 10))
        self.archive_notice = label(bar, "", 9, DIM)
        self.archive_notice.pack(side="left")
        self.older_button = ttk.Button(bar, text="Wczytaj starsze", command=lambda: self.load_archive(older=True))
        self.tables = []
        for index, host in enumerate((history, archive_page)):
            table = HistoryTable(host, compact=index == 0)
            table.pack(fill="both", expand=True, padx=14 if index else 0, pady=12 if index else 0)
            self.tables.append(table)

        self.show("Główna")

    def show(self, name):
        for key, page in self.pages.items():
            page.pack_forget()
            self.buttons[key].configure(style="Selected.Header.TButton" if key == name else "Header.TButton")
            self.tab_lines[key].configure(bg=BLUE if key == name else HEADER[-1])
        page = self.pages[name]
        page.pack(fill="both", expand=True)
        if name == "Statystyki" and not page.winfo_children():
            build_statistics(page)
        if name == "Historia" and self.active_page != name:
            self.load_archive()
        self.active_page = name

    def load_archive(self, *, older=False):
        table = self.tables[1]
        try:
            rows = self.archive.page(self.archive_before if older else None, limit=101)
        except (sqlite3.Error, OSError):
            self.archive_notice.configure(text="Nie udało się odczytać lokalnego archiwum.")
            return
        if not older:
            table.clear_records()
        for row_id, timestamp, filename, sign, score, verdict, thumbnail in rows[:100]:
            day, time = timestamp.split("T", 1)
            values = (filename, sign, f"{score:.1%}".replace(".", ","), verdict, time, day)
            table.insert_record(values, thumbnail, position="end")
            self.archive_before = row_id
        if len(rows) > 100:
            self.older_button.pack(side="right")
        else:
            self.older_button.pack_forget()
        self.archive_notice.configure(text=self.archive_error or (
            "Historia ze wszystkich sesji" if rows or older else "Brak zapisanych rozpoznań."))

    def record(self, filename, prediction, assessment, image=None):
        when = datetime.now()
        score = f"{prediction.confidence:.1%}".replace(".", ",")
        values = (filename, prediction.class_name, score, assessment["decision"], when.strftime("%H:%M:%S"))
        self.tables[0].insert_record(values, image=image)
        try:
            self.archive.append(when, filename, prediction.class_name, prediction.confidence,
                                assessment["decision"], image)
        except (sqlite3.Error, OSError):
            self.archive_error = "Część wyników tej sesji nie została zapisana na dysku."
            self.archive_notice.configure(text=self.archive_error)
            return
        if self.active_page == "Historia":
            self.tables[1].insert_record((*values, when.date().isoformat()), image=image)
            self.archive_notice.configure(text=self.archive_error or "Historia ze wszystkich sesji")
