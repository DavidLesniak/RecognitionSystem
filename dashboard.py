"""Powierzchnie i nawigacja aplikacji RecognitionSystem."""
import tkinter as tk
from tkinter import ttk
from functools import lru_cache
from PIL import Image, ImageDraw, ImageTk

from datetime import datetime
from history_view import HistoryTable
from metric_help import HelpButton
from ui_icons import icon
from model_statistics import build_statistics, read_matrix

BG = "#080f1b"
CARD = "#111c2d"
TILE = "#1b2a40"
LINE = "#22334b"
TEXT = "#eef6ff"
DIM = "#a6b9d2"
BLUE = "#4bc5ff"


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
    size = width * 2, height * 2
    bounds = (1, 1, size[0]-2, size[1]-2)
    alpha = Image.new("L", size)
    outline = Image.new("L", size)
    ImageDraw.Draw(alpha).rounded_rectangle(bounds, radius * 2, fill=255)
    ImageDraw.Draw(outline).rounded_rectangle(bounds, radius * 2, outline=255, width=2)
    return (outline.resize((width, height), Image.Resampling.LANCZOS),
            alpha.resize((width, height), Image.Resampling.LANCZOS))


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
        ("TButton", "#21314a", "#19263b", "#314058", (9, 5)),
        ("Primary.TButton", "#2279c6", "#17559e", "#469ce5", (12, 9)),
        ("Nav.TButton", "#101a2b", "#101a2b", "#101a2b", (10, 10)),
        ("Selected.Nav.TButton", "#1c508a", "#173964", "#2564a1", (10, 10)),
        ("Thumb.TButton", "#1c293d", "#162236", "#2c3c52", (3, 2)),
        ("Selected.Thumb.TButton", "#174578", "#153453", "#4fc2ff", (3, 2)),
    ):
        states = []
        primary = name == "Primary.TButton"
        focus = ("#1e70bb", "#16529a", "#8bdfff") if primary else ("#214c79", "#173457", BLUE)
        hover = ("#2885cd", "#1a63a8", "#66c6ff") if primary else ("#2a4565", "#20334d", "#427099")
        for top, bottom, line in ((base, lower, border), ("#142135","#131f31","#203048"), focus, hover):
            # Tk kafelkuje środek tekstury. Większy kafel ogranicza liczbę operacji rysowania.
            image = surface(25, 25, 8, top, bottom, line)
            if name == "Selected.Nav.TButton":
                ImageDraw.Draw(image).rounded_rectangle((1,5,4,19),2,fill=BLUE)
            image = _extend_center(image, 104, 48, 12)
            photo = ImageTk.PhotoImage(image, master=root)
            root.button_images.append(photo)
            states.append(photo)
        element = name + ".rounded"
        style.element_create(element, "image", states[0], ("disabled", states[1]),
                             ("focus", states[2]), ("active", states[3]), border=12,
                             width=25, height=25, padding=0, sticky="nsew")
        style.layout(name, [(element, {"sticky":"nsew", "children":[
            ("Button.padding", {"sticky":"nsew","children":[("Button.label", {"sticky":"nsew"})]})]})])
        style.configure(name, padding=pad, foreground=TEXT, background=CARD,
                        anchor="w" if "Nav" in name else "center",
                        font=("Segoe UI", 10, "normal" if name in ("TButton","Nav.TButton") else "bold"))
    style.configure("Tool.TButton", anchor="w", padding=(12, 6))



def install_heat_switch(root, style):
    images = []
    for track, knob, x in (("#273a54","#a9bbd1",4),("#174a76","#64d4ff",17),
                           ("#1e2b3e","#536982",4)):
        pic = Image.new("RGBA",(64,36))
        draw = ImageDraw.Draw(pic)
        draw.rounded_rectangle((0,1,63,34),16,fill=track)
        draw.ellipse((x*2,7,x*2+21,28),fill=knob)
        images.append(ImageTk.PhotoImage(pic.resize((32,18),Image.Resampling.LANCZOS),master=root))
    root.button_images.extend(images)
    style.element_create("Heat.switch","image",images[0],("disabled",images[2]),("selected",images[1]))
    style.layout("Heat.TCheckbutton",[("Checkbutton.padding",{"sticky":"ew","children":[
        ("Heat.switch",{"side":"right"}),("Checkbutton.label",{"side":"left"})]})])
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
        image = surface(width, height, 14, top, bottom, edge,
                        header_height=getattr(self, "header_height", None))
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.itemconfigure(self.background_id, image=self.photo)
        self._render_key = key

    def destroy(self):
        if self._render_job is not None:
            self.after_cancel(self._render_job)
        super().destroy()


def card(parent, title, glyph, column, row=0, span=1, *, rows=1, fit_height=False, help_topic=None):
    outer = Surface(parent, bg=BG, width=1, height=1)
    outer.top, outer.bottom, outer.edge = "#1b2b44", CARD, LINE
    outer.header_height = 52
    outer.grid(row=row, column=column, columnspan=span, rowspan=rows, sticky="nsew",
               padx=(0, 10) if column<2 else 0, pady=(10, 0) if row else 0)
    inner = tk.Frame(outer, bg=CARD)
    if fit_height:
        inner.pack(fill="both", expand=True, padx=13, pady=(51, 12))
    else:
        inner.place(x=13, y=51, relwidth=1, relheight=1, width=-26, height=-63)
    outer.create_image(25, 27, image=icon(parent.winfo_toplevel(), glyph, 25))
    title_item = outer.create_text(46, 26, text=title, fill=TEXT, font=("Segoe UI", 13, "bold"), anchor="w")
    if help_topic:
        outer.create_window(outer.bbox(title_item)[2] + 5, 26, anchor="w",
                            window=HelpButton(outer, help_topic, background="#152135"))
    return inner


class Dashboard:
    def __init__(self, root):
        install_buttons(root)
        install_heat_switch(root, ttk.Style(root))
        header = tk.Canvas(root, height=74, bg=BG, highlightthickness=0)
        header.pack(fill="x")
        backdrop = header.create_image(0,0,anchor="nw")
        header.create_image(42,36,image=icon(root, "road", 60, "#28caff"))
        header.create_text(88,25,anchor="w",text="RecognitionSystem",fill=TEXT,font=("Segoe UI",19,"bold"))
        header.create_text(89,52,anchor="w",text="Rozpoznawanie znaków drogowych",fill=DIM,font=("Segoe UI",11))
        chip = header.create_text(0,37,anchor="e",text="CNN v3   /   YOLO v1",fill="#b2c9e6",font=("Segoe UI",10))
        dot = header.create_oval(0,0,0,0,fill="#45da92",outline="")
        header.render_job = None
        header.render_size = None
        def render_header():
            header.render_job = None
            if not header.winfo_exists():
                return
            size = (header.winfo_width(), header.winfo_height())
            if min(size) < 2 or size == header.render_size:
                return
            gradient = Image.new("RGB",(3,2))
            gradient.putdata([rgb(c) for c in ("#0d1625","#172c48","#101827","#0b1320","#101f34","#0d1521")])
            header.photo = ImageTk.PhotoImage(gradient.resize(size,Image.Resampling.BILINEAR),master=root)
            header.itemconfigure(backdrop,image=header.photo)
            header.render_size = size
        def draw_header(event):
            header.coords(chip,event.width-24,37)
            x = header.bbox(chip)[0] - 15
            header.coords(dot,x,33,x+8,41)
            if header.render_size is None:
                render_header()
                return
            if header.render_job is not None:
                header.after_cancel(header.render_job)
            header.render_job = header.after(Surface.RESIZE_DELAY_MS, render_header)
        header.bind("<Configure>",draw_header)
        self.pages, self.buttons = {}, {}
        rail = tk.Frame(root, bg="#101a2b", width=146, padx=6, pady=19)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        body = tk.Frame(root, bg=BG, padx=12, pady=10)
        body.pack(fill="both", expand=True)
        for name, symbol in (("Główna","home"), ("Statystyki","bars"), ("Historia","history")):
            page = tk.Frame(body, bg=BG)
            self.pages[name] = page
            btn = ttk.Button(rail, text="  "+name, image=icon(root,symbol,22), compound="left", command=lambda n=name:self.show(n))
            btn.pack(fill="x", pady=4)
            self.buttons[name] = btn
        self.top = self.pages["Główna"]
        for col, weight in enumerate((38,31,31)):
            self.top.columnconfigure(col, weight=weight, uniform="stage")
        self.top.rowconfigure(1, weight=1)
        self.top.rowconfigure(2, minsize=215)
        history = card(self.top, "Historia weryfikacji", "history", 0, 2, 2)
        self.tools = card(self.top, "Narzędzia analizy", "filters", 2, 1, rows=2, fit_height=True)
        stats = performance(self.top)

        def fit_history(event):
            # Na niższym ekranie narzędzia i historia mogą korzystać z tych samych wierszy.
            fits = event.height >= stats.master.winfo_reqheight() + self.tools.master.winfo_reqheight() + 195
            span = 3 if fits else 2
            if history.master.grid_info()["columnspan"] != span:
                history.master.grid_configure(columnspan=span, padx=0 if fits else (0, 10))
                self.tools.master.grid_configure(rowspan=1 if fits else 2)
                self.top.rowconfigure(2, minsize=175 if fits else 215)

        self.top.bind("<Configure>", fit_history, add="+")
        self.tables = []
        for index, host in enumerate((history, self.pages["Historia"])):
            table = HistoryTable(host, compact=index == 0)
            table.pack(fill="both", expand=True)
            self.tables.append(table)
        self.show("Główna")

    def show(self, name):
        for key, page in self.pages.items():
            page.pack_forget()
            self.buttons[key].configure(style="Selected.Nav.TButton" if key==name else "Nav.TButton")
        page = self.pages[name]
        page.pack(fill="both", expand=True)
        if name=="Statystyki" and not page.winfo_children():
            build_statistics(page)

    def record(self, filename, prediction, assessment, image=None):
        values = (filename, prediction.class_name, f"{prediction.confidence:.1%}",
                  assessment["decision"], datetime.now().strftime("%H:%M:%S"))
        for table in self.tables:
            table.insert_record(values, image=image)


def performance(parent):
    codes, matrix = read_matrix()
    total = sum(map(sum,matrix))
    correct = sum(row[i] for i,row in enumerate(matrix))
    stats = []
    for i,row in enumerate(matrix):
        predicted = sum(r[i] for r in matrix)
        p = row[i]/predicted if predicted else 0
        r = row[i]/sum(row) if sum(row) else 0
        stats.append((p,r,2*p*r/(p+r) if p+r else 0))
    values = [correct/total] + [sum(col)/len(codes) for col in zip(*stats)]
    box = card(parent, "Wskaźniki modelu", "bars", 2, fit_height=True)
    label(box, f"CNN v3   ·   {total} wycinków PTSD", 10, DIM).pack(anchor="w")
    tiles = tk.Frame(box,bg=CARD,height=98)
    tiles.pack(fill="x",pady=(12,12))
    for i,(name,value,symbol,color) in enumerate(zip(("Trafność","Precyzja","Czułość","F1"),
            values,("◎","✓","◉","☆"),(BLUE,"#72e8ac",BLUE,"#ffc768"))):
        tile = Surface(tiles,bg=CARD)
        tile.top,tile.bottom,tile.edge="#24354e","#19273d","#30415b"
        tile.place(relx=i/4,relwidth=.25,width=-5,height=96)
        HelpButton(tile, name, background="#1e2d43").place(relx=1, x=-4, y=4, anchor="ne")
        def redraw(event,t=tile,n=name,v=value,g=symbol,c=color):
            t.render()
            t.delete("metric")
            for y,txt,fg,size in ((21,g,c,18),(48,n,DIM,10),(74,f"{v:.1%}".replace(".",","),TEXT,16)):
                font_size = size if event.width >= 78 else max(8, round(size * event.width / 78))
                x = (event.width-20)/2 if y == 21 and event.width < 78 else event.width/2
                t.create_text(x,y,text=txt,fill=fg,
                              font=("Segoe UI",font_size,"bold" if y != 48 else "normal"),tags="metric")
        tile.bind("<Configure>",redraw)
    average = tk.Frame(box, bg=CARD)
    average.pack(anchor="w")
    HelpButton(average, "Średnia makro", background=CARD).pack(side="right", padx=(3, 0))
    average_label = label(average, "Precyzja, czułość i F1 · średnia makro", 9, DIM, justify="left")
    average_label.pack(side="left")
    box.bind("<Configure>", lambda event: average_label.configure(wraplength=max(80, event.width-30)), add="+")
    return box
