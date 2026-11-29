"""Powierzchnie i nawigacja aplikacji RecognitionSystem."""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

from datetime import datetime
from model_statistics import build_statistics, read_matrix

BG = "#0a101c"
CARD = "#142035"
TILE = "#20314a"
LINE = "#30435d"
TEXT = "#eef6ff"
DIM = "#a6b9d2"
BLUE = "#68d8ff"


def surface(width, height, radius, top, bottom, edge):
    """Antyaliasowane narożniki i pionowy gradient na przezroczystym tle."""
    width, height = max(2, width), max(2, height)
    gradient = Image.new("RGB", (1, 2))
    gradient.putdata([top, bottom] if not isinstance(top, str) else
                     [rgb(top), rgb(bottom)])
    image = gradient.resize((width, height), Image.Resampling.BILINEAR).convert("RGBA")
    scale = 2
    mask = Image.new("L", (width*scale, height*scale))
    bounds = (1, 1, width*scale-2, height*scale-2)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(bounds, radius*scale, fill=255)
    outline = Image.new("RGBA", mask.size)
    ImageDraw.Draw(outline).rounded_rectangle(bounds, radius*scale, outline=edge, width=2)
    image.alpha_composite(outline.resize(image.size, Image.Resampling.LANCZOS))
    image.putalpha(mask.resize(image.size, Image.Resampling.LANCZOS))
    return image


def rgb(color):
    return tuple(int(color[i:i+2], 16) for i in (1, 3, 5))


def install_buttons(root):
    style = ttk.Style(root)
    root.button_images = []
    for name, base, lower, border in (
        ("TButton", "#293b55", "#1a2940", "#3e536d"),
        ("Primary.TButton", "#197eaf", "#155185", "#37ace1"),
    ):
        states = []
        for top, bottom, line in ((base,lower,border), ("#172236","#152033","#25354c"),
                                  ("#295174","#18314d",BLUE), ("#365473","#233d59","#5886ac")):
            photo = ImageTk.PhotoImage(surface(28, 28, 9, top, top, line), master=root)
            root.button_images.append(photo)
            states.append(photo)
        element = name + ".rounded"
        style.element_create(element, "image", states[0], ("disabled", states[1]),
                             ("focus", states[2]), ("active", states[3]), border=9, padding=0, sticky="nsew")
        style.layout(name, [(element, {"sticky":"nsew", "children":[
            ("Button.padding", {"sticky":"nsew","children":[("Button.label", {"sticky":"nsew"})]})]})])
        style.configure(name, padding=(11, 6), font=("Segoe UI", 10, "bold"))


def label(parent, text, size=10, color=TEXT, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"), **kw)


class Surface(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, highlightthickness=0, bd=0, **kwargs)
        self.background_id = self.create_image(0, 0, anchor="nw")
        self.bind("<Configure>", self.render)

    def render(self, event=None):
        width, height = self.winfo_width(), self.winfo_height()
        if min(width, height) < 3:
            return
        self.photo = ImageTk.PhotoImage(surface(width, height, 18, self.top, self.bottom, self.edge), master=self)
        self.itemconfigure(self.background_id, image=self.photo)


def card(parent, title, glyph, column, row=0, span=1):
    outer = Surface(parent, bg=BG, width=1, height=1)
    outer.top, outer.bottom, outer.edge = "#17263c", CARD, LINE
    outer.grid(row=row, column=column, columnspan=span, sticky="nsew", padx=(0, 10) if column<2 else 0, pady=(10, 0) if row else 0)
    inner = tk.Frame(outer, bg=CARD)
    inner.place(x=17, y=60, relwidth=1, relheight=1, width=-34, height=-73)
    outer.create_text(23, 31, text=glyph, fill=BLUE, font=("Segoe MDL2 Assets", 17), anchor="w")
    outer.create_text(58, 31, text=title, fill=TEXT, font=("Segoe UI", 15, "bold"), anchor="w")
    return inner


class Dashboard:
    def __init__(self, root):
        install_buttons(root)
        header = tk.Frame(root, bg=BG, padx=24, pady=12)
        header.pack(fill="x")
        logo = tk.Canvas(header, width=52, height=52, bg=BG, highlightthickness=0)
        logo.pack(side="left", padx=(0, 14))
        for width, color in [(8,"#123449"), (5,"#146181"), (3,BLUE)]:
            logo.create_polygon(26,6,48,44,4,44,fill="",outline=color,width=width,joinstyle="round")
        logo.create_line(26,19,26,36,fill=BLUE,dash=(4,3),width=3)
        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left")
        label(brand, "RecognitionSystem", 20, bold=True).pack(anchor="w")
        label(brand, "Rozpoznawanie znaków drogowych", 11, DIM).pack(anchor="w")
        self.pages, self.buttons = {}, {}
        label(header, "●    CNN v3   /   YOLO v1", 10, BLUE).pack(side="right")
        rail = tk.Frame(root, bg="#101a29", width=145, padx=7, pady=23)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        body = tk.Frame(root, bg=BG, padx=12, pady=10)
        body.pack(fill="both", expand=True)
        for name, icon in (("Główna","⌂"), ("Statystyki","▥"), ("Historia","◷")):
            page = tk.Frame(body, bg=BG)
            self.pages[name] = page
            btn = ttk.Button(rail, text=f"{icon}   {name}", command=lambda n=name:self.show(n))
            btn.pack(fill="x", pady=4)
            self.buttons[name] = btn
        self.top = self.pages["Główna"]
        for col, weight in enumerate((38,31,31)):
            self.top.columnconfigure(col, weight=weight, uniform="stage")
        self.top.rowconfigure(0, weight=1)
        self.top.rowconfigure(1, minsize=215)
        history = card(self.top, "Historia weryfikacji", "\ue81c", 0, 1, 2)
        self.tools = card(self.top, "Narzędzia analizy", "\ue713", 2, 1)
        self.tables = []
        for host in (history, self.pages["Historia"]):
            tree = ttk.Treeview(host, columns=("file","sign","score","verdict","time"),
                                show="headings", height=4, style="History.Treeview")
            for key, title, width in zip(tree["columns"], ("Zdjęcie","Znak","Pewność","Decyzja","Godzina"),
                                         (135,65,72,78,70)):
                tree.heading(key, text=title, anchor="w")
                tree.column(key,width=width,minwidth=38)
            bar = ttk.Scrollbar(host, command=tree.yview)
            tree.configure(yscrollcommand=bar.set)
            bar.pack(side="right",fill="y")
            tree.pack(fill="both",expand=True)
            self.tables.append(tree)
        self.show("Główna")

    def show(self, name):
        for key, page in self.pages.items():
            page.pack_forget()
            self.buttons[key].configure(style="Primary.TButton" if key==name else "TButton")
        page = self.pages[name]
        page.pack(fill="both", expand=True)
        if name=="Statystyki" and not page.winfo_children():
            build_statistics(page)

    def record(self, filename, prediction, assessment):
        values = (filename, prediction.class_name, f"{prediction.confidence:.1%}",
                  assessment["decision"], datetime.now().strftime("%H:%M:%S"))
        for tree in self.tables:
            tree.insert("",0,values=values)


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
    box = card(parent, "Wskaźniki modelu", "\ue9f9", 2)
    label(box, f"CNN v3   ·   {total} wycinków PTSD", 10, DIM).pack(anchor="w")
    tiles = tk.Frame(box,bg=CARD,height=91)
    tiles.pack(fill="x",pady=(12,12))
    for i,(name,value,symbol,color) in enumerate(zip(("Trafność","Precyzja","Czułość","F1"),
            values,("◎","✓","◉","☆"),(BLUE,"#72e8ac",BLUE,"#ffc768"))):
        tile = Surface(tiles,bg=CARD)
        tile.top,tile.bottom,tile.edge="#24354e","#19273d","#30415b"
        tile.place(relx=i/4,relwidth=.25,width=-4,height=90)
        def redraw(event,t=tile,n=name,v=value,g=symbol,c=color):
            t.render()
            t.delete("metric")
            for y,txt,fg,size in ((19,g,c,16),(44,n,DIM,9),(67,f"{v:.1%}".replace(".",","),TEXT,14)):
                t.create_text(event.width/2,y,text=txt,fill=fg,font=("Segoe UI",size,"bold"),tags="metric")
        tile.bind("<Configure>",redraw)
    label(box,"Precyzja, czułość i F1 · średnia makro",9,DIM).pack(anchor="w")
    tk.Frame(box,bg=LINE,height=1).pack(fill="x",pady=14)
    label(box,"Podgląd znaku",13,bold=True).pack(anchor="w")
    return box
