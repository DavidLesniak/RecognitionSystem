"""Widoki pulpitu weryfikacji znaków."""
import tkinter as tk
from tkinter import ttk
from datetime import datetime
from model_statistics import read_matrix, build_statistics

BG = "#0b1220"
CARD = "#121e30"
TILE = "#1c2b40"
LINE = "#28394f"
TEXT = "#eff5ff"
DIM = "#a5b7ce"
BLUE = "#4bc4ff"


def label(parent, text, size=10, color=TEXT, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"), **kw)


def card(parent, title, glyph):
    box = tk.Frame(parent, bg=CARD, padx=12, pady=12, highlightthickness=1, highlightbackground=LINE)
    header = tk.Frame(box, bg=CARD)
    header.pack(fill="x", pady=(0, 12))
    icon = label(header, glyph, 15, BLUE)
    icon.configure(font=("Segoe MDL2 Assets", 15))
    icon.pack(side="left", padx=(0, 8))
    label(header, title, 12, bold=True).pack(side="left")
    return box


class Dashboard:
    def __init__(self, root):
        header = tk.Frame(root, bg="#101b2c", padx=20, pady=10)
        header.pack(fill="x")
        logo = tk.Canvas(header, width=48, height=48, bg="#101b2c", highlightthickness=0)
        logo.pack(side="left", padx=(0, 16))
        logo.create_polygon(24, 4, 45, 42, 3, 42, fill="", outline=BLUE, width=3)
        logo.create_line(24, 17, 24, 34, fill=BLUE, dash=(4, 3), width=3)
        brand = tk.Frame(header, bg="#101b2c")
        brand.pack(side="left")
        label(brand, "RecognitionSystem", 19, bold=True).pack(anchor="w")
        label(brand, "Weryfikacja rozpoznawania znaków drogowych", 10, DIM).pack(anchor="w")
        label(header, "●   YOLO v1   /   CNN v3", 10, BLUE).pack(side="right")
        rail = tk.Frame(root, bg="#101a29", width=138, padx=6, pady=20)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        self.body = tk.Frame(root, bg=BG, padx=12, pady=12)
        self.body.pack(fill="both", expand=True)
        self.pages = {}
        self.buttons = {}
        for name, symbol in [("Główna", "⌂"), ("Statystyki", "▥"), ("Historia", "◷")]:
            page = tk.Frame(self.body, bg=BG)
            self.pages[name] = page
            button = tk.Button(rail, text=f"{symbol}    {name}", anchor="w", padx=10, pady=11,
                               relief="flat", bd=0, fg=TEXT, activeforeground=TEXT,
                               activebackground="#224766", font=("Segoe UI", 11),
                               command=lambda n=name: self.show(n))
            button.pack(fill="x", pady=3)
            self.buttons[name] = button
        home = self.pages["Główna"]
        self.top = tk.Frame(home, bg=BG)
        self.top.pack(fill="both", expand=True)
        for col, weight in enumerate((38, 31, 31)):
            self.top.columnconfigure(col, weight=weight, uniform="cards")
        self.top.rowconfigure(0, weight=1)
        bottom = tk.Frame(home, bg=BG, height=200)
        bottom.pack(fill="x", pady=(10, 0))
        bottom.pack_propagate(False)
        self.history = card(bottom, "Historia weryfikacji", "\ue81c")
        self.history.place(relwidth=.66, relheight=1)
        self.tools = card(bottom, "Narzędzia analizy", "\ue713")
        self.tools.place(relx=.67, relwidth=.33, relheight=1)
        self.tables = []
        for parent in (self.history, self.pages["Historia"]):
            tree = ttk.Treeview(parent, columns=("file", "class", "confidence", "status", "time"),
                                show="headings", height=4, style="History.Treeview")
            for key, title, width in zip(tree["columns"], ("Zdjęcie", "Znak", "Pewność", "Decyzja", "Godzina"),
                                         (130, 64, 70, 68, 70)):
                tree.heading(key, text=title, anchor="w")
                tree.column(key, width=width, minwidth=35)
            scroll = ttk.Scrollbar(parent, command=tree.yview)
            tree.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            tree.pack(fill="both", expand=True)
            self.tables.append(tree)
        self.show("Główna")

    def show(self, name):
        for key, page in self.pages.items():
            page.pack_forget()
            self.buttons[key].configure(bg="#184576" if key == name else "#101a29")
        page = self.pages[name]
        page.pack(fill="both", expand=True)
        if name == "Statystyki" and not page.winfo_children():
            build_statistics(page)

    def record(self, filename, prediction, assessment):
        row = (filename, prediction.class_name, f"{prediction.confidence:.1%}",
               assessment["decision"], datetime.now().strftime("%H:%M:%S"))
        for tree in self.tables:
            tree.insert("", 0, values=row)


def performance(parent):
    box = card(parent, "Wskaźniki modelu", "\ue9f9")
    box.grid(row=0, column=2, sticky="nsew")
    codes, matrix = read_matrix()
    totals = list(map(sum, matrix))
    count = sum(totals)
    hits = sum(row[i] for i, row in enumerate(matrix))
    precision, recall, f1 = [], [], []
    for i, total in enumerate(totals):
        predicted = sum(row[i] for row in matrix)
        p = matrix[i][i] / predicted if predicted else 0
        r = matrix[i][i] / total if total else 0
        precision.append(p)
        recall.append(r)
        f1.append(2*p*r/(p+r) if p+r else 0)
    label(box, f"CNN v3   ·   PTSD   ·   {count} wycinków", 9, DIM).pack(anchor="w")
    tiles = tk.Frame(box, bg=CARD)
    tiles.pack(fill="x", pady=10)
    metric_tiles = []
    for i, (name, value) in enumerate(zip(("Trafność", "Precyzja", "Czułość", "F1"),
            (hits/count, sum(precision)/len(codes), sum(recall)/len(codes), sum(f1)/len(codes)))):
        tile = tk.Frame(tiles, bg=TILE, padx=5, pady=5)
        metric_tiles.append(tile)
        symbol = label(tile, ("◎", "✓", "◉", "☆")[i], 16, (BLUE, "#5be7ab", BLUE, "#ffc662")[i])
        symbol.pack(anchor="center")
        label(tile, name, 9, DIM).pack(anchor="center")
        label(tile, f"{value:.1%}".replace(".", ","), 15, bold=True).pack(anchor="center")
    def fit_metrics(event):
        columns = 4 if event.width >= 310 else 2
        for j, tile in enumerate(metric_tiles):
            tiles.columnconfigure(j, weight=int(j < columns), uniform="metrics" if j < columns else "")
            tile.grid(row=j//columns, column=j%columns, sticky="ew", padx=2, pady=2)
    tiles.bind("<Configure>", fit_metrics)
    for j, tile in enumerate(metric_tiles):
        tile.grid(row=0, column=j, sticky="ew")
    label(box, "Macierz pomyłek", 11, bold=True).pack(anchor="w")
    label(box, "Najliczniejsze klasy  ·  wiersz = etykieta", 9, DIM).pack(anchor="w")
    grid = tk.Frame(box, bg=CARD)
    grid.pack(fill="x", pady=(8, 0))
    indices = sorted(range(len(codes)), key=totals.__getitem__, reverse=True)[:4]
    for j, idx in enumerate(indices, 1):
        label(grid, codes[idx], 9, DIM).grid(row=0,column=j)
        label(grid, codes[idx], 9, DIM).grid(row=j,column=0, padx=(0,3))
        grid.columnconfigure(j,weight=1)
    for i, actual in enumerate(indices,1):
        for j, pred in enumerate(indices,1):
            n = matrix[actual][pred]
            cell = label(grid, str(n), 10, bold=bool(n))
            cell.configure(bg="#246ca2" if i==j else "#314865" if n else TILE, anchor="center")
            cell.grid(row=i,column=j,sticky="ew",padx=1,pady=1,ipady=3)
    label(box, "Precyzja, czułość i F1 · średnia makro", 9, DIM).pack(anchor="w", pady=8)
