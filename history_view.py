"""Responsywna tabela historii klasyfikacji znaków."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageOps, ImageTk


_NAVY = "#101a2a"
_NAVY_ALT = "#132137"
_HEADER = "#192a42"
_TEXT = "#eaf3ff"
_MUTED = "#a8bad0"
_HOVER = "#253b59"
_SELECTED = "#285776"


def install_history_styles(root: tk.Misc) -> None:
    """Instaluje style bez obramowania i ze smukłym paskiem przewijania."""
    style = ttk.Style(root)
    for name, rowheight in (("History.Treeview", 38), ("Compact.History.Treeview", 30)):
        style.configure(name, background=_NAVY, fieldbackground=_NAVY,
                        foreground=_TEXT, borderwidth=0, relief="flat",
                        rowheight=rowheight, font=("Segoe UI", 10))
        # Natywne motywy Windows dodają jasne pole/obramowanie niezależnie od
        # borderwidth. Sam treearea daje jednolitą granatową powierzchnię.
        style.layout(name, [("Treeview.treearea", {"sticky": "nswe"})])
        style.configure(name + ".Heading", background=_HEADER, foreground=_MUTED,
                        borderwidth=0, relief="flat", padding=(8, 5 if rowheight == 30 else 7),
                        font=("Segoe UI", 9, "bold"))
    if not hasattr(root, "history_header_images"):
        header = tk.PhotoImage(master=root, width=3, height=3)
        header_active = tk.PhotoImage(master=root, width=3, height=3)
        header.put(_HEADER, to=(0, 0, 3, 3))
        header_active.put("#223752", to=(0, 0, 3, 3))
        root.history_header_images = (header, header_active)
        style.element_create("History.Treeheading.cell", "image", header,
                             ("active", header_active), border=(1, 1, 1, 1),
                             sticky="nswe")
    for name in ("History.Treeview", "Compact.History.Treeview"):
        style.layout(name + ".Heading", [
            ("History.Treeheading.cell", {"sticky": "nswe"}),
            ("Treeheading.padding", {"sticky": "nswe", "children": [
                ("Treeheading.image", {"side": "right", "sticky": ""}),
                ("Treeheading.text", {"sticky": "we"}),
            ]}),
        ])
        style.map(name, background=[("selected", _SELECTED)],
                  foreground=[("selected", "#ffffff")])
        style.map(name + ".Heading", background=[("active", "#223752")],
                  foreground=[("active", "#ffffff")])

    # Własne obrazy usuwają systemowe grip lines z kciuka scrollbara.
    if not hasattr(root, "history_scroll_images"):
        normal = tk.PhotoImage(master=root, width=8, height=8)
        active = tk.PhotoImage(master=root, width=8, height=8)
        pressed = tk.PhotoImage(master=root, width=8, height=8)
        trough = tk.PhotoImage(master=root, width=8, height=8)
        normal.put("#314863", to=(0, 0, 8, 8))
        active.put("#527397", to=(0, 0, 8, 8))
        pressed.put("#668cad", to=(0, 0, 8, 8))
        trough.put(_NAVY, to=(0, 0, 8, 8))
        root.history_scroll_images = (normal, active, pressed, trough)
        style.element_create("History.Scrollbar.trough", "image", trough,
                             border=(3, 3, 3, 3), sticky="nswe")
        style.element_create("History.Scrollbar.thumb", "image", normal,
                             ("pressed", pressed), ("active", active),
                             border=(3, 3, 3, 3), sticky="nswe")
    for axis, sticky in (("Vertical","ns"), ("Horizontal","ew")):
        style.layout("History." + axis + ".TScrollbar", [
            ("History.Scrollbar.trough", {"sticky": sticky, "children": [
                ("History.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"}),
            ]}),
        ])



class HistoryTable(tk.Frame):
    """Tabela z automatycznym przewijaniem, miniaturami i responsywnymi kolumnami."""

    columns = ("file", "sign", "score", "verdict", "time")

    def __init__(self, parent: tk.Misc, *, compact: bool = False) -> None:
        super().__init__(parent, bg=_NAVY, bd=0, highlightthickness=0)
        install_history_styles(self.winfo_toplevel())
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        self._hovered = ""
        self._row_counter = 0
        self._preview_width = 48 if compact else 62
        self._thumbnail_size = (34, 25) if compact else (42, 30)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.tree = ttk.Treeview(self, columns=self.columns, show=("tree", "headings"),
                                 height=4 if compact else 12,
                                 style="Compact.History.Treeview" if compact else "History.Treeview",
                                 selectmode="browse")
        self.tree.heading("#0", text="" if compact else "Podgląd", anchor="w")
        self.tree.column("#0", width=self._preview_width,
                         minwidth=self._preview_width, stretch=False, anchor="center")
        headings = ("Zdjęcie", "Znak", "Pewność", "Decyzja", "Godzina")
        minimums = (110, 66, 76, 88, 78)
        for key, title, minimum in zip(self.columns, headings, minimums):
            self.tree.heading(key, text=title, anchor="w")
            self.tree.column(key, width=minimum, minwidth=minimum, stretch=True, anchor="w")

        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview,
                                       style="History.Vertical.TScrollbar")
        self.tree.configure(yscrollcommand=self._update_scrollbar)
        self.tree.grid(row=0, column=0, sticky="nsew")

        self.tree.tag_configure("even", background=_NAVY, foreground=_TEXT)
        self.tree.tag_configure("odd", background=_NAVY_ALT, foreground=_TEXT)
        self.tree.tag_configure("accept", background="#10251f", foreground="#8ff0bf")
        self.tree.tag_configure("warn", background="#282318", foreground="#ffe09a")
        self.tree.tag_configure("reject", background="#291c24", foreground="#ffb1bd")
        self.tree.tag_configure("hover", background=_HOVER, foreground="#ffffff")

        self.tree.bind("<Configure>", self._resize_columns, add=True)
        self.tree.bind("<Motion>", self._track_hover, add=True)
        self.tree.bind("<Leave>", self._clear_hover, add=True)
        self.tree.bind("<MouseWheel>", self._wheel, add=True)

    def insert_record(self, values: tuple[str, str, str, str, str], image=None) -> str:
        """Dodaje najnowszy rekord na górze i zwraca identyfikator wiersza."""
        decision = str(values[3]).strip().lower()
        tags = ["even" if self._row_counter % 2 == 0 else "odd"]
        self._row_counter += 1
        if decision in {"accept", "warn", "reject"}:
            tags.append(decision)
        item = self.tree.insert("", 0, values=values, tags=tags)
        photo = self._make_thumbnail(image)
        if photo is not None:
            self._photos[item] = photo
            self.tree.item(item, image=photo)
        self.after_idle(self._sync_scrollbar)
        return item

    def _make_thumbnail(self, source) -> ImageTk.PhotoImage | None:
        if source is None:
            return None
        try:
            if isinstance(source, (str, Path)):
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
            elif isinstance(source, Image.Image):
                image = source.convert("RGB")
            elif hasattr(source, "shape"):
                image = Image.fromarray(source).convert("RGB")
            else:
                return None
            image = ImageOps.contain(image, self._thumbnail_size, Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(image, master=self.tree)
        except (OSError, ValueError, TypeError, tk.TclError):
            return None

    def _update_scrollbar(self, first: str, last: str) -> None:
        self.scrollbar.set(first, last)
        if float(first) > 0.0 or float(last) < 1.0:
            self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(3, 0))
        else:
            self.scrollbar.grid_remove()

    def _sync_scrollbar(self) -> None:
        first, last = self.tree.yview()
        self._update_scrollbar(str(first), str(last))

    def _resize_columns(self, event=None) -> None:
        width = self.tree.winfo_width() - self._preview_width - (11 if self.scrollbar.winfo_ismapped() else 0)
        if width <= 0:
            return
        minimums = (110, 66, 76, 88, 78)
        weights = (34, 15, 16, 20, 15)
        usable = max(sum(minimums), width)
        for key, minimum, weight in zip(self.columns, minimums, weights):
            self.tree.column(key, width=max(minimum, usable * weight // 100))

    def _track_hover(self, event) -> None:
        item = self.tree.identify_row(event.y)
        if item != self._hovered:
            self._set_hover(self._hovered, False)
            self._hovered = item
            self._set_hover(item, True)

    def _clear_hover(self, event=None) -> None:
        if self._hovered:
            self._set_hover(self._hovered, False)
            self._hovered = ""

    def _set_hover(self, item: str, enabled: bool) -> None:
        if not item or not self.tree.exists(item):
            return
        tags = [tag for tag in self.tree.item(item, "tags") if tag != "hover"]
        if enabled:
            tags.append("hover")
        self.tree.item(item, tags=tuple(tags))

    def _wheel(self, event):
        self.tree.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"
