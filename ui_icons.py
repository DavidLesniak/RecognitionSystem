"""Małe ikony pulpitu, rysowane w wysokiej rozdzielczości dla Tk."""
from PIL import Image, ImageDraw, ImageTk

from ui_display import pixels


def icon(root, name, size=22, color="#52beff"):
    root = root.winfo_toplevel()
    cache = root.__dict__.setdefault("_ui_icons", {})
    size = pixels(root, size)
    key = (name, size, color)
    if key in cache:
        return cache[key]
    scale = 4
    mask = Image.new("L", (32 * scale, 32 * scale))
    pen = ImageDraw.Draw(mask)

    def line(*points, width=2):
        pen.line(tuple(round(v * scale) for v in points), fill=255, width=width * scale, joint="curve")

    def box(coords, radius=2):
        pen.rounded_rectangle(tuple(v * scale for v in coords), radius * scale, outline=255, width=2 * scale)

    def circle(coords):
        pen.ellipse(tuple(v * scale for v in coords), outline=255, width=2 * scale)

    if name == "road":
        line(3,26,15,5,17,5,29,26,28,28,4,28,3,26)
        line(16,13,16,17)
        line(16,20,16,24)
    elif name == "help":
        circle((3, 3, 29, 29))
        pen.arc((12 * scale, 9 * scale, 21 * scale, 17 * scale), 180, 420,
                fill=255, width=2 * scale)
        line(19, 16, 16, 18, 16, 20)
        pen.ellipse((15 * scale, 22 * scale, 17 * scale, 24 * scale), fill=255)
    elif name == "photo":
        box((4,6,28,26))
        circle((9,10,13,14))
        line(5,23,12,17,16,20,22,13,28,19)
    elif name == "home":
        line(3,15,16,5,29,15)
        line(7,13,7,27,13,27,13,20,19,20,19,27,25,27,25,13)
    elif name == "bars":
        for x, y in ((5,17),(13,7),(21,12)):
            box((x,y,x+4,26),1)
    elif name == "history":
        circle((6,6,27,27))
        line(16,10,16,17,21,20)
        line(3,9,4,16,10,14)
    elif name == "prediction":
        box((3,6,29,26))
        line(6,17,11,17,14,12,17,21,20,15,26,15)
    elif name == "accuracy":
        circle((4, 4, 28, 28))
        circle((9, 9, 23, 23))
        circle((14, 14, 18, 18))
    elif name == "precision":
        circle((5, 5, 27, 27))
        line(10, 16, 14, 20, 23, 11)
    elif name == "recall":
        circle((4, 4, 28, 28))
        line(16, 16, 24, 8)
        circle((10, 16, 13, 19))
        circle((17, 20, 20, 23))
    elif name == "f1":
        line(16, 5, 16, 26)
        line(6, 9, 26, 9)
        line(10, 27, 22, 27)
        for x in (8, 24):
            line(x, 10, x - 4, 19, x + 4, 19, x, 10)
    elif name == "filters":
        for y, x in ((9,20),(16,11),(23,18)):
            line(5,y,x-3,y)
            circle((x-2,y-2,x+2,y+2))
            line(x+3,y,27,y)
    elif name == "detect":
        for x, y, dx, dy in ((5,6,1,1),(27,6,-1,1),(5,26,1,-1),(27,26,-1,-1)):
            line(x+6*dx,y,x,y,x,y+6*dy)
        circle((12,12,20,20))
    elif name == "save":
        line(16,4,16,20)
        line(10,15,16,21,22,15)
        line(5,21,5,27,27,27,27,21)
    elif name == "reset":
        pen.arc((6*scale,6*scale,27*scale,27*scale), 195, 510, fill=255, width=2*scale)
        line(4,6,5,14,13,13)
    elif name == "folder":
        line(4,25,4,8,13,8,16,11,27,11,27,14)
        line(4,25,8,15,29,15,25,25,4,25)
    elif name in ("back", "next"):
        x, d = (19,-1) if name=="back" else (13,1)
        line(x,7,x+8*d,16,x,25)
    else:
        raise ValueError(name)
    symbol = Image.new("RGBA", (size, size), color)
    symbol.putalpha(mask.resize(symbol.size, Image.Resampling.LANCZOS))
    photo = ImageTk.PhotoImage(symbol, master=root)
    cache[key] = photo
    return photo


def button_icon(root, name, size=22, color="#52beff"):
    """Własna ikona stanu disabled zapobiega nakładaniu stipple przez Ttk."""
    return (icon(root, name, size, color), "disabled", icon(root, name, size, "#8596a7"))
