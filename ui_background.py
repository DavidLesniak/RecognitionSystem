"""Statyczne tła okna. Przeliczane wyłącznie po zmianie rozmiaru."""
import tkinter as tk

from PIL import Image, ImageColor, ImageTk


WORKSPACE = ("#203a4e", "#173045", "#173247", "#192b3a",
             "#121b28", "#121c29", "#15212c", "#101923")
HEADER = ("#2b5276", "#213f5b", "#1a2e43", "#182331",
          "#233e57", "#1e3448", "#192a3b", "#182331")


class GradientCanvas(tk.Canvas):
    def __init__(self, parent, colors=WORKSPACE, **options):
        super().__init__(parent, bg=colors[-1], bd=0, highlightthickness=0, **options)
        self._texture = Image.new("RGB", (4, 2))
        self._texture.putdata([ImageColor.getrgb(color) for color in colors])
        self._samples = self._texture.resize((96, 48), Image.Resampling.BICUBIC)
        self._item = self.create_image(0, 0, anchor="nw")
        self._photo = None
        self._paint_job = None
        self.bind("<Configure>", self._resize, add="+")

    def backdrop_color(self, x, y):
        """Kolor tła pod rogiem nieprzezroczystego widgetu Tk."""
        px = max(0, min(95, int(96 * x / max(1, self.winfo_width()))))
        py = max(0, min(47, int(48 * y / max(1, self.winfo_height()))))
        return self._samples.getpixel((px, py))

    def _resize(self, event):
        if self._paint_job is not None:
            self.after_cancel(self._paint_job)
        self._paint_job = self.after(65, self._paint, (event.width, event.height))

    def _paint(self, size):
        self._paint_job = None
        if self._photo and (self._photo.width(), self._photo.height()) == size:
            return
        self._photo = ImageTk.PhotoImage(self._texture.resize(size, Image.Resampling.BICUBIC), master=self)
        self.itemconfigure(self._item, image=self._photo)

    def destroy(self):
        if self._paint_job is not None:
            self.after_cancel(self._paint_job)
        super().destroy()
