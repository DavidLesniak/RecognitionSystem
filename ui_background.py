"""Statyczne tła okna. Przeliczane wyłącznie po zmianie rozmiaru."""
import tkinter as tk

from PIL import Image, ImageColor, ImageTk


WORKSPACE = ("#203a4e", "#173045", "#173247", "#192b3a",
             "#121b28", "#121c29", "#15212c", "#101923")
HEADER = ("#2b5276", "#213f5b", "#1a2e43", "#182331",
          "#233e57", "#1e3448", "#192a3b", "#182331")


class GradientCanvas(tk.Canvas):
    def __init__(self, parent, colors=WORKSPACE, *, resampling=Image.Resampling.BICUBIC, **options):
        super().__init__(parent, bg=colors[-1], bd=0, highlightthickness=0, **options)
        self._resampling = resampling
        self._texture = Image.new("RGB", (4, 2))
        self._texture.putdata([ImageColor.getrgb(color) for color in colors])
        self._item = self.create_image(0, 0, anchor="nw")
        self._photo = None
        self._paint_job = None
        self.bind("<Configure>", self._resize, add="+")

    def backdrop_region(self, x, y, width, height):
        """Ten sam wycinek gradientu, który widać pod zaokrąglonym rogiem karty."""
        x, y = max(x, 0), max(y, 0)
        sx = self._texture.width / max(self.winfo_width(), x + width)
        sy = self._texture.height / max(self.winfo_height(), y + height)
        box = (x * sx, y * sy, min(self._texture.width, (x + width) * sx),
               min(self._texture.height, (y + height) * sy))
        return self._texture.resize((width, height), self._resampling, box)

    def _resize(self, event):
        if self._paint_job is not None:
            self.after_cancel(self._paint_job)
        self._paint_job = self.after(65, self._paint, (event.width, event.height))

    def _paint(self, size):
        self._paint_job = None
        if self._photo and (self._photo.width(), self._photo.height()) == size:
            return
        self._photo = ImageTk.PhotoImage(self._texture.resize(size, self._resampling), master=self)
        self.itemconfigure(self._item, image=self._photo)

    def destroy(self):
        if self._paint_job is not None:
            self.after_cancel(self._paint_job)
        super().destroy()
