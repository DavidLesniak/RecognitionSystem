"""Krótkie objaśnienia miar w panelu rozpoznawania, historii i statystykach."""

import tkinter as tk

from ui_icons import icon


EXPLANATIONS = {
    "Trafność": (
        "Jaki procent wszystkich znaków ze zbioru testowego CNN rozpoznał poprawnie? "
        "Każde testowe zdjęcie liczy się tak samo."
    ),
    "Precyzja": (
        "Gdy model wskazał STOP, jak często rzeczywiście był to STOP? "
        "Tak liczymy precyzję osobno dla każdego rodzaju znaku. Kafelek pokazuje średnią z klas."
    ),
    "Czułość": (
        "Ze wszystkich prawdziwych znaków STOP w zbiorze testowym, jaki procent model nazwał STOP? "
        "Tak liczymy czułość dla każdego rodzaju znaku, a następnie uśredniamy wyniki klas."
    ),
    "F1": (
        "Łączy precyzję i czułość. Wynik jest wysoki, gdy model rozpoznaje większość znaków "
        "danej klasy i rzadko przypisuje do niej inne znaki. Liczymy F1 osobno dla każdej "
        "klasy (średnia harmoniczna), a potem uśredniamy wyniki klas."
    ),
    "Średnia makro": (
        "Każdy rodzaj znaku ma taki sam wpływ na średnią. Jeśli zdjęć znaku STOP jest "
        "dziesięć razy więcej niż zdjęć znaku parkingu, wyniki obu klas nadal mają taką samą wagę."
    ),
    "Pewność modelu": (
        "Wynik, który CNN przypisał wybranemu znakowi. Pokazujemy jedno miejsce po przecinku, "
        "więc np. 99,994% wyświetla się jako 100,0%. Nawet przy takim wyniku model może się pomylić."
    ),
    "Decyzja": (
        "Weryfikator ocenia wynik dla tego znaku na podstawie pewności, marginesu i entropii.\n\n"
        "ACCEPT – wynik spełnia progi akceptacji.\nWARN – wynik budzi wątpliwości.\n"
        "REJECT – weryfikator odrzuca wynik jako zbyt niepewny.\n\n"
        "Nawet znak z decyzją ACCEPT może być rozpoznany błędnie."
    ),
    "Margines": (
        "O ile pierwszy typ modelu wyprzedza drugi? Jeśli STOP dostał 80%, a następny znak "
        "15%, margines wynosi 65 punktów procentowych. Mały margines oznacza, że dwa znaki "
        "mają podobne wyniki."
    ),
    "Entropia": (
        "Pokazuje, jak rozkładają się wyniki między wszystkimi rodzajami znaków. Wartość "
        "bliska zeru oznacza, że jeden znak wyraźnie dominuje. Wyższa wartość oznacza, "
        "że model rozważa więcej możliwości lub ocenia je bardziej równomiernie."
    ),
    "Macierz pomyłek": (
        "Wiersz oznacza rzeczywisty znak, a kolumna wskazanie CNN. Liczba na ich "
        "przecięciu mówi, ile zdjęć dało taki wynik. Niebieskie pola na przekątnej to "
        "trafienia, bursztynowe poza przekątną to pomyłki. Puste pole oznacza zero.\n\n"
        "Pierwszy widok obejmuje klasy z najczęstszych pomyłek. Wybierz „Wszystkie”, "
        "aby sprawdzić każdą klasę, lub „Przykłady błędów”, aby porównać zdjęcia."
    ),
    "Mapa Grad-CAM": (
        "Dla znaku wskazanego przez CNN mapa podświetla fragmenty zdjęcia, które najsilniej "
        "wspierają to rozpoznanie. Ciepłe, jasne kolory oznaczają silniejsze wsparcie, "
        "a ciemne — słabsze.\n\n"
        "Komunikat o braku dodatniego sygnału oznacza, że użyta warstwa nie wskazała "
        "fragmentu, który dodatnio wspiera ten wynik. Wynik może być błędny nawet przy "
        "wyraźnej mapie."
    ),
}


class _HelpPopup(tk.Frame):
    """Jedna nakładka na okno aplikacji, bez przejmowania fokusu i zmiany układu."""

    def __init__(self, window):
        super().__init__(window, bg="#192b41", padx=12, pady=9,
                         highlightthickness=1, highlightbackground="#416486")
        self.owner = None
        self.pinned = False
        self.heading = tk.Label(self, bg=self["bg"], fg="#78d3ff", font=("Segoe UI", 10, "bold"))
        self.heading.pack(anchor="w")
        self.body = tk.Label(self, bg=self["bg"], fg="#eef6ff", justify="left", font=("Segoe UI", 10))
        self.body.pack(anchor="w", pady=(3, 0))
        window.bind("<ButtonPress-1>", self._outside_click, add="+")
        window.bind("<Escape>", lambda event: self.close(), add="+")
        window.bind("<Unmap>", self._on_unmap, add="+")

    def _outside_click(self, event):
        if self.owner is not None and event.widget not in (self, self.heading, self.body):
            if event.widget is self.owner and isinstance(self.owner, HelpButton):
                return
            self.close()

    def _on_unmap(self, event):
        if event.widget is self.owner:
            self.close()

    def close(self):
        self.owner = None
        self.pinned = False
        self.place_forget()

    def show(self, widget, topic, x, y, pinned):
        window = self.master
        self.owner = widget
        self.pinned = pinned
        self.heading.configure(text=topic)
        self.body.configure(text=EXPLANATIONS[topic], wraplength=max(100, min(315, window.winfo_width()-52)))
        # Współrzędne kontrolki są lokalne. Nakładka mieści się także przy krawędzi okna.
        left = widget.winfo_rootx() - window.winfo_rootx() + x
        below = widget.winfo_rooty() - window.winfo_rooty() + y
        self.update_idletasks()
        width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        left = min(left, window.winfo_width() - width - 6)
        top = below + 5
        if top + height > window.winfo_height() - 6:
            top = below - height - 28
        self.place(x=max(6, left), y=max(6, top))
        self.lift()


def show_help(widget, topic, x, y, *, pinned=True):
    window = widget.winfo_toplevel()
    popup = getattr(window, "_metric_help", None)
    if popup is None:
        window._metric_help = popup = _HelpPopup(window)
    popup.show(widget, topic, x, y, pinned)
    return popup


class HelpButton(tk.Canvas):
    def __init__(self, parent, topic, *, background):
        glyph = icon(parent, "help", 20, "#a3bed5")
        super().__init__(parent, width=glyph.width(), height=glyph.height(), bg=background, borderwidth=0,
                         highlightthickness=0, takefocus=True, cursor="hand2")
        self.topic = topic
        self.pending = None
        self._glyph = glyph
        self._focus_glyph = icon(parent, "help", 20, "#67d5ff")
        self._mark = self.create_image(0, 0, image=glyph, anchor="nw")
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<FocusIn>", lambda event: self.itemconfigure(self._mark, image=self._focus_glyph))
        self.bind("<FocusOut>", self._focus_out)
        for sequence in ("<ButtonRelease-1>", "<Return>", "<space>"):
            self.bind(sequence, self._open)
        self.bind("<Unmap>", self._cancel_timer)
        self.bind("<Destroy>", self._cancel_timer)

    def _cancel_timer(self, event=None):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None

    def _enter(self, event):
        self._cancel_timer()
        self.pending = self.after(350, self._hover)

    def _hover(self):
        self.pending = None
        popup = getattr(self.winfo_toplevel(), "_metric_help", None)
        if not (popup and popup.owner is self and popup.pinned):
            show_help(self, self.topic, 0, self.winfo_height(), pinned=False)

    def _leave(self, event):
        self._cancel_timer()
        popup = getattr(self.winfo_toplevel(), "_metric_help", None)
        if popup and popup.owner is self and not popup.pinned:
            popup.close()

    def _focus_out(self, event):
        self.itemconfigure(self._mark, image=self._glyph)
        popup = getattr(self.winfo_toplevel(), "_metric_help", None)
        if popup and popup.owner is self:
            popup.close()

    def _open(self, event):
        self._cancel_timer()
        self.focus_set()
        popup = getattr(self.winfo_toplevel(), "_metric_help", None)
        if popup and popup.owner is self and popup.pinned:
            popup.close()
        else:
            show_help(self, self.topic, 0, self.winfo_height())
        return "break"
