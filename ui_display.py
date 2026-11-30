"""Rozmiary grafiki Tk na ekranach o podwyższonej gęstości pikseli."""
import sys


def enable_native_dpi():
    """Wywołaj przed utworzeniem pierwszego okna Tk, aby Windows użył pikseli ekranu."""
    if sys.platform != "win32":
        return
    import ctypes

    user32 = ctypes.windll.user32
    try:
        # Windows 10+: DPI monitora, na którym powstaje okno.
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        user32.SetProcessDPIAware()


def pixels(widget, logical_size):
    """Przelicz rozmiar podany dla 96 DPI na piksele używane przez Tk."""
    return max(1, round(logical_size * widget.winfo_fpixels("1i") / 96))
