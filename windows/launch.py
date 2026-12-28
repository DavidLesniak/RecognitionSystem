"""Punkt wejścia wydania Windows. Ustaw ścieżki przed importem modeli."""
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys
import traceback


def main():
    directory = Path(os.environ["LOCALAPPDATA"]) / "RecognitionSystem"
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(directory), MPLCONFIGDIR=str(directory / "matplotlib"),
                      KERAS_HOME=str(directory / "keras"), KERAS_BACKEND="tensorflow",
                      TORCH_HOME=str(directory / "torch"))
    # Proces bez konsoli: biblioteki ML oczekują działających strumieni.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout

    import tkinter as tk
    from app import ImageViewer, enable_native_dpi
    enable_native_dpi()
    window = tk.Tk()
    if sys.argv[1:] == ["--self-test"]:
        from windows.check import run
        from concurrent.futures import Future
        from unittest.mock import patch

        def log_error(future, error):
            with (directory / "self-test-error.txt").open("a", encoding="utf-8") as log:
                traceback.print_exception(error, file=log)
            original(future, error)

        original = Future.set_exception
        window.withdraw()
        with patch.object(Future, "set_exception", log_error):
            run(window, directory)
    else:
        ImageViewer(window)
        window.mainloop()


if __name__ == "__main__":
    freeze_support()
    try:
        main()
    except Exception:
        if sys.argv[1:] != ["--self-test"]:
            raise
        report = Path(os.environ["LOCALAPPDATA"]) / "RecognitionSystem" / "self-test-error.txt"
        with report.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        sys.exit(1)
