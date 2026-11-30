"""Lokalne archiwum rozpoznań. Każdy wynik i jego miniatura tworzą jeden rekord."""
from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import sqlite3

from PIL import Image, ImageOps


def default_history_path():
    directory = os.getenv("LOCALAPPDATA") or os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(directory) / "RecognitionSystem" / "history.sqlite3"


class RecognitionHistory:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_history_path()

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=1)
        try:
            db.execute("""CREATE TABLE IF NOT EXISTS recognitions (
                id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL, filename TEXT NOT NULL,
                sign TEXT NOT NULL, confidence REAL NOT NULL, decision TEXT NOT NULL, thumbnail BLOB
            )""")
        except sqlite3.Error:
            db.close()
            raise
        return db

    def append(self, when, filename, sign, confidence, decision, image):
        thumbnail = None
        if image is not None:
            source = image if isinstance(image, Image.Image) else Image.fromarray(image)
            data = BytesIO()
            ImageOps.contain(source.convert("RGB"), (64, 48)).save(data, format="PNG")
            thumbnail = data.getvalue()
        with closing(self._connect()) as db, db:
            db.execute("""INSERT INTO recognitions
                (recorded_at, filename, sign, confidence, decision, thumbnail)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (when.isoformat(timespec="seconds"), filename, sign, float(confidence), decision, thumbnail))

    def page(self, before=None, limit=100):
        """Stronicowanie po ID zachowuje kolejność również przy identycznej sekundzie zapisu."""
        query = "SELECT id, recorded_at, filename, sign, confidence, decision, thumbnail FROM recognitions"
        params = ()
        if before is not None:
            query += " WHERE id < ?"
            params = (before,)
        with closing(self._connect()) as db:
            return db.execute(query + " ORDER BY id DESC LIMIT ?", (*params, limit)).fetchall()
