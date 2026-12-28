"""Test interfejsu i lokalnych modeli w wypakowanym wydaniu."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from app import ImageViewer, read_image
from recognition_history import RecognitionHistory
from version import VERSION


def run(window, directory):
    demo = Path(sys.executable).parent / "Demo" if getattr(sys, "frozen", False) else Path("dist/RecognitionSystem/Demo")
    report = {"version": VERSION, "photos": {}}
    failures = []

    def wait(ready):
        deadline = time.monotonic() + 180
        while not ready():
            window.update()
            if time.monotonic() > deadline:
                raise TimeoutError("Przekroczono czas oczekiwania na analizę.")
            time.sleep(0.01)
        window.update()
        if failures:
            raise failures[0]

    window.report_callback_exception = lambda typ, value, tb: failures.append(value)
    with TemporaryDirectory(dir=directory) as tmp:
        history = Path(tmp) / "history.sqlite3"
        viewer = ImageViewer(window, history_path=history)
        try:
            for name, expected in (("02-B-20.jpg", "B-20"), ("03-D-1.jpg", "D-1"), ("06-C-12.jpg", None),
                                   ("07-D-42.jpg", "D-42")):
                with patch("app.filedialog.askopenfilename", return_value=str(demo / name)):
                    viewer.open_button.invoke()
                viewer.classify_button.invoke()
                wait(lambda: viewer.scene_future is None)
                report["photos"][name] = [
                    [s.detector_version, s.prediction.class_name, s.assessment["decision"], round(s.confidence, 4)]
                    for s in viewer.signs]
                detector = "v1" if name == "07-D-42.jpg" else "v3"
                if expected and not any(s.prediction.class_name == expected
                                        and s.detector_version == detector
                                        and s.assessment["decision"] == "ACCEPT" for s in viewer.signs):
                    raise RuntimeError(f"{name}: {viewer.status.get()} {report}")
                if name == "02-B-20.jpg":
                    viewer.heat_button.invoke()
                    wait(lambda: viewer.heat_future is None)
                    if viewer.heatmap is None:
                        raise RuntimeError(viewer.status.get())
                    report["grad_cam"] = list(viewer.heatmap.shape)
                    saved = Path(tmp) / "Próba zapisu.png"
                    with patch("app.filedialog.asksaveasfilename", return_value=str(saved)):
                        viewer.save_button.invoke()
                    np.testing.assert_array_equal(read_image(saved), viewer.result)
                    report["export"] = json.loads(saved.with_suffix(".json").read_text("utf-8"))["source_name"]
            report["device"] = str(viewer.scene_analyzer.detector.device)
            report["backup_device"] = str(viewer.scene_analyzer.backup_detector.device)
            if report["device"] != "cpu" or report["backup_device"] != "cpu":
                raise RuntimeError(report)
            viewer.dashboard.show("Statystyki")
            viewer.dashboard.show("Historia")
            wait(lambda: True)
            rows = RecognitionHistory(history).page()
            report["history"] = len(rows)
            if len(rows) != sum(map(len, report["photos"].values())) or not all(r[6] for r in rows):
                raise RuntimeError(f"Historia: {report}")
        finally:
            viewer.close()
    (directory / "self-test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
