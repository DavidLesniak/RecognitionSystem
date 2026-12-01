"""Sprawdzenia nieokreślonego wskaźnika analizy YOLO/CNN."""

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

from app import ImageViewer
from classifier_adapter import Prediction


class AnalysisProgressTests(unittest.TestCase):
    def setUp(self):
        self.history_directory = TemporaryDirectory()
        self.addCleanup(self.history_directory.cleanup)
        history_path = Path(self.history_directory.name) / "history.sqlite3"
        self.root = tk.Tk()
        self.root.withdraw()
        self.viewer = ImageViewer(self.root, history_path=history_path)
        self.viewer.image = np.full((24, 32, 3), 100, np.uint8)
        self.viewer.reset()
        self.root.update()

    def tearDown(self):
        try:
            if self.root.winfo_exists():
                self.viewer.close()
        except tk.TclError:
            pass

    def wait_until(self, condition, timeout=2):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.005)
        self.assertTrue(condition())

    def assert_progress_visible(self):
        self.assertTrue(self.viewer.analysis_progress_running)
        self.assertEqual(self.viewer.analysis_progress.winfo_manager(), "place")
        self.assertEqual(str(self.viewer.analysis_progress.cget("mode")), "indeterminate")
        self.assertEqual(self.viewer.analysis_progress.cget("style"),
                         "Analysis.Horizontal.TProgressbar")

    def assert_progress_stopped(self):
        self.assertFalse(self.viewer.analysis_progress_running)
        self.assertEqual(self.viewer.analysis_progress.winfo_manager(), "")

    def test_scene_progress_stops_for_no_detection_and_error_then_restarts(self):
        slot_height = self.viewer.analysis_progress_slot.winfo_height()

        no_detection = Future()
        with patch.object(self.viewer.classification_executor, "submit", return_value=no_detection):
            self.viewer.start_classification()
        self.assert_progress_visible()
        no_detection.set_result([])
        self.wait_until(lambda: self.viewer.scene_future is None)
        self.assert_progress_stopped()
        self.assertEqual(self.viewer.decision_panel.title.cget("text"), "Brak rozpoznania")
        self.assertEqual(self.viewer.analysis_progress_slot.winfo_height(), slot_height)

        failed = Future()
        with patch.object(self.viewer.classification_executor, "submit", return_value=failed):
            self.viewer.start_classification()
        self.assert_progress_visible()
        failed.set_exception(RuntimeError("usterka testowa"))
        self.wait_until(lambda: self.viewer.scene_future is None)
        self.assert_progress_stopped()
        self.assertEqual(self.viewer.decision_panel.title.cget("text"), "Błąd analizy")

    def test_crop_progress_stops_on_success_and_input_change(self):
        prediction = Prediction(0, "B-20", 0.98, (0.98, 0.02))
        assessment = {"decision": "ACCEPT", "margin": 0.96, "entropy": 0.08}
        self.viewer.selected_sign = 0
        self.viewer.classifier = SimpleNamespace(class_names=("B-20", "A-7"))
        self.viewer.sign_labels = {"B-20": "STOP"}
        self.viewer.source_path = Path("test.png")

        completed = Future()
        with patch.object(self.viewer.classification_executor, "submit", return_value=completed):
            self.viewer.start_classification()
        self.assert_progress_visible()
        completed.set_result((prediction, assessment))
        self.wait_until(lambda: self.viewer.classification_future is None)
        self.assert_progress_stopped()
        self.assertIs(self.viewer.current_prediction, prediction)

        pending = Future()
        with patch.object(self.viewer.classification_executor, "submit", return_value=pending):
            self.viewer.start_classification()
        self.assert_progress_visible()
        self.viewer.variables["brightness"].set(10)
        self.root.update_idletasks()
        self.assert_progress_stopped()

    def test_close_stops_running_progress(self):
        pending = Future()
        with patch.object(self.viewer.classification_executor, "submit", return_value=pending):
            self.viewer.start_classification()
        self.assert_progress_visible()
        self.viewer.close()
        self.assertFalse(self.viewer.analysis_progress_running)


if __name__ == "__main__":
    unittest.main()
