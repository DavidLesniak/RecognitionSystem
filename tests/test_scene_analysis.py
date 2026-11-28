from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from model_statistics import read_matrix
from scene_analysis import SceneAnalyzer, crop_bounds


class SceneTests(unittest.TestCase):
    def test_clipped_and_empty_boxes(self):
        self.assertEqual(crop_bounds((-3, 1.5, 8.1, 20), 9, 6), (0, 1, 9, 6))
        for coords in [(9, 1, 11, 2), (2, 4, 3, 2), (float("nan"), 2, 3, 4)]:
            self.assertIsNone(crop_bounds(coords, 9, 6))

    def test_each_result_belongs_to_its_original_crop(self):
        scene = np.arange(6 * 10 * 3, dtype=np.uint8).reshape(6, 10, 3)
        boxes = SimpleNamespace(xyxy=np.array([[7, 2, 15, 5], [0, 1, 2, 3]]),
                                conf=np.array([0.8, 0.9]))
        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        def classify(crop):
            self.assertFalse(np.shares_memory(crop, scene))
            return int(crop[0, 0, 0]), "verified"
        signs = analyzer.analyze(scene, classify)
        self.assertEqual([s.box for s in signs], [(0, 1, 2, 3), (7, 2, 10, 5)])
        self.assertEqual([s.prediction for s in signs], [scene[1, 0, 0], scene[2, 7, 0]])
        self.assertEqual([s.confidence for s in signs], [0.9, 0.8])

    def test_no_boxes_skips_classifier(self):
        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        boxes = SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([]))
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        classify = Mock()
        self.assertEqual(analyzer.analyze(np.zeros((10, 10, 3)), classify), [])
        classify.assert_not_called()

    def test_statistics_use_only_originals(self):
        codes, matrix = read_matrix()
        self.assertEqual(len(codes), 94)
        self.assertEqual(sum(map(sum, matrix)), 4298)
