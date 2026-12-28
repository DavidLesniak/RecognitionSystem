from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scene_analysis import SceneAnalyzer, verified_backup, prepare_fallback_scene, BACKUP_WEIGHTS


def boxes(*rows):
    data = np.array(rows, dtype=float).reshape(-1, 5)
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=data[:, :4], conf=data[:, 4]))]


def verdict(code="D-42", decision="ACCEPT"):
    return SimpleNamespace(class_name=code), {"decision": decision}


class EmptyTests(unittest.TestCase):
    def setUp(self):
        self.scene = np.zeros((500, 700, 3), np.uint8)
        self.analyzer = SceneAnalyzer()
        self.analyzer.detector = Mock()
        self.analyzer.detector.predict.return_value = boxes()
        self.classify = Mock(return_value=verdict())

    def test_small_v3_even_rejected_never_calls_v1(self):
        self.analyzer.detector.predict.side_effect = [boxes([0, 0, 20, 20, .4]), boxes(), boxes()]
        self.classify.return_value = verdict(decision="REJECT")
        with patch("scene_analysis.load_detector") as load:
            sign, = self.analyzer.analyze(self.scene, self.classify)
            load.assert_not_called()
        self.assertEqual(sign.detector_version, "v3")
        self.assertEqual(self.analyzer.detector.predict.call_count, 3)
        self.classify.assert_called_once()

    def test_backup_uses_both_scales_and_is_cached(self):
        scene = np.zeros((1794, 1000, 3), np.uint8)
        _, scale, dx, dy = prepare_fallback_scene(scene, .5)
        recovered = boxes([dx, dy, dx+100*scale, dy+50*scale, .33])
        with patch("scene_analysis.load_detector") as load:
            backup = load.return_value
            backup.predict.side_effect = [boxes(), boxes(), recovered]*2
            for _ in range(2):
                sign, = self.analyzer.analyze(scene, self.classify)
                self.assertEqual((sign.box, sign.detector_version), ((0, 0, 100, 50), "v1"))
            load.assert_called_once_with(BACKUP_WEIGHTS)
            self.assertEqual(backup.predict.call_count, 6)
        self.assertEqual([c.args[0].shape[:2] for c in self.classify.call_args_list],
                         [(50, 100), (54, 108)]*2)

    def test_rejects_mismatch_and_uncertainty(self):
        for first, second, calls in [(verdict(), verdict("D-43"), 2),
                                     (verdict(), verdict(decision="WARN"), 2),
                                     (verdict(decision="REJECT"), verdict(), 1)]:
            classify = Mock(side_effect=[first, second])
            self.assertEqual(verified_backup(self.scene, [((20, 20, 120, 70), .8)], classify), [])
            self.assertEqual(classify.call_count, calls)

    def test_iou_exactly_point_three_suppresses_lower_confidence(self):
        candidates = [((0, 0, 13, 10), .4), ((7, 0, 20, 10), .7)]
        sign, = verified_backup(self.scene, candidates, self.classify)
        self.assertEqual(sign.confidence, .7)
        self.assertEqual(self.classify.call_count, 2)
        self.assertEqual(self.classify.call_args.args[0].shape[:2], (11, 15))

    def test_rejected_candidate_does_not_block_neighbour(self):
        self.classify.side_effect = [verdict(decision="WARN"), verdict(), verdict()]
        candidates = [((0, 0, 100, 50), .91), ((1, 1, 101, 51), .39)]
        sign, = verified_backup(self.scene, candidates, self.classify)
        self.assertEqual(sign.confidence, .39)

    def test_closeup_only_after_unsuccessful_backup(self):
        self.analyzer.backup_detector = Mock()
        self.analyzer.backup_detector.predict.return_value = boxes([10, 10, 150, 100, .9])
        self.classify.side_effect = [verdict(decision="WARN"), verdict()]
        with patch("scene_analysis.looks_like_sign_closeup", return_value=True):
            sign, = self.analyzer.analyze(self.scene, self.classify)
        self.assertEqual(sign.source, "closeup")
        self.assertEqual(self.classify.call_args.args[0].shape, self.scene.shape)
