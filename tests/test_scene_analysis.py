from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from classifier_adapter import V7_CLASSES, load_class_names
from model_statistics import read_matrix
from scene_analysis import (SceneAnalyzer, crop_bounds, looks_like_sign_closeup,
                            prepare_fallback_scene)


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
        analyzer.backup_detector = Mock()
        analyzer.backup_detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        def classify(crop):
            self.assertFalse(np.shares_memory(crop, scene))
            return int(crop[0, 0, 0]), "verified"
        signs = analyzer.analyze(scene, classify)
        self.assertEqual([s.box for s in signs], [(0, 1, 2, 3), (7, 2, 10, 5)])
        self.assertEqual([s.prediction for s in signs], [scene[1, 0, 0], scene[2, 7, 0]])
        self.assertEqual([s.confidence for s in signs], [0.9, 0.8])
        self.assertEqual([s.source for s in signs], ["yolo", "yolo"])

    def test_no_boxes_skips_classifier(self):
        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        boxes = SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([]))
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        analyzer.backup_detector = Mock()
        analyzer.backup_detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        classify = Mock()
        self.assertEqual(analyzer.analyze(np.zeros((10, 10, 3)), classify), [])
        classify.assert_not_called()

    def test_second_padding_scale_recovers_after_only_small_detections(self):
        scene = np.zeros((1794, 1000, 3), dtype=np.uint8)
        target_box = (100, 200, 600, 700)
        _, scale, offset_x, offset_y = prepare_fallback_scene(
            scene, content_height=0.50)
        canvas_box = [
            offset_x + target_box[0] * scale,
            offset_y + target_box[1] * scale,
            offset_x + target_box[2] * scale,
            offset_y + target_box[3] * scale,
        ]
        empty = [SimpleNamespace(
            boxes=SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([])))]
        small = [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=np.array([[10, 10, 20, 20]], dtype=float),
            conf=np.array([0.6])))]
        recovered = [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=np.array([canvas_box]), conf=np.array([0.9])))]

        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        analyzer.detector.predict.side_effect = [small, empty, recovered]
        classify = Mock(return_value=("D-18", "verified"))

        signs = analyzer.analyze(scene, classify)

        self.assertEqual(analyzer.detector.predict.call_count, 3)
        self.assertEqual([sign.box for sign in signs],
                         [(10, 10, 20, 20), target_box])
        self.assertEqual([sign.confidence for sign in signs], [0.6, 0.9])

    def test_second_padding_scale_stops_after_large_detection(self):
        scene = np.zeros((1794, 1000, 3), dtype=np.uint8)
        target_box = (100, 200, 600, 700)
        _, scale, offset_x, offset_y = prepare_fallback_scene(scene)
        canvas_box = [
            offset_x + target_box[0] * scale,
            offset_y + target_box[1] * scale,
            offset_x + target_box[2] * scale,
            offset_y + target_box[3] * scale,
        ]
        empty = [SimpleNamespace(
            boxes=SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([])))]
        detected = [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=np.array([canvas_box]), conf=np.array([0.9])))]

        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        analyzer.detector.predict.side_effect = [empty, detected]

        signs = analyzer.analyze(scene, Mock(return_value=("D-18", "verified")))

        self.assertEqual(analyzer.detector.predict.call_count, 2)
        self.assertEqual([sign.box for sign in signs], [target_box])

    def test_large_central_sign_uses_tentative_whole_image_fallback(self):
        scene = np.zeros((240, 320, 3), dtype=np.uint8)
        centre = np.array([
            [120, 35], [200, 35], [235, 70], [235, 170],
            [200, 205], [120, 205], [85, 170], [85, 70],
        ])
        cv2.fillPoly(scene, [centre], (0, 0, 220))
        cv2.rectangle(scene, (145, 80), (175, 160), (245, 245, 245), -1)
        self.assertTrue(looks_like_sign_closeup(scene))

        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        boxes = SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([]))
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        analyzer.backup_detector = Mock()
        analyzer.backup_detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        classify = Mock(return_value=("B-20", "tentative"))

        signs = analyzer.analyze(scene, classify)

        self.assertEqual(len(signs), 1)
        self.assertEqual(signs[0].box, (0, 0, 320, 240))
        self.assertIsNone(signs[0].confidence)
        self.assertEqual(signs[0].source, "closeup")
        classified_image, = classify.call_args.args
        self.assertFalse(np.shares_memory(classified_image, scene))
        np.testing.assert_array_equal(classified_image, scene)

    def test_small_sign_in_wide_scene_does_not_classify_whole_photo(self):
        scene = np.zeros((300, 900, 3), dtype=np.uint8)
        cv2.circle(scene, (450, 100), 45, (220, 0, 0), thickness=-1)
        self.assertFalse(looks_like_sign_closeup(scene))

        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        boxes = SimpleNamespace(xyxy=np.empty((0, 4)), conf=np.array([]))
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        analyzer.backup_detector = Mock()
        analyzer.backup_detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        classify = Mock()

        self.assertEqual(analyzer.analyze(scene, classify), [])
        classify.assert_not_called()

    def test_yolo_box_takes_precedence_over_closeup_fallback(self):
        scene = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(scene, (100, 100), 75, (220, 0, 0), thickness=-1)
        analyzer = SceneAnalyzer()
        analyzer.detector = Mock()
        boxes = SimpleNamespace(xyxy=np.array([[50, 50, 150, 150]]),
                                conf=np.array([0.75]))
        analyzer.detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        analyzer.backup_detector = Mock()
        analyzer.backup_detector.predict.return_value = [SimpleNamespace(boxes=boxes)]
        classify = Mock(return_value=("C-13", "verified"))

        signs = analyzer.analyze(scene, classify)

        self.assertEqual(len(signs), 1)
        self.assertEqual(signs[0].box, (50, 50, 150, 150))
        self.assertEqual(signs[0].confidence, 0.75)
        self.assertEqual(signs[0].source, "yolo")
        self.assertEqual(classify.call_count, 1)
        self.assertEqual(classify.call_args.args[0].shape, (100, 100, 3))

    def test_uniform_colours_and_unmarked_blocks_are_not_closeups(self):
        for colour in ((0, 0, 220), (220, 0, 0), (0, 220, 220)):
            with self.subTest(colour=colour, layout="uniform"):
                scene = np.full((160, 200, 3), colour, dtype=np.uint8)
                self.assertFalse(looks_like_sign_closeup(scene))
            with self.subTest(colour=colour, layout="central block"):
                scene = np.full((200, 240, 3), 100, dtype=np.uint8)
                cv2.rectangle(scene, (55, 35), (185, 165), colour, -1)
                self.assertFalse(looks_like_sign_closeup(scene))

        backdrop = np.full((180, 240, 3), 245, dtype=np.uint8)
        cv2.circle(backdrop, (120, 90), 35, (0, 0, 220), -1)
        self.assertFalse(looks_like_sign_closeup(backdrop))

    def test_contrasting_rim_and_neutral_marked_face_are_closeups(self):
        warning = np.zeros((220, 240, 3), dtype=np.uint8)
        outer = np.array([[120, 15], [225, 190], [15, 190]])
        inner = np.array([[120, 50], [190, 170], [50, 170]])
        cv2.fillPoly(warning, [outer], (0, 0, 220))
        cv2.fillPoly(warning, [inner], (0, 210, 230))
        self.assertTrue(looks_like_sign_closeup(warning))

        information = np.full((180, 320, 3), 80, dtype=np.uint8)
        cv2.rectangle(information, (12, 12), (308, 168), (230, 230, 230), -1)
        cv2.rectangle(information, (80, 70), (240, 110), (20, 20, 20), -1)
        self.assertTrue(looks_like_sign_closeup(information))

    def test_darkened_coloured_closeup_is_normalized_for_geometry_only(self):
        scene = np.full((300, 340, 3), 60, dtype=np.uint8)
        cv2.rectangle(scene, (18, 15), (322, 285), (190, 75, 20), -1)
        cv2.rectangle(scene, (110, 65), (230, 235), (225, 225, 225), -1)
        gamma_lut = np.round(
            255 * (np.arange(256) / 255.0) ** 3).astype(np.uint8)

        self.assertTrue(looks_like_sign_closeup(cv2.LUT(scene, gamma_lut)))

    def test_large_light_board_may_have_irregular_bright_background_connection(self):
        scene = np.full((260, 600, 3), (180, 110, 45), dtype=np.uint8)
        cv2.rectangle(scene, (18, 18), (582, 250), (225, 225, 225), -1)
        cv2.rectangle(scene, (35, 35), (565, 233), (245, 245, 245), -1)
        cv2.rectangle(scene, (190, 85), (410, 165), (25, 25, 25), -1)
        # Jasne tło połączone z tarczą psuje kolistość konturu HSV.
        cv2.fillPoly(scene, [np.array([[18, 18], [150, 0], [300, 18]])],
                     (245, 245, 245))
        self.assertTrue(looks_like_sign_closeup(scene))

    def test_large_light_region_without_internal_marking_is_not_a_closeup(self):
        scene = np.full((260, 600, 3), (180, 110, 45), dtype=np.uint8)
        cv2.rectangle(scene, (18, 18), (582, 250), (245, 245, 245), -1)
        self.assertFalse(looks_like_sign_closeup(scene))

    def test_tiny_but_marked_closeup_is_not_rejected_by_size_alone(self):
        scene = np.zeros((22, 24, 3), dtype=np.uint8)
        cv2.circle(scene, (12, 11), 10, (0, 0, 220), -1)
        cv2.rectangle(scene, (5, 9), (19, 13), (245, 245, 245), -1)
        self.assertTrue(looks_like_sign_closeup(scene))

    def test_extreme_panorama_is_rejected_before_resizing(self):
        panorama = np.zeros((48, 100_000, 3), dtype=np.uint8)
        self.assertFalse(looks_like_sign_closeup(panorama))

    def test_statistics_use_only_originals(self):
        codes, matrix = read_matrix()
        self.assertEqual(codes, load_class_names(V7_CLASSES))
        self.assertEqual(sum(map(sum, matrix)), 4323)
