"""Unit tests for photorealistic identity, skin-tone, temporal and pose upgrades."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2


ROOT = Path(__file__).resolve().parents[1]
SERVER_SOURCE = (ROOT / "server.py").read_text(encoding="utf-8")


def load_server_helpers(names, constants, namespace=None):
    tree = ast.parse(SERVER_SOURCE)
    names = set(names)
    constants = set(constants)
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
    scope = {"np": np, "cv2": cv2, "math": math, "SimpleNamespace": SimpleNamespace}
    if namespace:
        scope.update(namespace)
    exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), scope)
    return scope


def semantic_face(cx=90, cy=90, rx=58, ry=66):
    """106 landmarks with the real eye/brow/lip index positions plus 5-point kps."""
    def circle(center, rx_, ry_, count):
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return np.stack([center[0] + rx_ * np.cos(angles),
                         center[1] + ry_ * np.sin(angles)], axis=1).astype(np.float32)
    outer = circle((cx, cy), rx, ry, 33)
    points = circle((cx, cy), rx * 0.15, ry * 0.15, 106)
    points[0:33] = outer
    points[33:43] = circle((cx - 22, cy - 16), 11, 5.5, 10)
    points[87:97] = circle((cx + 22, cy - 16), 11, 5.5, 10)
    t = np.linspace(0.0, 1.0, 9)
    points[43:52] = np.stack([cx - 34 + 20 * t, cy - 27 - 3 * np.sin(np.pi * t)], axis=1)
    points[97:106] = np.stack([cx + 14 + 20 * t, cy - 27 - 3 * np.sin(np.pi * t)], axis=1)
    points[52:64] = circle((cx, cy + 26), 20, 8, 12)
    points[64:72] = circle((cx, cy + 26), 12, 3.5, 8)
    kps = np.array([[cx - 22, cy - 16], [cx + 22, cy - 16], [cx, cy + 4],
                    [cx - 14, cy + 30], [cx + 14, cy + 30]], dtype=np.float32)
    return SimpleNamespace(
        bbox=np.array([cx - rx, cy - ry, cx + rx, cy + ry], dtype=np.float32),
        kps=kps, landmark_2d_106=points)


class MultiReferenceEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.h = load_server_helpers(
            {"_normalized_reference_embedding", "_average_reference_embedding",
             "_largest_face", "_decode_reference_image", "_build_source_face"},
            {"REFERENCE_EMBEDDING_MIN_NORM", "MAX_REFERENCE_IMAGES",
             "REFERENCE_AVERAGING_ENABLED_DEFAULT"})

    def test_individual_embeddings_are_l2_normalized_and_invalid_ones_rejected(self):
        norm = self.h["_normalized_reference_embedding"]
        vector = norm(SimpleNamespace(normed_embedding=np.array([3.0, 4.0], dtype=np.float32)))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)
        self.assertTrue(np.allclose(vector, [0.6, 0.8], atol=1e-6))
        self.assertIsNone(norm(SimpleNamespace(normed_embedding=np.zeros(4))))
        self.assertIsNone(norm(SimpleNamespace(normed_embedding=np.array([np.nan, 1.0]))))
        self.assertIsNone(norm(SimpleNamespace(normed_embedding=None)))
        self.assertIsNone(norm(SimpleNamespace()))

    def test_average_renormalizes_unit_vectors_and_skips_bad_dimensions(self):
        average = self.h["_average_reference_embedding"]
        faces = [
            SimpleNamespace(normed_embedding=np.array([5.0, 0.0], dtype=np.float32)),
            SimpleNamespace(normed_embedding=np.array([0.0, 2.0], dtype=np.float32)),
            SimpleNamespace(normed_embedding=np.array([0.0, 0.0], dtype=np.float32)),
            SimpleNamespace(normed_embedding=np.array([1.0, 2.0, 3.0], dtype=np.float32)),
        ]
        mean = average(faces)
        self.assertEqual(mean.shape, (2,))
        self.assertAlmostEqual(float(np.linalg.norm(mean)), 1.0, places=6)
        self.assertTrue(np.allclose(mean, [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=1e-6))
        self.assertIsNone(average([]))

    def test_source_face_merges_primary_and_extra_reference_embeddings(self):
        import cv2

        class FakeAnalysis:
            def get(self, image):
                marker = float(np.asarray(image).flat[0])
                if marker == 1:
                    return [SimpleNamespace(bbox=np.array([0, 0, 20, 20], dtype=np.float32),
                                            normed_embedding=np.array([4.0, 0.0]),
                                            kps=np.ones((5, 2), dtype=np.float32), det_score=0.9)]
                if marker == 2:
                    return [SimpleNamespace(bbox=np.array([0, 0, 10, 10], dtype=np.float32),
                                            normed_embedding=np.array([0.0, 7.0]))]
                return []

        primary = np.full((8, 8, 3), 1, dtype=np.uint8)
        extra = np.full((8, 8, 3), 2, dtype=np.uint8)
        no_face = np.full((8, 8, 3), 3, dtype=np.uint8)
        # Default: synthetic/extra references are ignored; only the clean real
        # primary face embedding is used.
        source = self.h["_build_source_face"](FakeAnalysis(), primary, [extra])
        self.assertEqual(source.reference_count, 1)
        self.assertAlmostEqual(float(np.linalg.norm(source.normed_embedding)), 1.0, places=6)
        self.assertTrue(np.allclose(source.normed_embedding, [1.0, 0.0], atol=1e-6))
        self.assertEqual(source.det_score, 0.9)

        # Explicit opt-in still supports genuine multi-angle photos.
        opted_in = self.h["_build_source_face"](
            FakeAnalysis(), primary, [extra, no_face, "does-not-exist.png"],
            allow_references=True)
        self.assertEqual(opted_in.reference_count, 2)
        self.assertAlmostEqual(float(np.linalg.norm(opted_in.normed_embedding)), 1.0, places=6)
        self.assertTrue(np.allclose(opted_in.normed_embedding,
                                    [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=1e-6))
        self.assertEqual(opted_in.det_score, 0.9)

        class NoFaceAnalysis:
            def get(self, image):
                return []

        with self.assertRaises(ValueError):
            self.h["_build_source_face"](NoFaceAnalysis(), primary)


class SkinToneTransferTests(unittest.TestCase):
    def setUp(self):
        self.h = load_server_helpers(
            {"_ema_smooth", "_face_contour_mask", "_feature_lock_mask",
             "_inner_skin_transfer_mask", "_transfer_skin_tone_lab"},
            {"FFHQ_512", "FACE_UPPER_CONTOUR_SCALE", "FACE_LOWER_CONTOUR_SCALE",
             "FACE_UPPER_CONTOUR_RIDGE_RATIO", "FEATURE_LOCK_DILATE_PX",
             "FEATURE_LOCK_LANDMARK_RANGES", "TEMPORAL_EMA_ALPHA",
             "SKIN_TONE_TRANSFER_STRENGTH", "SKIN_TONE_MAX_L_SHIFT",
             "SKIN_TONE_MAX_AB_SHIFT", "SKIN_TONE_L_SCALE_MIN",
             "SKIN_TONE_L_SCALE_MAX", "SKIN_TONE_STATS_EMA_ALPHA",
             "SKIN_TONE_FEATHER_MIN_SIGMA"})

    def test_inner_skin_mask_excludes_eyes_brows_lips_and_hair(self):
        face = semantic_face()
        shape = (180, 180, 3)
        target = np.full(shape, (125, 160, 205), dtype=np.uint8)
        # Paint a dark hair lock over the upper-left forehead region.
        cv2.rectangle(target, (62, 36), (76, 50), (8, 8, 8), -1)
        mask = self.h["_inner_skin_transfer_mask"](face, target, shape)
        feature_lock = self.h["_feature_lock_mask"](face, shape)
        self.assertGreater(int(mask.sum()), 20)
        self.assertEqual(int((mask & feature_lock).sum()), 0)
        # Outside the face contour is never part of the inner skin mask.
        contour = self.h["_face_contour_mask"](face, shape) > 0
        self.assertEqual(int((mask & ~contour).sum()), 0)
        # The dark hair patch pixels are rejected by the luma hair guard.
        self.assertLess(int(mask[38:49, 63:76].sum()), 30)

    def test_lab_transfer_shifts_are_bounded_and_feathered(self):
        face = semantic_face()
        shape = (180, 180, 3)
        target = np.full(shape, (235, 245, 255), dtype=np.uint8)  # very bright warm target
        patch = np.full(shape, (15, 20, 30), dtype=np.uint8)      # very dark cool patch
        result, stats = self.h["_transfer_skin_tone_lab"](
            target, patch, face, previous_stats=None, return_stats=True)
        self.assertEqual(result.shape, patch.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.isfinite(result).all())
        delta = np.asarray(stats["skin_delta"], dtype=np.float32)
        self.assertLessEqual(abs(float(delta[0])), self.h["SKIN_TONE_MAX_L_SHIFT"] + 1e-4)
        self.assertLessEqual(abs(float(delta[1])), self.h["SKIN_TONE_MAX_AB_SHIFT"] + 1e-4)
        self.assertLessEqual(abs(float(delta[2])), self.h["SKIN_TONE_MAX_AB_SHIFT"] + 1e-4)
        self.assertGreaterEqual(float(stats["skin_l_scale"]), self.h["SKIN_TONE_L_SCALE_MIN"] - 1e-6)
        self.assertLessEqual(float(stats["skin_l_scale"]), self.h["SKIN_TONE_L_SCALE_MAX"] + 1e-6)
        # Bounded transfer is a soft nudge, never a full overwrite to the target.
        self.assertLess(float(result[95, 71].mean()), float(patch[95, 71].mean()) + 40.0)
        self.assertGreater(float(result[95, 71].mean()), float(patch[95, 71].mean()))
        # Pixels far outside the face stay byte-identical.
        self.assertTrue(np.array_equal(result[:15], patch[:15]))

    def test_skin_transfer_statistics_use_ema_alpha_075_across_frames(self):
        face = semantic_face()
        shape = (180, 180, 3)
        target_a = np.full(shape, (120, 160, 210), dtype=np.uint8)
        target_b = np.full(shape, (160, 190, 230), dtype=np.uint8)
        patch = np.full(shape, (95, 120, 150), dtype=np.uint8)
        first = self.h["_transfer_skin_tone_lab"](
            target_a, patch, face, previous_stats=None, return_stats=True)[1]
        second = self.h["_transfer_skin_tone_lab"](
            target_b, patch, face, previous_stats=first, return_stats=True)[1]
        current_target = cv2.cvtColor(target_b, cv2.COLOR_BGR2LAB).astype(np.float32)
        expected = self.h["_ema_smooth"](
            current_target.reshape(-1, 3).mean(axis=0),
            first["skin_target_mean"], self.h["SKIN_TONE_STATS_EMA_ALPHA"])
        self.assertAlmostEqual(self.h["SKIN_TONE_STATS_EMA_ALPHA"], 0.75, places=6)
        self.assertTrue(np.allclose(second["skin_target_mean"], expected, atol=0.35))


class TemporalEmaTests(unittest.TestCase):
    def setUp(self):
        self.h = load_server_helpers(
            {"_ema_smooth", "_face_iou", "_one_euro_alpha", "OneEuroFilter2D",
             "_smooth_face_keypoints", "_held_face_from_track"},
            {"ONE_EURO_MIN_CUTOFF", "ONE_EURO_BETA", "ONE_EURO_D_CUTOFF",
             "SCENE_CUT_JUMP_RATIO", "TRACK_HOLD_MAX_FRAMES", "TRACK_HOLD_DECAY",
             "TEMPORAL_EMA_ALPHA"})

    def test_ema_helper_uses_075_current_weight(self):
        ema = self.h["_ema_smooth"]
        self.assertEqual(self.h["TEMPORAL_EMA_ALPHA"], 0.75)
        result = ema(np.array([10.0, 20.0]), np.array([2.0, 4.0]), 0.75)
        self.assertTrue(np.allclose(result, [8.0, 16.0]))
        self.assertTrue(np.allclose(ema(np.array([10.0]), None), [10.0]))
        self.assertTrue(np.allclose(ema(np.array([10.0]), np.array([np.nan])), [10.0]))

    def test_bbox_and_landmark_shape_smooth_with_ema_075(self):
        smooth = self.h["_smooth_face_keypoints"]
        face1 = semantic_face(90, 90, 58, 66)
        tracks = [smooth(face1, [], set(), frame_width=1000, timestamp=0.0)]
        self.assertIsNone(tracks[0]["skin_stats"])
        face2 = semantic_face(150, 90, 58, 66)
        # Make the landmark shape larger on frame two so shape EMA is observable.
        face2.landmark_2d_106 = (face2.landmark_2d_106 - np.array([150, 90], dtype=np.float32)) * 1.4 \
            + np.array([150, 90], dtype=np.float32)
        raw_bbox = face2.bbox.copy()
        raw_shape = face2.landmark_2d_106 - face2.landmark_2d_106.mean(axis=0)
        old_shape = tracks[0]["landmark_shape_ema"]
        tracks = [smooth(face2, tracks, set(), frame_width=1000, timestamp=1 / 30.0)]
        expected_bbox = 0.75 * raw_bbox + 0.25 * np.array([32, 24, 148, 156], dtype=np.float32)
        self.assertTrue(np.allclose(tracks[0]["bbox"], expected_bbox, atol=1e-4))
        self.assertTrue(np.allclose(face2.bbox, expected_bbox, atol=1e-4))
        expected_shape = 0.75 * raw_shape + 0.25 * old_shape
        self.assertTrue(np.allclose(tracks[0]["landmark_shape_ema"], expected_shape, atol=1e-3))
        # Smoothed landmarks keep the filtered centroid and the EMA shape.
        filtered_centroid = face2.landmark_2d_106.mean(axis=0)
        self.assertTrue(np.allclose(face2.landmark_2d_106 - filtered_centroid,
                                    expected_shape, atol=1e-3))


class ExtremePoseTaperTests(unittest.TestCase):
    def setUp(self):
        self.h = load_server_helpers(
            {"_estimate_face_yaw_ratio", "_yaw_blend_multiplier",
             "_estimate_head_pose_degrees", "_head_pose_blend_multiplier"},
            {"YAW_PROFILE_FADE_START", "YAW_EXTREME_RATIO", "YAW_PROFILE_FADE_END",
             "YAW_POSE_MAX_DEGREES", "HEAD_POSE_TAPER_START_DEG", "HEAD_POSE_TAPER_END_DEG"})

    def test_yaw_and_pitch_taper_smoothly_above_55_degrees(self):
        taper = self.h["_head_pose_blend_multiplier"]
        self.assertEqual(self.h["HEAD_POSE_TAPER_START_DEG"], 55.0)
        self.assertEqual(taper(55.0, 0.0), 1.0)
        self.assertEqual(taper(0.0, 55.0), 1.0)
        self.assertEqual(taper(-55.0, 0.0), 1.0)
        self.assertLess(taper(56.0, 0.0), 1.0)
        self.assertLess(taper(0.0, -60.0), 1.0)
        self.assertGreater(taper(60.0, 0.0), 0.0)
        self.assertGreater(taper(0.0, 60.0), 0.0)
        self.assertAlmostEqual(taper(67.5, 0.0), 0.5, places=6)
        self.assertEqual(taper(80.0, 0.0), 0.0)
        self.assertEqual(taper(0.0, 80.0), 0.0)
        self.assertEqual(taper(95.0, 0.0), 0.0)
        values = [taper(angle, 0.0) for angle in range(55, 81)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        # The extreme of yaw/pitch governs the taper.
        self.assertAlmostEqual(taper(10.0, 70.0), taper(70.0, 0.0), places=6)

    def test_pose_metadata_and_five_point_fallback_estimate_degrees(self):
        estimate = self.h["_estimate_head_pose_degrees"]
        with_pose = SimpleNamespace(pose=np.array([12.0, -63.0, 4.0], dtype=np.float32),
                                    kps=np.zeros((5, 2), dtype=np.float32))
        yaw, pitch = estimate(with_pose)
        self.assertAlmostEqual(yaw, 63.0, places=5)
        self.assertAlmostEqual(pitch, 12.0, places=5)
        # Extreme side-profile five-point fallback (nose overlaps right eye).
        kps = np.array([[100, 100], [140, 100], [140, 104], [106, 142], [134, 142]],
                       dtype=np.float32)
        profile = SimpleNamespace(kps=kps)
        yaw, pitch = estimate(profile)
        self.assertGreater(yaw, 55.0)
        self.assertLess(self.h["_head_pose_blend_multiplier"](yaw, pitch), 1.0)


if __name__ == "__main__":
    unittest.main()
