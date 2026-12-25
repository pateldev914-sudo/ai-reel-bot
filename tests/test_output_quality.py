import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "server.py").read_text(encoding="utf-8")


class OutputQualityTests(unittest.TestCase):
    def test_local_worker_keeps_hd_and_original_audio_encoding(self):
        self.assertRegex(SOURCE, r"MAX_LONG_EDGE\s*=.*1920")
        self.assertIn("'-preset', 'medium'", SOURCE)
        self.assertIn("'-crf', '18'", SOURCE)
        self.assertIn("'-pix_fmt', 'yuv420p'", SOURCE)
        self.assertIn("'-c:a', 'aac', '-b:a', '192k'", SOURCE)
        self.assertIn("audio_offset = trim_frames / fps", SOURCE)

    def test_roll_detection_rotates_the_whole_frame_before_upright_inference(self):
        self.assertIn("FRAME_UPRIGHT_ROLL_DEG = 18.0", SOURCE)
        self.assertIn("rotation = _upright_rotation_for_roll(_dominant_face_roll(faces))", SOURCE)
        self.assertIn("upright_frame = _rotate_frame_upright(frame, rotation)", SOURCE)
        self.assertIn("upright_faces = analysis.get(upright_frame) or []", SOURCE)
        self.assertIn("_restore_upright_frame(frame, upright_angle, (width, height))", SOURCE)

    def filter_helpers(self):
        tree = ast.parse(SOURCE)
        names = {"_face_iou", "_one_euro_alpha", "OneEuroFilter2D", "_smooth_face_keypoints"}
        constants = {"ONE_EURO_MIN_CUTOFF", "ONE_EURO_BETA", "ONE_EURO_D_CUTOFF", "SCENE_CUT_JUMP_RATIO"}
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    @staticmethod
    def make_face(center, jitter=0.0, landmark_jitter=0.0):
        cx, cy = center
        angles = np.linspace(0, 2 * np.pi, 106, endpoint=False)
        landmarks = np.stack([cx + 25*np.cos(angles) + landmark_jitter,
                              cy + 30*np.sin(angles) - landmark_jitter], axis=1).astype(np.float32)
        kps = np.array([[cx-12+jitter,cy-8],[cx+12+jitter,cy-8],[cx,cy+2],
                        [cx-8+jitter,cy+18],[cx+8+jitter,cy+18]], dtype=np.float32)
        return SimpleNamespace(bbox=np.array([cx-50,cy-50,cx+50,cy+50], dtype=np.float32),
                               kps=kps, landmark_2d_106=landmarks)

    def test_one_euro_filter_suppresses_steady_micro_jitter(self):
        helpers = self.filter_helpers()
        rng = np.random.default_rng(7)
        tracks, raw, filtered = [], [], []
        for frame in range(50):
            face = self.make_face((400, 300), float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)))
            raw.append(face.kps.copy())
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1080, timestamp=frame / 30.0)]
            filtered.append(face.kps.copy())
        raw, filtered = np.asarray(raw[10:]), np.asarray(filtered[10:])
        raw_jitter = np.sqrt(np.mean((raw - raw.mean(axis=0)) ** 2))
        filtered_jitter = np.sqrt(np.mean((filtered - filtered.mean(axis=0)) ** 2))
        self.assertGreater(raw_jitter, 0.8)
        self.assertLess(filtered_jitter, raw_jitter * 0.45)

    def test_one_euro_filter_tracks_fast_motion_and_resets_on_scene_cut(self):
        helpers = self.filter_helpers()
        tracks, lags = [], []
        for frame in range(16):
            face = self.make_face((150 + 30*frame, 300))
            raw_center = float(face.kps[2, 0])
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1080, timestamp=frame / 30.0)]
            lags.append(raw_center - float(face.kps[2, 0]))
        self.assertAlmostEqual(lags[0], 0.0, places=5)
        self.assertLess(lags[-1], 30.0 * 0.15)
        # The prior track ends near x=600; this exceeds 35% of frame width.
        face = self.make_face((1020, 300), jitter=3.0)
        raw = face.kps.copy()
        tracks = [helpers["_smooth_face_keypoints"](
            face, tracks, set(), frame_width=1080, timestamp=17 / 30.0)]
        self.assertTrue(tracks[0]["scene_cut"])
        self.assertTrue(np.array_equal(face.kps, raw))

    def blend_helpers(self):
        tree = ast.parse(SOURCE)
        names = {"_face_contour_mask", "_match_face_lab", "_protect_face_blend"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in {"FFHQ_512", "LAB_MATCH_STRENGTH", "BLEND_EDGE_BAND_RATIO"}
            for t in n.targets)]
        namespace = {"np": np, "cv2": cv2}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def test_106_landmark_contour_is_contracted_and_fallback_is_safe(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        points = np.stack([40+15*np.cos(angles), 40+24*np.sin(angles)], axis=1).astype(np.float32)
        face = SimpleNamespace(landmark_2d_106=points, kps=np.zeros((5, 2)))
        mask = helpers["_face_contour_mask"](face, (80, 80, 3))
        self.assertGreater(mask[40, 50], 0)
        self.assertEqual(mask[40, 56], 0)
        face.landmark_2d_106 = None
        face.kps = helpers["FFHQ_512"] / 8
        self.assertGreater(cv2.countNonZero(helpers["_face_contour_mask"](face, (80, 80, 3))), 0)
        self.assertIn("hull = center + (hull - center) * 0.94", SOURCE)

    def test_lab_match_uses_soft_face_feather_without_threshold_cutouts_or_clone(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        face = SimpleNamespace(
            landmark_2d_106=np.stack([40+22*np.cos(angles), 40+27*np.sin(angles)], axis=1),
            kps=np.array([[30,30],[50,30],[40,40],[33,52],[47,52]], dtype=np.float32),
        )
        original = np.full((80, 80, 3), (100, 140, 180), dtype=np.uint8)
        swapped = np.full_like(original, (150, 120, 205))
        result = helpers["_protect_face_blend"](original, swapped, face)
        self.assertEqual(result.shape, original.shape)
        self.assertFalse(np.array_equal(result[40, 40], original[40, 40]))
        self.assertGreater(int(result[40, 54, 0]), int(original[40, 54, 0]))
        self.assertEqual(helpers["LAB_MATCH_STRENGTH"], 0.65)
        self.assertIn("sigma = max(6.0, float(w) * 0.065)", SOURCE)
        self.assertNotIn("seamlessClone", SOURCE)
        self.assertNotIn("_foreground_occluder_mask", SOURCE)
        self.assertNotIn("_feature_lock_mask", SOURCE)

    def test_blend_stays_safe_at_frame_border(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        original = np.full((80, 80, 3), 80, dtype=np.uint8)
        swapped = np.full_like(original, 180)
        for center in (40, 2):
            face = SimpleNamespace(
                landmark_2d_106=np.stack([center+20*np.cos(angles), 40+24*np.sin(angles)], axis=1),
                kps=np.array([[center-8,30],[center+8,30],[center,40],[center-5,52],[center+5,52]], dtype=np.float32),
            )
            self.assertEqual(helpers["_protect_face_blend"](original, swapped, face).shape, original.shape)


if __name__ == "__main__":
    unittest.main()
