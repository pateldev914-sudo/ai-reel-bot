import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2


ROOT = Path(__file__).resolve().parents[1]


class OutputQualityTests(unittest.TestCase):
    def test_local_worker_keeps_native_vertical_hd_and_uses_high_quality_encode(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"MAX_LONG_EDGE\s*=.*1920")
        self.assertIn("'-preset', 'medium'", source)
        self.assertIn("'-crf', '18'", source)
        self.assertIn("'-pix_fmt', 'yuv420p'", source)
        self.assertIn("'-c:a', 'aac', '-b:a', '192k'", source)

    def test_short_black_leading_fade_is_trimmed_and_long_black_opening_is_kept(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_leading_black_trim_frames")
        class Capture:
            def __init__(self, frames):
                self.frames, self.position, self.seek = frames, 0, None
            def read(self):
                if self.position >= len(self.frames):
                    return False, None
                frame = self.frames[self.position]
                self.position += 1
                return True, frame
            def set(self, prop, value):
                self.position, self.seek = int(value), int(value)
                return True
        namespace = {"cv2": cv2, "np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), namespace)
        black = np.zeros((20, 20, 3), dtype=np.uint8)
        visible = np.full((20, 20, 3), 80, dtype=np.uint8)
        cap = Capture([black, black, black, visible, visible])
        self.assertEqual(namespace["_leading_black_trim_frames"](cap, 30), 3)
        self.assertEqual(cap.position, 3)
        long_black = Capture([black] * 20 + [visible])
        self.assertEqual(namespace["_leading_black_trim_frames"](long_black, 30), 0)
        self.assertEqual(long_black.position, 0)

    def test_crispness_polish_preserves_native_hd_shape_and_audio_offset(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_polish_frame")
        namespace = {"cv2": cv2, "np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), namespace)
        frame = np.full((1920, 1080, 3), (50, 120, 200), dtype=np.uint8)
        polished = namespace["_polish_frame"](frame)
        self.assertEqual(polished.shape, (1920, 1080, 3))
        self.assertTrue(np.isfinite(polished).all())
        self.assertIn("audio_offset = trim_frames / fps", source)
        self.assertIn("'-ss', f'{audio_offset:.6f}'", source)
        self.assertIn("'-ac', '2'", source)
        self.assertIn("'-af', 'aresample=async=1:first_pts=0'", source)

    def test_workflow_is_dispatch_only_with_no_native_schedule(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        triggers = workflow.split("permissions:", 1)[0]
        self.assertIn("workflow_dispatch:", triggers)
        self.assertNotRegex(triggers, r"(?m)^\s*schedule:")
        self.assertNotRegex(workflow, r"github\.event_name\s*==\s*'schedule'")

    def test_face_detection_and_one_euro_temporal_filtering_are_enabled(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("det_size=(640, 640)", source)
        self.assertIn("class OneEuroFilter2D", source)
        self.assertIn("ONE_EURO_MIN_CUTOFF = 1.0", source)
        self.assertIn("ONE_EURO_BETA = 0.05", source)
        self.assertIn("ONE_EURO_D_CUTOFF = 1.0", source)
        self.assertIn("SCENE_CUT_JUMP_RATIO = 0.35", source)
        self.assertIn("def _smooth_face_keypoints(", source)
        self.assertIn("face.kps = np.asarray(filtered_kps, dtype=np.float32)", source)
        self.assertIn("face.landmark_2d_106 = np.asarray(filtered_landmarks, dtype=np.float32)", source)
        self.assertIn("frame_width=width, timestamp=total_frames / fps", source)
        self.assertIn("_restore_face(swapped_frame, target_face, restorer)", source)
        self.assertIn("_protect_face_blend(frame, matched, target_face)", source)
        self.assertIn("FRAME_UPRIGHT_ROLL_DEG = 25.0", source)
        self.assertIn("_dominant_face_roll(faces)", source)
        self.assertIn("_rotate_frame_upright(frame, rotation)", source)
        self.assertIn("_restore_upright_frame(frame, upright_angle)", source)
        self.assertIn("_feature_lock_mask(face, original.shape)", source)
        self.assertIn("_foreground_occluder_mask(target, inside, feature_lock)", source)
        self.assertNotIn("OCCLUSION_PERIMETER_RATIO", source)
        self.assertNotIn("ROLL_UPRIGHT_THRESHOLD_DEG", source)

    @staticmethod
    def make_face(center, jitter=0.0, landmark_jitter=0.0):
        cx, cy = center
        angles = np.linspace(0, 2 * np.pi, 106, endpoint=False)
        landmarks = np.stack([cx + 25 * np.cos(angles) + landmark_jitter,
                              cy + 30 * np.sin(angles) - landmark_jitter], axis=1).astype(np.float32)
        kps = np.array([[cx - 12 + jitter, cy - 8], [cx + 12 + jitter, cy - 8], [cx, cy + 2],
                        [cx - 8 + jitter, cy + 18], [cx + 8 + jitter, cy + 18]], dtype=np.float32)
        return SimpleNamespace(bbox=np.array([cx - 50, cy - 50, cx + 50, cy + 50], dtype=np.float32),
                               kps=kps, landmark_2d_106=landmarks)

    def filter_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {"_face_iou", "_one_euro_alpha", "OneEuroFilter2D", "_smooth_face_keypoints"}
        constants = {"ONE_EURO_MIN_CUTOFF", "ONE_EURO_BETA", "ONE_EURO_D_CUTOFF", "SCENE_CUT_JUMP_RATIO"}
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def test_one_euro_filter_eliminates_micro_jitter_when_head_is_steady(self):
        helpers = self.filter_helpers()
        rng = np.random.default_rng(7)
        tracks = []
        raw_kps, filtered_kps, raw_landmarks, filtered_landmarks = [], [], [], []
        for frame in range(50):
            face = self.make_face((400, 300), jitter=float(rng.uniform(-3.0, 3.0)),
                                  landmark_jitter=float(rng.uniform(-3.0, 3.0)))
            raw_kps.append(face.kps.copy())
            raw_landmarks.append(face.landmark_2d_106.copy())
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1080, timestamp=frame / 30.0)]
            filtered_kps.append(face.kps.copy())
            filtered_landmarks.append(face.landmark_2d_106.copy())
        raw_kps, filtered_kps = np.array(raw_kps[10:]), np.array(filtered_kps[10:])
        raw_landmarks, filtered_landmarks = np.array(raw_landmarks[10:]), np.array(filtered_landmarks[10:])
        raw_jitter = np.sqrt(np.mean((raw_kps - raw_kps.mean(axis=0)) ** 2))
        filtered_jitter = np.sqrt(np.mean((filtered_kps - filtered_kps.mean(axis=0)) ** 2))
        self.assertGreater(raw_jitter, 0.8)
        self.assertLess(filtered_jitter, raw_jitter * 0.45)
        raw_landmark_jitter = np.sqrt(np.mean((raw_landmarks - raw_landmarks.mean(axis=0)) ** 2))
        filtered_landmark_jitter = np.sqrt(np.mean((filtered_landmarks - filtered_landmarks.mean(axis=0)) ** 2))
        self.assertGreater(raw_landmark_jitter, 1.4)
        self.assertLess(filtered_landmark_jitter, raw_landmark_jitter * 0.45)

        tracks, alternating = [], []
        for frame in range(30):
            face = self.make_face((400, 300), jitter=3.0 if frame % 2 else -3.0,
                                  landmark_jitter=3.0 if frame % 2 else -3.0)
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1080, timestamp=frame / 30.0)]
            alternating.append(face.kps.copy())
        alternating = np.array(alternating[10:])
        # Raw +-3 px detector wobble (6 px peak-to-peak) is locked to ~1 px.
        self.assertLess(np.ptp(alternating[:, 0, 0]), 1.5)
        self.assertLess(np.abs(alternating[:, :, 0] - alternating[:, :, 0].mean(axis=0)).max(), 0.8)

    def test_one_euro_filter_tracks_fast_head_turns_without_lag(self):
        helpers = self.filter_helpers()
        tracks, lags = [], []
        for frame in range(16):
            cx = 150 + 30 * frame
            face = self.make_face((cx, 300))
            raw_center_x = float(face.kps[2, 0])
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1080, timestamp=frame / 30.0)]
            lags.append(raw_center_x - float(face.kps[2, 0]))
        # 30 px/frame (900 px/s): the adaptive cutoff rises so lag settles < 15% of the step.
        self.assertAlmostEqual(lags[0], 0.0, places=5)
        self.assertLess(lags[-1], 30.0 * 0.15)
        self.assertLess(max(lags[2:]), 30.0 * 0.36)
        # Static EMA(0.25) would lag 22.5 px behind every frame of this turn.
        self.assertLess(lags[-1], 22.5 * 0.20)
        self.assertLess(abs(float(face.landmark_2d_106[:, 0].mean()) - (150 + 30 * 15)), 30.0 * 0.15)

    def test_one_euro_filter_resets_only_on_scene_cut_jump_over_35_percent_width(self):
        helpers = self.filter_helpers()
        tracks = []
        for frame in range(8):
            face = self.make_face((200, 300), jitter=2.5 if frame % 2 else -2.5)
            tracks = [helpers["_smooth_face_keypoints"](
                face, tracks, set(), frame_width=1000, timestamp=frame / 30.0)]
        # 25% of frame width: a fast head turn, not a cut -> filter state persists.
        face = self.make_face((450, 300))
        tracks = [helpers["_smooth_face_keypoints"](
            face, tracks, set(), frame_width=1000, timestamp=8 / 30.0)]
        self.assertFalse(tracks[0]["scene_cut"])
        self.assertLess(float(face.kps[2, 0]), 450.0 - 1.0)
        # 45% of frame width (450 px > 350 px): genuine scene cut -> reset to raw detection.
        face = self.make_face((900, 300), jitter=3.0)
        raw = face.kps.copy()
        tracks = [helpers["_smooth_face_keypoints"](
            face, tracks, set(), frame_width=1000, timestamp=9 / 30.0)]
        self.assertTrue(tracks[0]["scene_cut"])
        self.assertTrue(np.array_equal(face.kps, raw))

    def blend_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {"_eye_roll_degrees", "_dominant_face_roll", "_upright_rotation_for_roll",
                 "_rotate_frame_upright", "_restore_upright_frame", "_restore_face",
                 "_face_contour_mask", "_feature_lock_mask", "_foreground_occluder_mask",
                 "_match_face_lab", "_protect_face_blend"}
        constants = {"FFHQ_512", "LAB_MATCH_STRENGTH", "BLEND_EDGE_BAND_RATIO",
                     "FRAME_UPRIGHT_ROLL_DEG", "FEATURE_EYE_LANDMARK_RANGES",
                     "FEATURE_BROW_LANDMARK_RANGES", "FEATURE_LIPS_LANDMARK_RANGE",
                     "OCCLUSION_EDGE_THRESHOLD", "OCCLUSION_CHROMA_DELTA",
                     "OCCLUSION_LUMA_DELTA", "OCCLUSION_MIN_AREA_RATIO"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np, "cv2": cv2, "math": math}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    @staticmethod
    def semantic_face(cx=80, cy=80, rx=52, ry=58):
        """106 landmarks with real eye/brow/lip index positions plus 5-point kps."""
        def circle(center, rx_, ry_, count):
            angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
            return np.stack([center[0] + rx_ * np.cos(angles),
                             center[1] + ry_ * np.sin(angles)], axis=1).astype(np.float32)
        outer = circle((cx, cy), rx, ry, 33)
        points = circle((cx, cy), rx * 0.15, ry * 0.15, 106)
        points[0:33] = outer
        points[33:43] = circle((cx - 20, cy - 14), 10, 5, 10)
        points[87:97] = circle((cx + 20, cy - 14), 10, 5, 10)
        t = np.linspace(0.0, 1.0, 9)
        points[43:52] = np.stack([cx - 31 + 18 * t, cy - 24 - 3 * np.sin(np.pi * t)], axis=1)
        points[97:106] = np.stack([cx + 13 + 18 * t, cy - 24 - 3 * np.sin(np.pi * t)], axis=1)
        points[52:64] = circle((cx, cy + 23), 18, 7, 12)
        points[64:72] = circle((cx, cy + 23), 11, 3, 8)
        kps = np.array([[cx - 20, cy - 14], [cx + 20, cy - 14], [cx, cy + 3],
                        [cx - 16, cy + 23], [cx + 16, cy + 23]], dtype=np.float32)
        return SimpleNamespace(
            landmark_2d_106=points.astype(np.float32), kps=kps,
            bbox=np.array([cx - rx, cy - ry, cx + rx, cy + ry], dtype=np.float32))

    @staticmethod
    def expected_face_match(original, swapped, face, helpers):
        """Recreate the production clean-skin LAB match and returned feature lock."""
        shape = original.shape
        height, width = shape[:2]
        mask = helpers["_face_contour_mask"](face, shape)
        x, y, w, h = cv2.boundingRect(mask)
        pad = max(4, round(min(w, h) * 0.06))
        left, top = max(0, x - pad), max(0, y - pad)
        right, bottom = min(width, x + w + pad), min(height, y + h + pad)
        target = original[top:bottom, left:right]
        patch = swapped[top:bottom, left:right]
        inside = mask[top:bottom, left:right] > 0
        feature_lock = helpers["_feature_lock_mask"](face, shape)
        local_lock = feature_lock[top:bottom, left:right]
        features = local_lock > 0
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        edge_band = max(2.0, min(w, h) * helpers["BLEND_EDGE_BAND_RATIO"])
        occluder = helpers["_foreground_occluder_mask"](target, inside, local_lock)
        sample_mask = inside & ~features & ~occluder & (dist >= edge_band)
        if int(np.count_nonzero(sample_mask)) < 12:
            sample_mask = inside & ~features & ~occluder
        if int(np.count_nonzero(sample_mask)) < 12:
            sample_mask = inside & ~features
        if int(np.count_nonzero(sample_mask)) < 12:
            sample_mask = inside
        matched = original.copy()
        matched[top:bottom, left:right] = helpers["_match_face_lab"](target, patch, sample_mask)
        return matched, feature_lock

    @staticmethod
    def face_geometry(original, helpers, face):
        """Return contour inside mask, inward distance and feather edge band."""
        mask = helpers["_face_contour_mask"](face, original.shape)
        inside = mask > 0
        x, y, w, h = cv2.boundingRect(mask)
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        edge_band = max(2.0, min(w, h) * helpers["BLEND_EDGE_BAND_RATIO"])
        return inside, dist, edge_band

    def test_dense_contour_follows_landmarks_and_five_point_fallback(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        points = np.stack([40+15*np.cos(angles), 40+24*np.sin(angles)], axis=1).astype(np.float32)
        face = SimpleNamespace(landmark_2d_106=points, kps=np.zeros((5, 2)))
        mask = helpers["_face_contour_mask"](face, (80, 80, 3))
        self.assertGreater(mask[40, 40], 0)
        self.assertEqual(mask[40, 60], 0)
        face.landmark_2d_106 = None
        face.kps = helpers["FFHQ_512"] / 8
        self.assertGreater(cv2.countNonZero(helpers["_face_contour_mask"](face, (80, 80, 3))), 0)

    def test_lab_color_matching_matches_skin_tone_and_luminance_inside_contour(self):
        helpers = self.blend_helpers()
        target = np.full((64, 64, 3), (105, 145, 185), dtype=np.uint8)
        patch = np.full((64, 64, 3), (150, 120, 205), dtype=np.uint8)
        region = np.zeros((64, 64), dtype=bool)
        region[8:56, 8:56] = True
        matched = helpers["_match_face_lab"](target, patch, region)

        def lab_mean(image):
            return cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)[region].mean(axis=0)

        target_lab, patch_lab, matched_lab = lab_mean(target), lab_mean(patch), lab_mean(matched)
        raw_error = float(np.linalg.norm(patch_lab - target_lab))
        matched_error = float(np.linalg.norm(matched_lab - target_lab))
        self.assertGreater(raw_error, 20.0)
        self.assertLess(matched_error, raw_error * 0.30)
        self.assertLess(abs(float(matched_lab[0] - target_lab[0])), 6.0)

    def test_protect_face_blend_uses_lab_matching_and_feathered_alpha_without_seamless_clone(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("seamlessClone", source)
        self.assertNotIn("NORMAL_CLONE", source)
        self.assertIn("cv2.COLOR_BGR2LAB", source)
        self.assertIn("cv2.distanceTransform", source)
        self.assertIn("BLEND_EDGE_BAND_RATIO = 0.12", source)
        helpers = self.blend_helpers()
        face = self.semantic_face(cx=48, cy=48, rx=34, ry=38)
        original = np.full((96, 96, 3), (100, 140, 180), dtype=np.uint8)
        swapped = np.full((96, 96, 3), (160, 125, 195), dtype=np.uint8)
        mask = helpers["_face_contour_mask"](face, original.shape)
        inside, dist, edge_band = self.face_geometry(original, helpers, face)
        sample_mask = inside & (dist >= edge_band)
        matched = helpers["_match_face_lab"](original, swapped, sample_mask)
        result = helpers["_protect_face_blend"](original, swapped, face)

        # Strictly inside the 106-point contour: outside pixels are untouched.
        self.assertTrue(np.array_equal(result[mask == 0], original[mask == 0]))
        # Solid inner core = alpha 1.0 on the LAB-matched patch.
        self.assertTrue(np.array_equal(result[48, 48], matched[48, 48]))
        full_delta = float(matched[48, 48, 0]) - 100.0
        self.assertGreater(abs(full_delta), 4.0)
        alpha = (result[..., 0].astype(np.float32) - 100.0) / full_delta
        self.assertAlmostEqual(float(alpha[48, 48]), 1.0, places=2)
        self.assertLessEqual(float(alpha[mask == 0].max()), 1e-3)
        # Outer 12% edge feathers smoothly from the solid core to the boundary.
        row = np.flatnonzero(mask[48] > 0)
        right_edge = int(row.max())
        start = right_edge - int(math.ceil(edge_band)) - 1
        edge_profile = [float(alpha[48, x]) for x in range(start, right_edge + 1)]
        self.assertGreater(edge_profile[0], 0.75)
        self.assertLess(edge_profile[-1], 0.25)
        self.assertTrue(all(edge_profile[i] >= edge_profile[i + 1] - 1e-2
                            for i in range(len(edge_profile) - 1)))
        self.assertGreaterEqual(sum(1 for value in edge_profile if 0.1 < value < 0.9), 2)

    def test_feature_lock_mask_locks_exact_eye_contours_brows_and_lips(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        lock = helpers["_feature_lock_mask"](face, (160, 160, 3))
        landmarks = face.landmark_2d_106
        anchors = [landmarks[33:43].mean(axis=0), landmarks[87:97].mean(axis=0),
                   landmarks[52:64].mean(axis=0), landmarks[47], landmarks[101]]
        for anchor in anchors:
            px, py = (int(round(float(v))) for v in anchor)
            self.assertGreater(int(lock[py - 2:py + 3, px - 2:px + 3].max()), 0)
        # Nose bridge, cheek and background are not feature-locked.
        self.assertEqual(int(lock[80, 80]), 0)
        self.assertEqual(int(lock[10, 10]), 0)

        fallback = SimpleNamespace(
            landmark_2d_106=None,
            kps=np.array([[60, 66], [100, 66], [80, 80], [64, 103], [96, 103]], dtype=np.float32))
        fallback_lock = helpers["_feature_lock_mask"](fallback, (160, 160, 3))
        self.assertGreater(int(fallback_lock[66, 60]), 0)
        self.assertGreater(int(fallback_lock[66, 100]), 0)
        self.assertGreater(int(fallback_lock[103, 80]), 0)
        self.assertEqual(int(fallback_lock[20, 20]), 0)

    def test_eyes_brows_lips_and_teeth_are_locked_at_alpha_one(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        # Original non-skin facial features that must be replaced, not kept.
        original[62:71, 48:72] = (10, 10, 10)    # left eye / lashes
        original[62:71, 88:112] = (10, 10, 10)   # right eye / lashes
        original[64:69, 55:63] = (245, 245, 245) # eye highlight / sclera
        original[53:59, 50:68] = (25, 20, 20)    # left eyebrow
        original[53:59, 92:110] = (25, 20, 20)   # right eyebrow
        original[96:110, 62:98] = (20, 20, 220)  # red lips
        original[100:106, 71:89] = (245, 245, 245)  # teeth
        swapped = np.full_like(original, (150, 120, 200))
        inside, dist, edge_band = self.face_geometry(original, helpers, face)
        matched, lock = self.expected_face_match(original, swapped, face, helpers)
        feature_inside = (lock > 0) & inside
        result = helpers["_protect_face_blend"](original, swapped, face)

        # Every locked feature interior is exactly the LAB-matched swapped face.
        self.assertTrue(np.array_equal(result[feature_inside], matched[feature_inside]))
        for row, col in ((66, 60), (66, 100), (53, 58), (53, 102),
                         (102, 80), (102, 76), (102, 84)):
            self.assertTrue(bool(inside[row, col]), (row, col))
            self.assertTrue(bool(feature_inside[row, col]), (row, col))
            self.assertTrue(np.array_equal(result[row, col], matched[row, col]))
        self.assertTrue(np.array_equal(result[~inside], original[~inside]))

    def test_strong_interior_occluders_keep_hands_hair_and_features_locked(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        # Arm/hand crossing forehead, nose bridge and cheek.
        original[40:96, 72:88] = (30, 30, 160)
        # A hand corner crossing part of the left lip polygon still cannot erase lips.
        original[96:112, 60:72] = (20, 20, 20)
        # Small natural dark detail (4x4) below the 1% occluder area threshold.
        original[78:82, 40:44] = (40, 35, 35)
        swapped = np.full_like(original, (150, 120, 200))
        inside, dist, edge_band = self.face_geometry(original, helpers, face)
        matched, lock = self.expected_face_match(original, swapped, face, helpers)
        feature_inside = (lock > 0) & inside
        result = helpers["_protect_face_blend"](original, swapped, face)

        # Strong foreground occluder core stays exactly original over forehead/nose/cheek.
        for row, col in ((50, 80), (70, 80), (90, 80), (45, 75), (45, 85)):
            self.assertTrue(bool(inside[row, col]), (row, col))
            self.assertFalse(bool(feature_inside[row, col]), (row, col))
            self.assertTrue(np.array_equal(result[row, col], original[row, col]), (row, col))
        # Locked lips override the overlapping hand corner and stay alpha 1.0.
        self.assertTrue(bool(feature_inside[103, 66]))
        self.assertTrue(np.array_equal(result[103, 66], matched[103, 66]))
        self.assertFalse(np.array_equal(result[103, 66], original[103, 66]))
        # Tiny dark blemish is not a strong occluder, so the swap replaces it.
        self.assertTrue(bool(inside[80, 42]))
        self.assertTrue(np.array_equal(result[80, 42], matched[80, 42]))
        self.assertTrue(np.array_equal(result[~inside], original[~inside]))

    def test_frame_roll_rotates_whole_frame_upright_before_gfpgan_and_restores_after(self):
        helpers = self.blend_helpers()
        self.assertAlmostEqual(float(helpers["_eye_roll_degrees"](
            np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32))), 45.0, places=4)
        upright_kps = np.array([[100, 100], [120, 100], [110, 110], [100, 120], [120, 120]],
                               dtype=np.float32)
        upside_down_kps = np.array([[120, 100], [100, 100], [110, 110], [120, 120], [100, 120]],
                                   dtype=np.float32)
        small_face = SimpleNamespace(kps=upright_kps, bbox=np.array([0, 0, 10, 10], dtype=np.float32))
        large_face = SimpleNamespace(kps=upside_down_kps, bbox=np.array([0, 0, 50, 50], dtype=np.float32))
        dominant = helpers["_dominant_face_roll"]([small_face, large_face])
        self.assertAlmostEqual(abs(float(dominant)), 180.0, places=3)
        self.assertEqual(helpers["_upright_rotation_for_roll"](dominant), 180)
        self.assertEqual(helpers["_upright_rotation_for_roll"](25.0), 0)
        self.assertEqual(helpers["_upright_rotation_for_roll"](25.1), 90)
        self.assertEqual(helpers["_upright_rotation_for_roll"](-25.1), 270)
        self.assertEqual(helpers["_upright_rotation_for_roll"](135.0), 180)
        self.assertEqual(helpers["_upright_rotation_for_roll"](None), 0)

        class FakeRestorer:
            def __init__(self):
                self.tensor = None
                self.weight = None
            def get_inputs(self):
                return [SimpleNamespace(name='input', type='tensor(float)'),
                        SimpleNamespace(name='weight', type='tensor(float)')]
            def run(self, _, inputs):
                self.tensor = inputs['input'].copy()
                self.weight = inputs['weight'].copy()
                return [inputs['input'].copy()]

        upright_points = np.array([[100, 128], [156, 128], [128, 136], [112, 150], [144, 150]],
                                  dtype=np.float32)
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]

        def centroid(image, color):
            delta = np.abs(image.astype(np.int16) - np.array(color, dtype=np.int16)).sum(axis=2)
            ys, xs = np.nonzero(delta < 30)
            self.assertGreater(len(xs), 20)
            return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)

        upright_frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        for point, color in zip(upright_points, colors):
            cv2.circle(upright_frame, (int(point[0]), int(point[1])), 7, color, -1)
        for angle in (90, 180, 270):
            # Rolled source frame that must be rotated upright for detection/inference.
            rolled_frame = helpers["_restore_upright_frame"](upright_frame, angle)
            rolled_kps = np.stack([centroid(rolled_frame, color) for color in colors])
            roll = helpers["_eye_roll_degrees"](rolled_kps)
            self.assertGreater(abs(float(roll)), 25.0)
            rotation = helpers["_upright_rotation_for_roll"](roll)
            self.assertEqual(rotation, angle)
            upright_again = helpers["_rotate_frame_upright"](rolled_frame, rotation)
            self.assertTrue(np.array_equal(upright_again, upright_frame))
            upright_kps_now = np.stack([centroid(upright_again, color) for color in colors])
            face = SimpleNamespace(kps=upright_kps_now, landmark_2d_106=None,
                                   bbox=np.array([76, 98, 180, 176], dtype=np.float32))
            session = FakeRestorer()
            restored_upright = helpers["_restore_face"](upright_again, face, session)
            self.assertIsNotNone(session.tensor)
            self.assertEqual(session.tensor.shape, (1, 3, 512, 512))
            self.assertAlmostEqual(float(session.weight[0]), 0.7, places=5)
            rgb = session.tensor[0]
            red = (rgb[0] > 0.5) & (rgb[1] < -0.25) & (rgb[2] < -0.25)
            green = (rgb[1] > 0.5) & (rgb[0] < -0.25) & (rgb[2] < -0.25)
            self.assertGreater(int(red.sum()), 20)
            self.assertGreater(int(green.sum()), 20)
            ry, rx = np.nonzero(red)
            gy, gx = np.nonzero(green)
            crop_roll = math.degrees(math.atan2(float(gy.mean() - ry.mean()), float(gx.mean() - rx.mean())))
            # GFPGAN always receives an upright (horizontal eye-line) face.
            self.assertLess(abs(crop_roll), 8.0, f"{angle} deg frame reached GFPGAN at {crop_roll:.1f} deg")
            # Rotating the composited upright frame back restores original orientation.
            restored_rolled = helpers["_restore_upright_frame"](restored_upright, rotation)
            self.assertEqual(restored_rolled.shape, rolled_frame.shape)
            self.assertTrue(np.isfinite(restored_rolled).all())
            red_x, red_y = (int(round(float(v))) for v in rolled_kps[0])
            green_x, green_y = (int(round(float(v))) for v in rolled_kps[1])
            self.assertGreater(int(restored_rolled[red_y, red_x, 2]),
                               int(max(restored_rolled[red_y, red_x, 0], restored_rolled[red_y, red_x, 1])))
            self.assertGreater(int(restored_rolled[green_y, green_x, 1]),
                               int(max(restored_rolled[green_y, green_x, 0], restored_rolled[green_y, green_x, 2])))

    def test_swap_video_rotates_frame_before_final_detection_inference_and_restores_at_end(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        start = source.index("def swap_video(")
        body = source[start:source.index("\napp = FastAPI", start)]
        idx_roll = body.index("_upright_rotation_for_roll(_dominant_face_roll(faces))")
        idx_rotate = body.index("_rotate_frame_upright(frame, rotation)")
        idx_redetect = body.index("analysis.get(upright_frame)")
        idx_model = body.index("model.get(frame, target_face, source_face")
        idx_restore_face = body.index("_restore_face(swapped_frame, target_face, restorer)")
        idx_restore_frame = body.index("_restore_upright_frame(frame, upright_angle)")
        self.assertLess(idx_roll, idx_rotate)
        self.assertLess(idx_rotate, idx_redetect)
        self.assertLess(idx_redetect, idx_model)
        self.assertLess(idx_model, idx_restore_face)
        self.assertLess(idx_restore_face, idx_restore_frame)

    def test_blend_border_and_empty_contour_fallbacks_do_not_throw(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        original = np.full((80,80,3), (100,140,180), dtype=np.uint8)
        swapped = np.full_like(original, (110,150,190))
        for center in (40, 2):
            face = SimpleNamespace(landmark_2d_106=np.stack([center+20*np.cos(angles), 40+25*np.sin(angles)], axis=1),
                                   kps=np.array([[center-8,30],[center+8,30],[center,40],[center-5,52],[center+5,52]]))
            result = helpers["_protect_face_blend"](original, swapped, face)
            self.assertEqual(result.shape, original.shape)
            self.assertTrue(np.isfinite(result).all())
        empty_face = SimpleNamespace(landmark_2d_106=None, kps=np.zeros((5, 2)))
        self.assertTrue(np.array_equal(helpers["_protect_face_blend"](original, swapped, empty_face), original))

    def test_restoration_model_is_pinned_cached_and_used(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("MODELS / 'GFPGANv1.4.onnx'", source)
        self.assertRegex(source, r"RESTORE_SHA = '[0-9a-f]{64}'")
        self.assertIn("digest(RESTORE_FILE) != RESTORE_SHA", source)
        self.assertIn("ort.InferenceSession(str(RESTORE_FILE)", source)
        self.assertIn("cv2.warpAffine(frame, matrix, (512, 512)", source)
        self.assertNotIn("getRotationMatrix2D", source)
        self.assertIn("_rotate_frame_upright(frame, rotation)", source)
        self.assertIn("_restore_upright_frame(frame, upright_angle)", source)


if __name__ == "__main__":
    unittest.main()
