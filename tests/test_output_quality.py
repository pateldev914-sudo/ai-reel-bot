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
        self.assertIn("OCCLUSION_PERIMETER_RATIO = 0.15", source)
        self.assertIn("ROLL_UPRIGHT_THRESHOLD_DEG = 20.0", source)
        self.assertIn("_eye_roll_degrees(points)", source)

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
        names = {"_eye_roll_degrees", "_restore_face", "_face_contour_mask", "_match_face_lab", "_protect_face_blend"}
        constants = {"FFHQ_512", "LAB_MATCH_STRENGTH", "BLEND_EDGE_BAND_RATIO",
                     "OCCLUSION_PERIMETER_RATIO", "ROLL_UPRIGHT_THRESHOLD_DEG"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np, "cv2": cv2, "math": math}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    @staticmethod
    def face_geometry(original, helpers, face):
        """Return contour inside mask, inward distance and perimeter ring band."""
        mask = helpers["_face_contour_mask"](face, original.shape)
        inside = mask > 0
        x, y, w, h = cv2.boundingRect(mask)
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        edge_band = max(2.0, min(w, h) * helpers["BLEND_EDGE_BAND_RATIO"])
        perimeter_band = max(edge_band, min(w, h) * helpers["OCCLUSION_PERIMETER_RATIO"])
        return inside, dist, edge_band, perimeter_band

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
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        face = SimpleNamespace(
            landmark_2d_106=np.stack([48+28*np.cos(angles), 48+34*np.sin(angles)], axis=1).astype(np.float32),
            kps=np.array([[34, 36], [62, 36], [48, 48], [38, 64], [58, 64]], dtype=np.float32))
        original = np.full((96, 96, 3), (100, 140, 180), dtype=np.uint8)
        swapped = np.full((96, 96, 3), (160, 125, 195), dtype=np.uint8)
        mask = helpers["_face_contour_mask"](face, original.shape)
        matched = helpers["_match_face_lab"](original, swapped, mask > 0)
        result = helpers["_protect_face_blend"](original, swapped, face)

        # Strictly inside the 106-point contour: outside pixels are untouched.
        self.assertTrue(np.array_equal(result[mask == 0], original[mask == 0]))
        # Inner core = 1.0 solid lock on the LAB-matched patch.
        self.assertTrue(np.allclose(result[48, 48], matched[48, 48], atol=1))
        full_delta = float(matched[48, 48, 0]) - 100.0
        self.assertGreater(abs(full_delta), 4.0)
        alpha = (result[..., 0].astype(np.float32) - 100.0) / full_delta
        self.assertAlmostEqual(float(alpha[48, 48]), 1.0, places=2)
        self.assertLessEqual(float(alpha[mask == 0].max()), 1e-3)
        # Outer 12% edge: smooth monotonic feather from boundary to solid core.
        edge_profile = [float(alpha[48, x]) for x in range(71, 78)]
        self.assertTrue(all(0.0 < value < 1.0 for value in edge_profile[:-1]))
        self.assertTrue(all(edge_profile[i] >= edge_profile[i + 1] - 1e-3 for i in range(len(edge_profile) - 1)))
        self.assertAlmostEqual(edge_profile[0], 1.0, delta=0.25)
        self.assertLessEqual(edge_profile[-1], 0.1)

    def test_interior_lips_teeth_eyes_and_brows_stay_solid_alpha_one(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        face = SimpleNamespace(
            landmark_2d_106=np.stack([80+52*np.cos(angles), 80+58*np.sin(angles)], axis=1).astype(np.float32),
            kps=np.array([[60, 66], [100, 66], [80, 80], [70, 100], [90, 100]], dtype=np.float32))
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        # Non-skin, high-gradient facial features inside the inner face.
        original[56:60, 52:68] = (25, 20, 20)     # left eyebrow
        original[56:60, 92:108] = (25, 20, 20)    # right eyebrow
        original[63:71, 52:68] = (10, 10, 10)     # left eye / lashes
        original[63:71, 92:108] = (10, 10, 10)    # right eye / lashes
        original[65:69, 56:62] = (245, 245, 245)  # eye highlight / sclera
        original[78:84, 76:84] = (50, 45, 45)     # nose shadow
        original[94:108, 64:96] = (20, 20, 220)   # red lips
        original[98:103, 72:88] = (245, 245, 245) # teeth
        swapped = np.full_like(original, (150, 120, 200))
        inside, dist, edge_band, perimeter_band = self.face_geometry(original, helpers, face)
        interior = inside & (dist >= perimeter_band)
        sample_mask = interior if int(interior.sum()) >= 12 else inside
        matched = helpers["_match_face_lab"](original, swapped, sample_mask)
        result = helpers["_protect_face_blend"](original, swapped, face)

        self.assertGreater(float(perimeter_band), float(edge_band))
        # The entire deep interior is a solid alpha = 1.0 lock on the LAB match.
        self.assertTrue(np.array_equal(result[interior], matched[interior]))
        delta = matched.astype(np.float32) - original.astype(np.float32)
        usable = interior & (np.abs(delta).max(axis=2) > 80.0)
        alpha = ((result.astype(np.float32) - original.astype(np.float32))
                 / np.where(np.abs(delta) > 1e-6, delta, 1.0))
        regions = {
            "eyebrows": (slice(56, 60), slice(52, 108)),
            "eyes": (slice(63, 71), slice(52, 108)),
            "nose": (slice(78, 84), slice(76, 84)),
            "lips": (slice(94, 108), slice(64, 96)),
            "teeth": (slice(98, 103), slice(72, 88)),
        }
        for name, (rows, cols) in regions.items():
            region = np.zeros(inside.shape, dtype=bool)
            region[rows, cols] = True
            selected = region & usable
            self.assertGreater(int(selected.sum()), 0, name)
            self.assertTrue(np.all(interior[selected]), name)
            self.assertGreaterEqual(float(alpha[selected].min()), 0.99, name)

    def test_occlusion_protection_is_restricted_to_outer_perimeter_ring(self):
        helpers = self.blend_helpers()
        angles = np.linspace(0, 2*np.pi, 106, endpoint=False)
        face = SimpleNamespace(
            landmark_2d_106=np.stack([80+52*np.cos(angles), 80+58*np.sin(angles)], axis=1).astype(np.float32),
            kps=np.array([[60, 66], [100, 66], [80, 80], [70, 100], [90, 100]], dtype=np.float32))
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        # Non-skin dark strip at the jawline/hairline ring and another across the face centre.
        original[74:86, 28:36] = (20, 20, 20)
        original[74:86, 60:100] = (20, 20, 20)
        swapped = np.full_like(original, (150, 120, 200))
        inside, dist, edge_band, perimeter_band = self.face_geometry(original, helpers, face)
        interior = inside & (dist >= perimeter_band)
        self.assertTrue(bool(inside[80, 32]))
        self.assertLess(float(dist[80, 32]), float(edge_band))
        self.assertTrue(bool(interior[80, 80]))
        matched = helpers["_match_face_lab"](original, swapped, interior)
        result = helpers["_protect_face_blend"](original, swapped, face)
        # Outer 15% ring keeps foreground occlusion (finger/hair) pixels untouched.
        self.assertTrue(np.allclose(result[80, 32], original[80, 32], atol=2))
        # The same non-skin dark strip crossing the interior is fully replaced.
        self.assertTrue(np.allclose(result[80, 80], matched[80, 80], atol=1))
        self.assertGreater(int(result[80, 80].sum()), 200)
        self.assertTrue(np.array_equal(result[~inside], original[~inside]))

    def test_restoration_aligns_tilted_and_upside_down_faces_upright_before_gfpgan(self):
        helpers = self.blend_helpers()
        self.assertAlmostEqual(float(helpers["_eye_roll_degrees"](
            np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32))), 45.0, places=4)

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

        rel = np.array([[-24, -10], [24, -10], [0, 4], [-12, 18], [12, 18]], dtype=np.float32)
        for degrees in (75.0, 90.0, 135.0, 180.0, -90.0):
            angle = math.radians(degrees)
            rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                 [math.sin(angle), math.cos(angle)]], dtype=np.float32)
            points = (np.array([128, 128], dtype=np.float32) + rel @ rotation.T).astype(np.float32)
            frame = np.full((256, 256, 3), 128, dtype=np.uint8)
            cv2.circle(frame, tuple(int(round(v)) for v in points[0]), 6, (0, 0, 255), -1)
            cv2.circle(frame, tuple(int(round(v)) for v in points[1]), 6, (0, 255, 0), -1)
            cv2.circle(frame, tuple(int(round(v)) for v in points[2]), 5, (255, 0, 0), -1)
            face = SimpleNamespace(kps=points, landmark_2d_106=None,
                                   bbox=np.array([88, 88, 168, 168], dtype=np.float32))
            session = FakeRestorer()
            result = helpers["_restore_face"](frame, face, session)
            self.assertEqual(result.shape, frame.shape)
            self.assertTrue(np.isfinite(result).all())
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
            self.assertLess(abs(crop_roll), 8.0, f"{degrees} deg face reached GFPGAN at {crop_roll:.1f} deg")
            # Rotating the restored face back puts the markers on the original eyes.
            for index, channel in ((0, 2), (1, 1)):
                px, py = (int(round(float(v))) for v in points[index])
                self.assertGreater(int(result[py, px, channel]), int(max(result[py, px, (channel + 1) % 3],
                                                                           result[py, px, (channel + 2) % 3])))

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
        self.assertIn("cv2.warpAffine(working, matrix, (512, 512)", source)
        self.assertIn("cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), roll, 1.0)", source)
        self.assertIn("cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), -roll, 1.0)", source)


if __name__ == "__main__":
    unittest.main()
