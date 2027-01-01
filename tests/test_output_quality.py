import ast
import hashlib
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

    def test_workflow_has_multi_window_ist_schedule_and_manual_dispatch(self):
        workflow = (ROOT / ".github/workflows/auto_reels.yml").read_text(encoding="utf-8")
        triggers = workflow.split("permissions:", 1)[0]
        self.assertIn("workflow_dispatch:", triggers)
        self.assertRegex(triggers, r"(?m)^\s*schedule:")
        for cron in ("40 2 * * *", "40 5 * * *", "40 14 * * *", "10 16 * * *"):
            self.assertIn(f'cron: "{cron}"', triggers)
        self.assertRegex(workflow, r"github\.event_name\s*==\s*'schedule'")
        self.assertIn("DAILY_IST_SLOT", workflow)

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
        self.assertIn("frame, previous_tracks, frame_swapped = _swap_frame(", source)
        self.assertIn("frame_width=width, timestamp=timestamp", source)
        self.assertIn("_restore_face(swapped_frame, target_face, restorer)", source)
        self.assertIn("previous_stats=track.get('lab_stats'), return_stats=True", source)
        self.assertIn("FRAME_UPRIGHT_ROLL_DEG = 18.0", source)
        self.assertIn("_dominant_face_roll(faces)", source)
        self.assertIn("_rotate_frame_upright(frame, rotation)", source)
        self.assertIn("_restore_upright_frame(frame, upright_angle, (width, height))", source)
        self.assertIn("FACE_UPPER_CONTOUR_SCALE = 1.0", source)
        self.assertIn("FACE_LOWER_CONTOUR_SCALE = 0.93", source)
        self.assertIn("FACE_UPPER_CONTOUR_RIDGE_RATIO = 0.25", source)
        self.assertIn("FEATURE_LOCK_DILATE_PX = 2", source)
        self.assertIn("LAB_MATCH_STRENGTH = 0.78", source)
        self.assertIn("LAB_STATS_CURRENT_WEIGHT = 0.8", source)
        self.assertIn("FACE_UPPER_FEATHER_SIGMA = 2.5", source)
        self.assertIn("FACE_LOWER_FEATHER_SIGMA = 6.0", source)
        self.assertIn("FACE_LOWER_FEATHER_SECONDARY_RATIO = 0.5", source)
        self.assertNotIn("FACE_FEATHER_MIN_SIGMA", source)
        self.assertNotIn("FACE_FEATHER_WIDTH_RATIO", source)
        self.assertIn("def _dual_zone_face_alpha(", source)
        self.assertIn("RESTORE_TEXTURE_BLEND_AMOUNT = 0.14", source)
        self.assertIn("def _feature_lock_mask(", source)
        self.assertIn("def _foreground_occluder_mask(", source)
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
        names = {"_face_iou", "_one_euro_alpha", "_ema_smooth", "OneEuroFilter2D", "_smooth_face_keypoints"}
        constants = {"ONE_EURO_MIN_CUTOFF", "ONE_EURO_BETA", "ONE_EURO_D_CUTOFF", "SCENE_CUT_JUMP_RATIO", "TEMPORAL_EMA_ALPHA"}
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

    def frame_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {"_face_iou", "_one_euro_alpha", "_ema_smooth", "OneEuroFilter2D", "_smooth_face_keypoints",
                 "_held_face_from_track", "_eye_roll_degrees", "_dominant_face_roll",
                 "_upright_rotation_for_roll", "_is_quarter_turn", "_rotation_canvas_size",
                 "_expanded_rotation_matrix", "_rotate_frame_upright", "_restore_upright_frame",
                 "_face_contour_mask", "_feature_lock_mask", "_inner_skin_transfer_mask",
                 "_transfer_skin_tone_lab", "_swap_frame"}
        constants = {"ONE_EURO_MIN_CUTOFF", "ONE_EURO_BETA", "ONE_EURO_D_CUTOFF",
                     "SCENE_CUT_JUMP_RATIO", "TRACK_HOLD_MAX_FRAMES", "TRACK_HOLD_DECAY",
                     "FRAME_UPRIGHT_ROLL_DEG", "TEMPORAL_EMA_ALPHA", "FFHQ_512",
                     "FACE_UPPER_CONTOUR_SCALE", "FACE_LOWER_CONTOUR_SCALE",
                     "FACE_UPPER_CONTOUR_RIDGE_RATIO", "FEATURE_LOCK_DILATE_PX",
                     "FEATURE_LOCK_LANDMARK_RANGES",
                     "SKIN_TONE_TRANSFER_STRENGTH", "SKIN_TONE_MAX_L_SHIFT",
                     "SKIN_TONE_MAX_AB_SHIFT", "SKIN_TONE_L_SCALE_MIN",
                     "SKIN_TONE_L_SCALE_MAX", "SKIN_TONE_STATS_EMA_ALPHA",
                     "SKIN_TONE_FEATHER_MIN_SIGMA"}
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np, "cv2": cv2, "math": math, "SimpleNamespace": SimpleNamespace}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def blend_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {"_eye_roll_degrees", "_dominant_face_roll", "_upright_rotation_for_roll",
                 "_is_quarter_turn", "_rotation_canvas_size", "_expanded_rotation_matrix",
                 "_rotate_frame_upright", "_restore_upright_frame", "_hf_luma",
                 "_camera_texture_stats", "_blend_target_microtexture", "_match_camera_texture",
                 "_restore_face",
                 "_face_contour_mask", "_feature_lock_mask", "_robust_lab_reference",
                 "_tracked_cheek_reference", "_foreground_occluder_mask",
                 "_match_face_lab", "_dual_zone_face_alpha", "_protect_face_blend",
                 "_estimate_face_yaw_ratio", "_yaw_blend_multiplier",
                 "_estimate_head_pose_degrees", "_head_pose_blend_multiplier"}
        constants = {"FFHQ_512", "GFPGAN_RESTORED_BLEND", "GFPGAN_PRE_DETAIL_BLEND",
                     "HEAD_POSE_TAPER_START_DEG", "HEAD_POSE_TAPER_END_DEG", "LAB_MATCH_STRENGTH", "LAB_STATS_CURRENT_WEIGHT", "BLEND_EDGE_BAND_RATIO",
                     "FACE_UPPER_CONTOUR_SCALE", "FACE_LOWER_CONTOUR_SCALE",
                     "FACE_UPPER_CONTOUR_RIDGE_RATIO", "FEATURE_LOCK_DILATE_PX",
                     "FACE_UPPER_FEATHER_SIGMA", "FACE_LOWER_FEATHER_SIGMA",
                     "FACE_LOWER_FEATHER_SECONDARY_RATIO", "FACE_LOWER_FEATHER_ROW_START",
                     "FACE_LOWER_FEATHER_ROW_END",
                     "FRAME_UPRIGHT_ROLL_DEG", "GFPGAN_FACE_WEIGHT", "RESTORE_UNSHARP_AMOUNT",
                     "RESTORE_UNSHARP_RADIUS", "RESTORE_DETAIL_SIGMA", "RESTORE_TEXTURE_SCALE_MIN",
                     "RESTORE_TEXTURE_SCALE_MAX", "RESTORE_NOISE_SIGMA_MAX", "RESTORE_NOISE_MIN_SIGMA",
                     "RESTORE_TEXTURE_BLEND_AMOUNT",
                     "FEATURE_LOCK_LANDMARK_RANGES",
                     "OCCLUSION_MIN_FACE_AREA_RATIO", "OCCLUSION_LUMA_THRESHOLD_MIN",
                     "OCCLUSION_LUMA_THRESHOLD_RATIO", "OCCLUSION_CHROMA_THRESHOLD_MIN",
                     "OCCLUSION_CHROMA_THRESHOLD_RATIO", "CHEEK_REF_CURRENT_WEIGHT",
                     "OCCLUSION_FEATHER_MIN_SIGMA", "OCCLUSION_FEATHER_WIDTH_RATIO",
                     "YAW_PROFILE_FADE_START", "YAW_EXTREME_RATIO", "YAW_PROFILE_FADE_END",
                     "YAW_PROFILE_FEATHER_BOOST", "YAW_POSE_MAX_DEGREES"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np, "cv2": cv2, "math": math}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def visual_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {
            "_face_contour_mask", "_is_quarter_turn", "_rotation_canvas_size",
            "_expanded_rotation_matrix", "_rotate_frame_upright", "_restore_upright_frame",
            "_visual_unit", "_visual_account_number", "build_visual_identity",
            "_skin_protection_mask", "_visual_face_anchor", "_head_region_mask",
            "_selfie_segmentation_mask", "_torso_cloth_mask", "_shift_outfit_colors",
            "_grade_background", "_restore_track_coordinates", "_apply_visual_identity",
        }
        constants = {
            "FFHQ_512", "VISUAL_IDENTITY_PALETTES", "VISUAL_SKIN_YCRCB_Y_MIN",
            "VISUAL_SKIN_YCRCB_CR_MIN", "VISUAL_SKIN_YCRCB_CR_MAX",
            "VISUAL_SKIN_YCRCB_CB_MIN", "VISUAL_SKIN_YCRCB_CB_MAX",
            "VISUAL_SKIN_HSV_H_MAX", "VISUAL_SKIN_HSV_H_WRAP_MIN",
            "VISUAL_SKIN_HSV_S_MIN", "VISUAL_SKIN_HSV_S_MAX", "VISUAL_SKIN_HSV_V_MIN",
            "VISUAL_SKIN_DILATE_PX", "VISUAL_SKIN_FEATHER_SIGMA",
            "VISUAL_OUTFIT_FEATHER_SIGMA", "VISUAL_OUTFIT_HUE_JITTER",
            "VISUAL_OUTFIT_SATURATION_JITTER", "VISUAL_OUTFIT_SATURATION_MIN",
            "VISUAL_OUTFIT_SATURATION_MAX", "VISUAL_OUTFIT_DARK_V_MIN",
            "VISUAL_OUTFIT_DARK_L_MAX", "VISUAL_BACKGROUND_TEMP_MAX",
            "FACE_UPPER_CONTOUR_SCALE", "FACE_LOWER_CONTOUR_SCALE",
            "FACE_UPPER_CONTOUR_RIDGE_RATIO",
            "VISUAL_BACKGROUND_TINT_MAX", "VISUAL_BACKGROUND_CONTRAST_MIN",
            "VISUAL_BACKGROUND_CONTRAST_MAX", "VISUAL_VIGNETTE_MIN",
            "VISUAL_VIGNETTE_MAX",
        }
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
        namespace = {"np": np, "cv2": cv2, "math": math, "hashlib": hashlib,
                     "SimpleNamespace": SimpleNamespace}
        exec(compile(ast.Module(body=assigns + nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def swapper_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        nodes = [n for n in tree.body
                 if isinstance(n, ast.ClassDef) and n.name == "_FeatheredFaceSwapper"]
        namespace = {"np": np, "cv2": cv2}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    def debug_helpers(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
        names = {"_debug_render_enabled", "_debug_uint8", "_debug_save_png"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        namespace = {"np": np, "cv2": cv2, "os": __import__("os"), "Path": Path}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), namespace)
        return namespace

    @staticmethod
    def visual_fixture():
        """Upright synthetic Reel frame: gradient background, outfit torso, face/neck/arm skin."""
        height, width = 360, 240
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for row in range(height):
            frame[row, :, 0] = 90
            frame[row, :, 1] = int(60 + 80 * row / height)
            frame[row, :, 2] = 55
        skin = (118, 142, 205)  # BGR warm skin tone
        outfit = (190, 70, 35)  # BGR saturated blue outfit
        cv2.rectangle(frame, (55, 150), (185, height - 1), outfit, -1)
        cx, cy, rx, ry = 120, 105, 42, 52
        angles = np.linspace(0, 2 * math.pi, 106, endpoint=False)
        landmarks = np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)],
                             axis=1).astype(np.float32)
        cv2.fillPoly(frame, [np.rint(landmarks).astype(np.int32)], skin)
        # Non-skin eye/lip makeup inside the face: protected only by the tracked
        # face contour mask, not by the colour-based skin detector.
        cv2.rectangle(frame, (cx - 14, cy - 8), (cx + 14, cy + 8), (30, 180, 40), -1)
        cv2.rectangle(frame, (100, 150), (140, 175), skin, -1)  # neck
        cv2.rectangle(frame, (200, 180), (225, 320), skin, -1)  # bare arm / hand
        kps = np.array([[cx - 16, cy - 10], [cx + 16, cy - 10], [cx, cy + 2],
                        [cx - 12, cy + 24], [cx + 12, cy + 24]], dtype=np.float32)
        track = {"bbox": np.array([cx - rx, cy - ry, cx + rx, cy + ry], dtype=np.float32),
                 "kps": kps, "landmark_2d_106": landmarks, "upright_angle": 0.0}
        return frame, track, (cx, cy)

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

    def test_camera_matched_restoration_reduces_synthetic_sharpness_and_adds_sensor_noise(self):
        helpers = self.blend_helpers()
        self.assertEqual(helpers["LAB_MATCH_STRENGTH"], 0.78)
        self.assertEqual(helpers["LAB_STATS_CURRENT_WEIGHT"], 0.8)
        self.assertEqual(helpers["RESTORE_TEXTURE_BLEND_AMOUNT"], 0.14)
        self.assertEqual(helpers["GFPGAN_FACE_WEIGHT"], 0.60)
        self.assertEqual(helpers["GFPGAN_RESTORED_BLEND"], 0.60)
        self.assertEqual(helpers["GFPGAN_PRE_DETAIL_BLEND"], 0.40)
        rng = np.random.default_rng(11)
        size = 256
        base = np.full((size, size, 3), (120, 150, 190), dtype=np.float32)
        target = np.clip(base + rng.normal(0.0, 2.0, base.shape), 0, 255).astype(np.uint8)
        target = cv2.GaussianBlur(target, (0, 0), 0.5)
        mask = np.ones((size, size), dtype=bool)
        # Synthetic GFPGAN-style crop: smooth fill with crisp over-detailed edges.
        restored = np.full((size, size, 3), (120, 150, 190), dtype=np.uint8)
        cv2.rectangle(restored, (60, 60), (196, 196), (170, 200, 230), 3)
        cv2.line(restored, (60, 128), (196, 128), (60, 90, 120), 2)
        target_detail, target_noise = helpers["_camera_texture_stats"](target, mask)
        restored_detail, restored_noise = helpers["_camera_texture_stats"](restored, mask)
        self.assertGreater(restored_detail, target_detail)
        matched = helpers["_match_camera_texture"](restored, target, sample_mask=mask)
        matched_detail, matched_noise = helpers["_camera_texture_stats"](matched, mask)
        self.assertLess(matched_detail, restored_detail)
        self.assertGreater(matched_noise, restored_noise)
        self.assertLess(abs(matched_noise - target_noise), abs(restored_noise - target_noise) + 1.0)
        self.assertLess(matched_detail, restored_detail * 0.6)
        self.assertGreater(matched_noise, 0.5)

    def test_dual_zone_alpha_locks_upper_brow_and_forehead_without_lower_feather_bleed(self):
        helpers = self.blend_helpers()
        face = self.semantic_face(cx=150, cy=150, rx=70, ry=82)
        original = np.full((300, 300, 3), (100, 140, 180), dtype=np.uint8)
        mask = helpers["_face_contour_mask"](face, original.shape)
        inside = mask > 0
        x, y, w, h = cv2.boundingRect(mask)
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        edge_band = max(2.0, min(w, h) * helpers["BLEND_EDGE_BAND_RATIO"])
        feature_lock = helpers["_feature_lock_mask"](face, original.shape)
        sigma = float(helpers["FACE_LOWER_FEATHER_SIGMA"])
        upper_sigma = float(helpers["FACE_UPPER_FEATHER_SIGMA"])
        self.assertAlmostEqual(upper_sigma, 2.5, places=5)
        self.assertAlmostEqual(sigma, 6.0, places=5)
        self.assertEqual(helpers["FACE_UPPER_CONTOUR_SCALE"], 1.0)
        self.assertEqual(helpers["FACE_LOWER_CONTOUR_SCALE"], 0.93)
        alpha = helpers["_dual_zone_face_alpha"](
            inside.astype(np.float32), dist, feature_lock, edge_band, sigma)
        # Upper forehead/brow ridge keeps the full 1.00 contour scale: the mask
        # reaches the landmark top while the lower jaw/chin stays contracted.
        rows = np.flatnonzero(inside.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1])
        self.assertLessEqual(top, 70)
        self.assertLess(bottom, 228)
        # Zone 1: brows, glabella/bindi, eyes, nose and lips are all locked at 1.0.
        nose_hull = cv2.convexHull(face.landmark_2d_106[72:87]).reshape(-1, 2)
        nose_row, nose_col = (int(round(nose_hull[:, 1].mean())),
                              int(round(nose_hull[:, 0].mean())))
        eye_row, eye_col = 150 - 14, 150 - 20
        lip_row, lip_col = 150 + 23, 150
        checks = ((eye_row, eye_col), (lip_row, lip_col), (nose_row, nose_col),
                  (125, 128), (125, 172), (115, 150))
        for row, col in checks:
            self.assertTrue(feature_lock[row, col], (row, col))
            self.assertEqual(float(alpha[row, col]), 1.0, (row, col))
            self.assertTrue(inside[row, col], (row, col))
        # Upper forehead is inside the solid core and fully opaque (alpha 1.0).
        self.assertTrue(inside[106, 150])
        self.assertEqual(float(alpha[106, 150]), 1.0)
        self.assertTrue(np.all(alpha[feature_lock] == 1.0))
        core = dist >= edge_band
        self.assertTrue(core.any())
        self.assertTrue(np.all(alpha[core] == 1.0))
        # Zone 2: upper forehead perimeter uses the tight 2.5 sigma so original
        # eyebrow/bindi pixels cannot bleed through, while the lower jaw/chin
        # boundary keeps the softer wide 6.0 sigma feather.
        upper_row = 112
        upper_cols = np.flatnonzero(inside[upper_row])
        upper_edge = int(upper_cols.max())
        upper_profile = alpha[upper_row, upper_edge:upper_edge + int(math.ceil(3.5 * upper_sigma))]
        self.assertTrue(np.all(upper_profile[:-1] >= upper_profile[1:] - 1e-4))
        self.assertGreater(float(upper_profile[0]), 0.25)
        self.assertLess(float(upper_profile[0]), 0.75)
        self.assertLess(float(upper_profile[-1]), 0.01)
        upper_tail = float(alpha[upper_row, upper_edge + int(round(sigma))])

        lower_row = bottom - 5
        span = max(bottom - top, 1)
        self.assertGreater((lower_row - top) / span, helpers["FACE_LOWER_FEATHER_ROW_END"])
        lower_cols = np.flatnonzero(inside[lower_row])
        lower_edge = int(lower_cols.max())
        lower_profile = alpha[lower_row, lower_edge:lower_edge + int(math.ceil(3.5 * sigma))]
        self.assertTrue(np.all(lower_profile[:-1] >= lower_profile[1:] - 1e-4))
        self.assertGreater(float(lower_profile[0]), 0.25)
        self.assertLess(float(lower_profile[0]), 0.75)
        self.assertLess(float(lower_profile[-1]), 0.12)
        lower_tail = float(alpha[lower_row, lower_edge + int(round(sigma))])
        # Six pixels outside the contour the upper edge has essentially closed,
        # while the lower jaw/chin still carries the wide soft feather.
        self.assertLess(upper_tail, 0.06)
        self.assertGreater(lower_tail, 0.08)
        self.assertGreater(lower_tail, upper_tail * 4.0)
        self.assertGreaterEqual(
            int(np.count_nonzero((lower_profile > 0.05) & (lower_profile < 0.95))), 8)

    def test_restore_face_blends_subtle_target_high_frequency_microtexture(self):
        helpers = self.blend_helpers()
        self.assertEqual(helpers["RESTORE_TEXTURE_BLEND_AMOUNT"], 0.14)
        rng = np.random.default_rng(31)
        size = 192
        flat_target = np.full((size, size, 3), 128, dtype=np.uint8)
        grain = rng.normal(0.0, 9.0, (size, size)).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 0.7)
        textured_target = np.clip(128.0 + grain[..., None] * np.ones((1, 1, 3)),
                                  0, 255).astype(np.uint8)
        flat_restored = np.full((size, size, 3), 128, dtype=np.uint8)
        # Helper itself adds exactly 14% of the target HF luminance residual.
        blended = helpers["_blend_target_microtexture"](
            np.full((size, size, 3), 120.0, dtype=np.float32), textured_target)
        expected = 120.0 + 0.14 * helpers["_hf_luma"](textured_target)
        np.testing.assert_allclose(blended[..., 0], expected, atol=1e-4)
        np.testing.assert_allclose(blended[..., 1], expected, atol=1e-4)
        np.testing.assert_allclose(blended[..., 2], expected, atol=1e-4)
        # Zero target texture leaves a flat restored crop untouched.
        untouched = helpers["_blend_target_microtexture"](
            np.full((size, size, 3), 120.0, dtype=np.float32), flat_target)
        np.testing.assert_allclose(untouched, 120.0, atol=1e-4)
        # Through _match_camera_texture the restored crop picks up target grain
        # instead of staying a plastic flat fill.
        mask = np.ones((size, size), dtype=bool)
        matched = helpers["_match_camera_texture"](flat_restored, textured_target, sample_mask=mask)
        self.assertGreater(float(helpers["_hf_luma"](matched)[mask].std()), 0.5)
        flat_matched = helpers["_match_camera_texture"](flat_restored, flat_target, sample_mask=mask)
        self.assertEqual(float(helpers["_hf_luma"](flat_matched)[mask].std()), 0.0)
        # Micro-texture is luminance-only: channel differences stay near zero.
        channel_delta = np.abs(matched.astype(np.int16) - matched[..., :1].astype(np.int16)).mean()
        self.assertLess(float(channel_delta), 2.0)

    def test_restore_face_matches_camera_noise_and_uses_072_gfpgan_weight(self):
        helpers = self.blend_helpers()
        rng = np.random.default_rng(23)
        frame = np.clip(110 + rng.normal(0.0, 4.0, (240, 240, 3)), 0, 255).astype(np.uint8)
        points = np.array([[100, 100], [140, 100], [120, 118], [105, 140], [135, 140]],
                          dtype=np.float32)
        face = SimpleNamespace(kps=points, bbox=np.array([80, 80, 160, 160], dtype=np.float32))

        class FlatRestorer:
            def __init__(self):
                self.weight = None
            def get_inputs(self):
                return [SimpleNamespace(name='input', type='tensor(float)'),
                        SimpleNamespace(name='weight', type='tensor(float)')]
            def run(self, _, inputs):
                self.weight = inputs['weight'].copy()
                return [np.full((1, 3, 512, 512), -0.12, dtype=np.float32)]

        restorer = FlatRestorer()
        restored = helpers["_restore_face"](frame, face, restorer)
        self.assertAlmostEqual(float(restorer.weight[0]), 0.60, places=5)
        self.assertEqual(restored.shape, frame.shape)
        self.assertTrue(np.isfinite(restored).all())
        # The flat synthetic GFPGAN crop must pick up the target's camera noise
        # inside the blended face instead of looking plastic.
        hf = helpers["_hf_luma"](restored)[100:140, 100:140]
        self.assertGreater(float(hf.std()), 0.4)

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
        self.assertLess(matched_error, raw_error * 0.40)
        self.assertLess(abs(float(matched_lab[0] - target_lab[0])), 6.0)

    def test_lab_color_statistics_smooth_80_20_and_reset_after_scene_cut(self):
        helpers = self.blend_helpers()
        mask = np.ones((40, 40), dtype=bool)
        patch = np.full((40, 40, 3), (140, 120, 190), dtype=np.uint8)
        first_target = np.full((40, 40, 3), (90, 130, 170), dtype=np.uint8)
        second_target = np.full((40, 40, 3), (150, 170, 210), dtype=np.uint8)
        _, first_stats = helpers["_match_face_lab"](
            first_target, patch, mask, return_stats=True)
        _, smoothed = helpers["_match_face_lab"](
            second_target, patch, mask, previous_stats=first_stats, return_stats=True)
        current = cv2.cvtColor(second_target, cv2.COLOR_BGR2LAB).astype(np.float32)[mask].mean(axis=0)
        expected = 0.8 * current + 0.2 * first_stats["target_mean"]
        np.testing.assert_allclose(smoothed["target_mean"], expected, atol=1e-5)
        self.assertEqual(helpers["LAB_STATS_CURRENT_WEIGHT"], 0.8)

        track_helpers = self.filter_helpers()
        tracks = []
        face = self.make_face((200, 300))
        tracks = [track_helpers["_smooth_face_keypoints"](
            face, tracks, set(), frame_width=1000, timestamp=0.0)]
        tracks[0]["lab_stats"] = first_stats
        cut_face = self.make_face((600, 300))
        reset = track_helpers["_smooth_face_keypoints"](
            cut_face, tracks, set(), frame_width=1000, timestamp=1/30)
        self.assertTrue(reset["scene_cut"])
        self.assertIsNone(reset["lab_stats"])

    def test_protect_face_blend_uses_lab_matching_and_feathered_alpha_without_seamless_clone(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("seamlessClone", source)
        self.assertNotIn("NORMAL_CLONE", source)
        self.assertIn("cv2.COLOR_BGR2LAB", source)
        self.assertIn("cv2.distanceTransform", source)
        self.assertIn("BLEND_EDGE_BAND_RATIO = 0.12", source)
        self.assertIn("LAB_STATS_CURRENT_WEIGHT = 0.8", source)
        self.assertIn("LAB_MATCH_STRENGTH = 0.78", source)
        self.assertIn("sigma = float(FACE_LOWER_FEATHER_SIGMA)", source)
        self.assertIn("alpha = _dual_zone_face_alpha(contour, dist, feature_lock, edge_band, sigma)", source)
        self.assertIn("sigmaX=max(1.0, sigma * FACE_LOWER_FEATHER_SECONDARY_RATIO)", source)
        self.assertIn("FACE_UPPER_FEATHER_SIGMA = 2.5", source)
        self.assertIn("FACE_LOWER_FEATHER_SIGMA = 6.0", source)
        helpers = self.blend_helpers()
        face = self.semantic_face(cx=48, cy=48, rx=34, ry=38)
        original = np.full((96, 96, 3), (100, 140, 180), dtype=np.uint8)
        swapped = np.full((96, 96, 3), (160, 125, 195), dtype=np.uint8)
        mask = helpers["_face_contour_mask"](face, original.shape)
        inside, dist, edge_band = self.face_geometry(original, helpers, face)
        sample_mask = inside & (dist >= edge_band)
        matched = helpers["_match_face_lab"](original, swapped, sample_mask)
        result = helpers["_protect_face_blend"](original, swapped, face)

        # The broad Gaussian has a tiny soft tail outside the contracted contour;
        # distant background remains unchanged and the edge stays gradual.
        far_background = np.zeros(mask.shape, dtype=bool)
        far_background[:4, :] = True
        far_background[-4:, :] = True
        far_background[:, :4] = True
        far_background[:, -4:] = True
        spill = np.abs(result[far_background].astype(np.int16) - original[far_background]).mean()
        self.assertLess(float(spill), 8.0)
        # Solid inner core = alpha 1.0 on the LAB-matched patch.
        self.assertTrue(np.array_equal(result[48, 48], matched[48, 48]))
        full_delta = float(matched[48, 48, 0]) - 100.0
        self.assertGreater(abs(full_delta), 4.0)
        alpha = (result[..., 0].astype(np.float32) - 100.0) / full_delta
        self.assertAlmostEqual(float(alpha[48, 48]), 1.0, places=2)
        # Outer 12% edge feathers smoothly from the solid core to the boundary.
        row = np.flatnonzero(mask[48] > 0)
        right_edge = int(row.max())
        start = right_edge - int(math.ceil(edge_band)) - 1
        edge_profile = [float(alpha[48, x]) for x in range(start, right_edge + 1)]
        self.assertGreater(edge_profile[0], 0.75)
        self.assertLess(edge_profile[-1], 0.65)
        self.assertTrue(all(edge_profile[i] >= edge_profile[i + 1] - 1e-2
                            for i in range(len(edge_profile) - 1)))
        self.assertGreaterEqual(sum(1 for value in edge_profile if 0.1 < value < 0.9), 2)

    def test_eye_and_bindi_details_stay_solid_under_feature_lock(self):
        helpers = self.blend_helpers()
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("_feature_lock_mask", source)
        self.assertIn("_foreground_occluder_mask", source)
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        original[62:71, 48:72] = (10, 10, 10)  # eye detail
        original[39:49, 75:85] = (25, 25, 35)  # bindi detail
        swapped = np.full_like(original, (150, 120, 200))
        locked = helpers["_feature_lock_mask"](face, original.shape)
        # Left eye, both eyebrows, glabella/bindi, nose bridge and outer lip are
        # all locked so original brows/bindis can never ghost through.
        self.assertTrue(locked[66, 60])
        self.assertTrue(locked[57, 60])
        self.assertTrue(locked[57, 100])
        self.assertTrue(locked[66, 100])
        self.assertGreater(int(locked[68:76, 76:84].sum()), 0)
        self.assertTrue(locked[103, 80])
        self.assertTrue(locked[44, 80])
        result = helpers["_protect_face_blend"](original, swapped, face)
        for row, col in ((66, 60), (44, 80)):
            self.assertFalse(np.array_equal(result[row, col], original[row, col]))

    def test_gaussian_feather_is_smooth_for_hair_and_finger_colored_details(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        original[40:96, 72:88] = (30, 30, 160)  # large finger occluder crossing the face
        original[40:43, 60:100] = (30, 25, 25)  # fine hair strand
        swapped = np.full_like(original, (150, 120, 200))
        result = helpers["_protect_face_blend"](original, swapped, face)
        self.assertEqual(result.shape, original.shape)
        self.assertTrue(np.isfinite(result).all())
        # The large finger occluder stays cleanly in front of the swapped face.
        self.assertTrue(np.array_equal(result[74, 74], original[74, 74]))
        self.assertIn("sigma = float(FACE_LOWER_FEATHER_SIGMA)",
                      (ROOT / "server.py").read_text(encoding="utf-8"))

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
        self.assertAlmostEqual(helpers["_upright_rotation_for_roll"](dominant), 180.0, places=4)
        # Small rolls keep the native frame; above 18 deg apply the exact angle.
        self.assertEqual(helpers["_upright_rotation_for_roll"](18.0), 0.0)
        self.assertAlmostEqual(helpers["_upright_rotation_for_roll"](18.1), 18.1, places=5)
        self.assertAlmostEqual(helpers["_upright_rotation_for_roll"](65.0), 65.0, places=5)
        self.assertAlmostEqual(helpers["_upright_rotation_for_roll"](110.0), 110.0, places=5)
        self.assertAlmostEqual(helpers["_upright_rotation_for_roll"](-25.1), -25.1, places=5)
        self.assertEqual(helpers["_upright_rotation_for_roll"](None), 0.0)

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

        def rolled_view(image, roll):
            """Synthesize a camera frame whose eye line has the requested roll."""
            height, width = image.shape[:2]
            radians = math.radians(-roll)
            cos_a, sin_a = abs(math.cos(radians)), abs(math.sin(radians))
            output_w = int(math.ceil(width * cos_a + height * sin_a))
            output_h = int(math.ceil(width * sin_a + height * cos_a))
            matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), -roll, 1.0)
            matrix[0, 2] += (output_w - width) / 2
            matrix[1, 2] += (output_h - height) / 2
            expanded = cv2.warpAffine(image, matrix, (output_w, output_h),
                                      flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            left = (output_w - width) // 2
            top = (output_h - height) // 2
            return expanded[top:top + height, left:left + width]

        upright_frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        for point, color in zip(upright_points, colors):
            cv2.circle(upright_frame, (int(point[0]), int(point[1])), 7, color, -1)
        corners = np.array([[[0, 0], [255, 0], [255, 255], [0, 255]]], dtype=np.float32)
        for angle in (90.0, 180.0, 270.0, 65.0, 110.0, -65.0):
            # Rolled source frame that must be rotated upright for detection/inference.
            rolled_frame = rolled_view(upright_frame, angle)
            rolled_kps = np.stack([centroid(rolled_frame, color) for color in colors])
            roll = helpers["_eye_roll_degrees"](rolled_kps)
            expected_delta = (float(roll) - angle + 180.0) % 360.0 - 180.0
            self.assertLess(abs(expected_delta), 0.5, f"{angle} deg synthetic roll measured {roll}")
            rotation = helpers["_upright_rotation_for_roll"](roll)
            self.assertAlmostEqual(float(rotation), float(roll), places=6)
            upright_again = helpers["_rotate_frame_upright"](rolled_frame, rotation)
            expected_size = helpers["_rotation_canvas_size"](256, 256, rotation)
            self.assertEqual((upright_again.shape[1], upright_again.shape[0]), expected_size)
            matrix = helpers["_expanded_rotation_matrix"](256, 256, rotation, expected_size)
            moved_corners = cv2.transform(corners, matrix)[0]
            self.assertTrue((moved_corners[:, 0] >= -1e-5).all() and
                            (moved_corners[:, 0] <= expected_size[0] - 1.0 + 1e-5).all(), moved_corners)
            self.assertTrue((moved_corners[:, 1] >= -1e-5).all() and
                            (moved_corners[:, 1] <= expected_size[1] - 1.0 + 1e-5).all(), moved_corners)
            upright_kps_now = np.stack([centroid(upright_again, color) for color in colors])
            upright_roll = helpers["_eye_roll_degrees"](upright_kps_now)
            self.assertLess(abs(float(upright_roll)), 0.35,
                            f"{angle} deg frame reached detection at {upright_roll:.2f} deg")
            face = SimpleNamespace(kps=upright_kps_now, landmark_2d_106=None,
                                   bbox=np.array([76, 98, 400, 410], dtype=np.float32))
            session = FakeRestorer()
            restored_upright = helpers["_restore_face"](upright_again, face, session)
            self.assertIsNotNone(session.tensor)
            self.assertEqual(session.tensor.shape, (1, 3, 512, 512))
            self.assertAlmostEqual(float(session.weight[0]), 0.60, places=5)
            rgb = session.tensor[0]
            red = (rgb[0] > 0.5) & (rgb[1] < -0.25) & (rgb[2] < -0.25)
            green = (rgb[1] > 0.5) & (rgb[0] < -0.25) & (rgb[2] < -0.25)
            self.assertGreater(int(red.sum()), 20)
            self.assertGreater(int(green.sum()), 20)
            ry, rx = np.nonzero(red)
            gy, gx = np.nonzero(green)
            crop_roll = math.degrees(math.atan2(float(gy.mean() - ry.mean()), float(gx.mean() - rx.mean())))
            # GFPGAN always receives an upright (horizontal eye-line) face, including
            # continuous non-90-degree rolls.
            self.assertLess(abs(crop_roll), 0.5, f"{angle} deg frame reached GFPGAN at {crop_roll:.2f} deg")
            # Rotating the composited upright frame back by -rotation restores the
            # original rolled canvas at exactly (width, height).
            restored_rolled = helpers["_restore_upright_frame"](restored_upright, rotation, (256, 256))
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
        start = source.index("def _swap_frame(")
        body = source[start:source.index("\ndef swap_video(", start)]
        idx_roll = body.index("_upright_rotation_for_roll(_dominant_face_roll(faces))")
        idx_height = body.index("height = int(frame.shape[0])")
        idx_rotate = body.index("_rotate_frame_upright(frame, rotation)")
        idx_redetect = body.index("analysis.get(upright_frame)")
        idx_model = body.index("model.get(frame, target_face, source_face")
        idx_restore_face = body.index("_restore_face(swapped_frame, target_face, restorer)")
        idx_restore_frame = body.index("_restore_upright_frame(frame, upright_angle, (width, height))")
        self.assertLess(idx_roll, idx_rotate)
        self.assertLess(idx_height, idx_rotate)
        self.assertLess(idx_rotate, idx_redetect)
        self.assertLess(idx_redetect, idx_model)
        self.assertLess(idx_model, idx_restore_face)
        self.assertLess(idx_restore_face, idx_restore_frame)
        swap_start = source.index("def swap_video(", start)
        swap_body = source[swap_start:source.index("\napp = FastAPI", swap_start)]
        self.assertIn("_swap_frame(", swap_body)
        self.assertIn("_polish_frame(frame)", swap_body)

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
        restore_face = source[source.index("def _restore_face("):source.index("def _face_contour_mask(")]
        match_texture = source[source.index("def _match_camera_texture("):source.index("def _restore_face(")]
        self.assertIn("GFPGAN_FACE_WEIGHT = 0.60", source)
        self.assertIn("GFPGAN_RESTORED_BLEND = 0.60", source)
        self.assertIn("GFPGAN_PRE_DETAIL_BLEND = 0.40", source)
        self.assertIn("cv2.INTER_LANCZOS4", restore_face)
        self.assertIn("RESTORE_UNSHARP_AMOUNT = 0.22", source)
        self.assertIn("RESTORE_UNSHARP_RADIUS = 1.0", source)
        self.assertIn("RESTORE_TEXTURE_BLEND_AMOUNT = 0.14", source)
        self.assertIn("np.array([GFPGAN_FACE_WEIGHT], dtype=dtype)", restore_face)
        self.assertIn("_blend_target_microtexture(matched, target)", match_texture)
        self.assertIn("cv2.GaussianBlur(restored, (0, 0), RESTORE_UNSHARP_RADIUS)", match_texture)
        self.assertIn("cv2.addWeighted(restored.astype(np.float32), 1.0 + RESTORE_UNSHARP_AMOUNT,", match_texture)
        self.assertIn("softened.astype(np.float32), -RESTORE_UNSHARP_AMOUNT, 0)", match_texture)
        self.assertIn("def _camera_texture_stats(image, sample_mask=None):", source)
        self.assertIn("def _hf_luma(image):", source)
        self.assertIn("_match_camera_texture(restored, target_crop, sample_mask=texture_mask)", restore_face)
        self.assertIn("np.random.default_rng(seed)", match_texture)
        self.assertIn("luma_noise = rng.normal(0.0, noise_sigma, matched.shape[:2])", match_texture)
        # Camera-matched detail/noise runs before inverse warping/downsampling/blending.
        self.assertLess(
            restore_face.index("_match_camera_texture(restored, target_crop"),
            restore_face.index("cv2.warpAffine(restored, inverse"),
        )
        self.assertLess(
            restore_face.index("cv2.warpAffine(restored, inverse"),
            restore_face.index("alpha = cv2.warpAffine(mask, inverse"),
        )
        self.assertIn("MODELS / 'GFPGANv1.4.onnx'", source)
        self.assertRegex(source, r"RESTORE_SHA = '[0-9a-f]{64}'")
        self.assertIn("digest(RESTORE_FILE) != RESTORE_SHA", source)
        self.assertIn("ort.InferenceSession(str(RESTORE_FILE)", source)
        self.assertIn("cv2.warpAffine(frame, matrix, (512, 512)", source)
        restore_face = source[source.index("def _restore_face("):source.index("def _face_contour_mask(")]
        self.assertNotIn("getRotationMatrix2D", restore_face)
        self.assertIn("getRotationMatrix2D", source)
        self.assertIn("_rotate_frame_upright(frame, rotation)", source)
        self.assertIn("_restore_upright_frame(frame, upright_angle, (width, height))", source)


    def simulate_dropout_frames(self, helpers, detections):
        model_calls = []

        class FakeAnalysis:
            def __init__(self, items):
                self.items, self.index = items, 0
            def get(self, frame):
                result = self.items[self.index] if self.index < len(self.items) else []
                self.index += 1
                return result

        class FakeModel:
            def get(self, frame, target_face, source_face, paste_back=True):
                model_calls.append(target_face)
                output = frame.copy()
                cx = int(round((target_face.bbox[0] + target_face.bbox[2]) / 2))
                cy = int(round((target_face.bbox[1] + target_face.bbox[3]) / 2))
                output[cy - 3:cy + 3, cx - 3:cx + 3] = (0, 0, 255)
                return output

        def fake_restore(frame, target_face, restorer):
            return frame

        def fake_tone(target, swapped, target_face):
            return swapped

        def fake_blend(original, swapped, target_face, previous_stats=None, return_stats=False):
            stats = dict(previous_stats or {})
            stats['blends'] = stats.get('blends', 0) + 1
            return (swapped, stats) if return_stats else swapped

        helpers["_restore_face"] = fake_restore
        helpers["_match_face_skin_tone"] = fake_tone
        helpers["_protect_face_blend"] = fake_blend
        source_face = SimpleNamespace(bbox=np.array([0, 0, 10, 10], dtype=np.float32))
        analysis = FakeAnalysis(detections)
        model = FakeModel()
        previous_tracks = []
        outputs, swapped_flags, track_history = [], [], []
        for index in range(len(detections)):
            source = np.full((160, 160, 3), (40, 60, 80), dtype=np.uint8)
            frame, previous_tracks, swapped = helpers["_swap_frame"](
                source.copy(), index / 30.0, 160, previous_tracks,
                analysis, model, source_face, None)
            outputs.append(frame)
            swapped_flags.append(swapped)
            track_history.append(previous_tracks)
        return outputs, swapped_flags, track_history, model_calls

    def test_one_to_six_frame_detection_dropout_holds_track_without_unswapped_flash(self):
        helpers = self.frame_helpers()
        face = self.make_face((80, 80))
        # Six consecutive missed detections reuse ages 1..6; frame 7 drops the track.
        outputs, swapped_flags, history, calls = self.simulate_dropout_frames(
            helpers, [[face]] + [[] for _ in range(7)])
        self.assertEqual(swapped_flags, [True] * 7 + [False])
        self.assertEqual(len(calls), 7)
        smoothed_kps = history[0][0]["kps"].copy()
        for age in range(1, 7):
            self.assertEqual(len(history[age]), 1)
            self.assertEqual(history[age][0]["missed_frames"], age)
            self.assertTrue(np.array_equal(history[age][0]["kps"], smoothed_kps))
            self.assertIs(history[age][0]["kps_filter"], history[0][0]["kps_filter"])
            self.assertIsNotNone(history[age][0]["lab_stats"])
            # Held frame is swapped (red marker), never the raw unswapped source.
            self.assertGreater(int(outputs[age][80, 80, 2]), 200)
            self.assertNotEqual(int(outputs[age][80, 80, 0]), 40)
        held_calls = calls[1:7]
        for age, held_face in enumerate(held_calls, start=1):
            self.assertEqual(held_face.hold_age, age)
            self.assertAlmostEqual(held_face.hold_decay, helpers["TRACK_HOLD_DECAY"] ** age, places=5)
            self.assertLess(held_face.hold_decay, 1.0)
            self.assertTrue(np.array_equal(held_face.kps, smoothed_kps))
        # After the 6-frame cap the track is released, not held forever.
        self.assertEqual(history[7], [])
        self.assertTrue(np.array_equal(outputs[7], np.full((160, 160, 3), (40, 60, 80), dtype=np.uint8)))
        # Every dropout length from 1 through 6 keeps swapping and resumes cleanly.
        for length in range(1, 7):
            fresh_face = self.make_face((80, 80))
            outputs, flags, history, calls = self.simulate_dropout_frames(
                helpers, [[fresh_face]] + [[] for _ in range(length)] + [[fresh_face]])
            self.assertEqual(flags, [True] * (length + 2), f"dropout {length}")
            self.assertEqual(len(calls), length + 2)
            for index in range(1, length + 1):
                self.assertGreater(int(outputs[index][80, 80, 2]), 200)

    def test_rolled_frame_swap_restores_original_height_including_held_tracks(self):
        helpers = self.frame_helpers()
        helpers["_restore_face"] = lambda frame, target_face, restorer: frame
        helpers["_match_face_skin_tone"] = lambda target, swapped, target_face: swapped
        helpers["_protect_face_blend"] = (
            lambda original, swapped, target_face, previous_stats=None, return_stats=False:
            (swapped, dict(previous_stats or {})) if return_stats else swapped)

        rolled_face = self.make_face((80, 80))
        rolled_face.kps[1, 1] += 10.0  # ~22.6 deg eye-line roll exceeds 18 deg threshold
        # Rotating the 160x160 frame upright expands it to 210x210; a face that was
        # centered at (80, 80) stays centered at the expanded canvas center (105, 105).
        upright_face = self.make_face((105, 105))

        class SequenceAnalysis:
            def __init__(self, responses):
                self.responses = list(responses)

            def get(self, frame):
                return self.responses.pop(0) if self.responses else []

        class MarkerModel:
            def get(self, frame, target_face, source_face, paste_back=True):
                output = frame.copy()
                cx = int(round((target_face.bbox[0] + target_face.bbox[2]) / 2))
                cy = int(round((target_face.bbox[1] + target_face.bbox[3]) / 2))
                output[cy - 5:cy + 5, cx - 5:cx + 5] = (0, 0, 255)
                return output

        source_face = SimpleNamespace(bbox=np.array([0, 0, 10, 10], dtype=np.float32))
        source = np.full((160, 160, 3), (40, 60, 80), dtype=np.uint8)
        analysis = SequenceAnalysis([[rolled_face], [upright_face], [], []])
        frame, tracks, swapped = helpers["_swap_frame"](
            source.copy(), 0.0, 160, [], analysis, MarkerModel(), source_face, None)
        self.assertTrue(swapped)
        self.assertEqual(frame.shape, source.shape)
        self.assertTrue(np.isfinite(frame).all())
        self.assertEqual(len(tracks), 1)
        self.assertAlmostEqual(tracks[0]["upright_angle"], math.degrees(math.atan2(10.0, 24.0)), places=3)
        # The swapped marker near the rotated frame center maps back intact.
        self.assertGreater(int(frame[80, 80, 2]), 200)

        # A follow-up missed detection rotates by the held track's angle, swaps the
        # held face, and still restores to the original (width, height).
        frame, tracks, swapped = helpers["_swap_frame"](
            source.copy(), 1.0 / 30.0, 160, tracks, analysis, MarkerModel(), source_face, None)
        self.assertTrue(swapped)
        self.assertEqual(frame.shape, source.shape)
        self.assertTrue(np.isfinite(frame).all())
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["missed_frames"], 1)
        self.assertGreater(int(frame[80, 80, 2]), 200)

    def test_large_foreground_hand_occluder_stays_in_front_with_locked_features_solid(self):
        helpers = self.blend_helpers()
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("OCCLUSION_MIN_FACE_AREA_RATIO = 0.045", source)
        self.assertIn("OCCLUSION_FEATHER_MIN_SIGMA = 7.0", source)
        self.assertIn("OCCLUSION_FEATHER_WIDTH_RATIO = 0.05", source)
        self.assertIn("sigma = max(OCCLUSION_FEATHER_MIN_SIGMA, face_width * OCCLUSION_FEATHER_WIDTH_RATIO)", source)
        self.assertIn("cv2.GaussianBlur(binary, (0, 0), sigmaX=sigma, sigmaY=sigma)", source)
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        cv2.rectangle(original, (42, 78), (62, 116), (30, 30, 160), -1)  # large hand on cheek/jaw
        original[62:71, 48:72] = (10, 10, 10)    # eye detail inside locked eye polygon
        original[100:107, 74:86] = (10, 10, 10)  # lip detail inside locked outer-lip polygon
        original[39:49, 75:85] = (25, 25, 35)    # small bindi on the forehead
        swapped = np.full_like(original, (150, 120, 200))
        locked = helpers["_feature_lock_mask"](face, original.shape)
        self.assertTrue(locked[66, 60])
        self.assertTrue(locked[57, 60])
        self.assertTrue(locked[103, 80])
        self.assertTrue(locked[44, 80])
        foreground = helpers["_foreground_occluder_mask"](original, face)
        # Large hand area (>= 4.5% face box) stays fully opaque in front.
        self.assertGreaterEqual(float(foreground[98, 52]), 0.99)
        self.assertGreaterEqual(float(foreground[105, 52]), 0.99)
        self.assertGreaterEqual(float(foreground[88, 48]), 0.99)
        self.assertLess(float(foreground[10, 10]), 0.01)
        # Edge feathering is gradual across the hand boundary.
        profile = foreground[98, 25:82]
        self.assertGreater(int(((profile > 0.05) & (profile < 0.95)).sum()), 8)
        self.assertLess(float(np.abs(np.diff(profile)).max()), 0.25)
        # Edge-aware gating keeps the surrounding target cheek outside the hand
        # at zero so it never leaks as an unswapped patch around the occluder.
        self.assertLess(float(foreground[98, 68]), 0.01)
        self.assertLess(float(foreground[98, 75]), 0.005)
        result = helpers["_protect_face_blend"](original, swapped, face)
        for row, col in ((98, 52), (105, 52), (88, 48)):
            self.assertTrue(np.array_equal(result[row, col], original[row, col]))
        # Locked eye/lip polygons and the small bindi stay 100% solid swapped face.
        solid = result[44, 80]
        for row, col in ((66, 60), (103, 80), (44, 80)):
            self.assertTrue(np.array_equal(result[row, col], solid))
            self.assertFalse(np.array_equal(result[row, col], original[row, col]))

    def test_small_divergent_details_below_occluder_area_threshold_are_ignored(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        cv2.rectangle(original, (100, 96), (112, 110), (30, 30, 160), -1)  # < 4.5% of face box
        foreground = helpers["_foreground_occluder_mask"](original, face)
        self.assertEqual(float(foreground.max()), 0.0)

    def test_morphological_close_fills_small_holes_inside_a_hand(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        cv2.rectangle(original, (42, 78), (62, 116), (30, 30, 160), -1)
        original[92:95, 49:52] = (100, 140, 180)  # tiny skin-colored hole/highlight in hand
        foreground = helpers["_foreground_occluder_mask"](original, face)
        self.assertGreaterEqual(float(foreground[93, 50]), 0.99)
        self.assertGreaterEqual(float(foreground[98, 52]), 0.99)
        # Cheek well away from the hand silhouette remains switched to the face.
        self.assertLess(float(foreground[98, 70]), 0.01)

    def test_edge_gated_hand_mask_never_leaks_target_cheek_into_swapped_face(self):
        helpers = self.blend_helpers()
        face = self.semantic_face()
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        cv2.rectangle(original, (42, 78), (62, 116), (30, 30, 160), -1)
        swapped = np.full_like(original, (150, 120, 200))
        result = helpers["_protect_face_blend"](original, swapped, face)
        # The hand itself stays pinned to the original frame.
        for row, col in ((98, 52), (105, 52), (88, 48)):
            self.assertTrue(np.array_equal(result[row, col], original[row, col]))
        # Immediately outside the hand the face swap resumes smoothly; the
        # original cheek color cannot leak as an unswapped halo.
        swapped_cheek = result[98, 80].astype(np.int16)
        self.assertGreater(int(np.abs(swapped_cheek - original[98, 68].astype(np.int16)).max()), 5)
        self.assertLessEqual(
            int(np.abs(result[98, 68].astype(np.int16) - swapped_cheek).max()), 4)
        self.assertLessEqual(
            int(np.abs(result[98, 72].astype(np.int16) - swapped_cheek).max()), 1)

    def test_side_profile_yaw_attenuates_swap_smoothly_and_locks_full_profile(self):
        helpers = self.blend_helpers()
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertIn("YAW_PROFILE_FADE_START = 0.55", source)
        self.assertIn("YAW_EXTREME_RATIO = 0.65", source)
        self.assertIn("YAW_PROFILE_FADE_END = 0.80", source)
        self.assertIn("YAW_PROFILE_FEATHER_BOOST = 1.5", source)
        self.assertIn("sigma *= 1.0 + YAW_PROFILE_FEATHER_BOOST * (1.0 - yaw_multiplier)", source)

        frontal = self.semantic_face()
        self.assertAlmostEqual(float(helpers["_estimate_face_yaw_ratio"](frontal)), 0.0, places=5)
        half = self.semantic_face()
        half.kps[2, 0] += 10.0  # eye span is 40 px -> offset ratio 0.5
        self.assertAlmostEqual(float(helpers["_estimate_face_yaw_ratio"](half)), 0.5, places=5)
        extreme = self.semantic_face()
        extreme.kps[2, 0] += 16.0  # offset ratio 0.8
        self.assertAlmostEqual(float(helpers["_estimate_face_yaw_ratio"](extreme)), 0.8, places=5)
        pose_only = SimpleNamespace(kps=np.zeros((0, 2)), pose=np.array([0.0, 72.0, 0.0], dtype=np.float32))
        self.assertAlmostEqual(float(helpers["_estimate_face_yaw_ratio"](pose_only)), 0.8, places=5)

        multiplier = helpers["_yaw_blend_multiplier"]
        self.assertEqual(float(multiplier(0.55)), 1.0)
        self.assertEqual(float(multiplier(0.80)), 0.0)
        self.assertAlmostEqual(float(multiplier(0.65)), 0.648, places=3)
        samples = [float(multiplier(ratio)) for ratio in np.linspace(0.55, 0.80, 11)]
        self.assertTrue(all(samples[i] >= samples[i + 1] for i in range(len(samples) - 1)))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in samples))

        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        swapped = np.full_like(original, (150, 120, 200))
        frontal_result, frontal_stats = helpers["_protect_face_blend"](
            original, swapped, self.semantic_face(), return_stats=True)
        mid_face = self.semantic_face()
        mid_face.kps[2, 0] += 13.0  # yaw ratio 0.65
        mid_result, mid_stats = helpers["_protect_face_blend"](
            original, swapped, mid_face, return_stats=True)
        full_result, full_stats = helpers["_protect_face_blend"](
            original, swapped, extreme, return_stats=True)
        self.assertEqual(float(frontal_stats["yaw_blend"]), 1.0)
        self.assertAlmostEqual(float(mid_stats["yaw_blend"]), 0.648, places=3)
        self.assertEqual(float(full_stats["yaw_blend"]), 0.0)
        center = (80, 80)
        frontal_delta = float(np.linalg.norm(
            frontal_result[center].astype(np.float32) - original[center].astype(np.float32)))
        mid_delta = float(np.linalg.norm(
            mid_result[center].astype(np.float32) - original[center].astype(np.float32)))
        self.assertGreater(frontal_delta, 4.0)
        self.assertGreater(mid_delta, 0.5)
        self.assertLess(mid_delta, frontal_delta)
        # At extreme profile the blend fully returns the original target frame,
        # avoiding floating jawline/cheek/ear seams on side turns.
        self.assertTrue(np.array_equal(full_result, original))

    def test_visual_identity_is_deterministic_per_account_and_reel(self):
        helpers = self.visual_helpers()
        build = helpers["build_visual_identity"]
        first = build(seed="reel-abc", account_id="account_1")
        again = build(seed="reel-abc", account_id="account_1")
        self.assertEqual(first, again)
        other_reel = build(seed="reel-xyz", account_id="account_1")
        other_account = build(seed="reel-abc", account_id="account_2")
        self.assertNotEqual(first, other_account)
        self.assertNotEqual(first["outfit_hue"], other_account["outfit_hue"])
        self.assertNotEqual(first, other_reel)
        self.assertEqual(helpers["_visual_account_number"]("account_10"), 10)
        self.assertEqual(helpers["_visual_account_number"]("account_2"), 2)
        self.assertEqual(helpers["_visual_account_number"](""), 0)
        tens = [build(seed="same-reel", account_id=f"account_{index}")
                for index in range(1, 11)]
        self.assertEqual(len({item["name"] for item in tens}), 10)
        self.assertEqual(len({item["outfit_hue"] for item in tens}), 10)
        # Deterministic math only: the parameters never mutate global RNG state.
        import random
        random.seed(1234)
        before = random.random()
        build(seed="anything", account_id="account_3")
        random.seed(1234)
        self.assertEqual(before, random.random())

    def test_visual_identity_recolors_outfit_and_background_but_preserves_skin_and_face(self):
        helpers = self.visual_helpers()
        frame, track, (cx, cy) = self.visual_fixture()
        identity = helpers["build_visual_identity"](seed="reel-abc", account_id="account_1")
        result = helpers["_apply_visual_identity"](frame, identity, [track])
        graded_only = helpers["_grade_background"](frame, None, identity)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, np.uint8)
        # Face contour (including non-skin eye makeup), neck and bare arm/hand
        # receive zero outfit hue shift.  They still receive the same uniform
        # global grade as every other pixel, so there is no ungraded patch or
        # hard skin/hair/background colour step.
        self.assertTrue(np.array_equal(result[cy - 8:cy + 9, cx - 14:cx + 15],
                                       graded_only[cy - 8:cy + 9, cx - 14:cx + 15]))
        self.assertTrue(np.array_equal(result[cy - 30:cy + 30, cx - 30:cx + 30],
                                       graded_only[cy - 30:cy + 30, cx - 30:cx + 30]))
        self.assertTrue(np.array_equal(result[155:175, 100:141], graded_only[155:175, 100:141]))
        self.assertTrue(np.array_equal(result[180:321, 200:226], graded_only[180:321, 200:226]))
        # Non-skin outfit and the outer background get the account-specific look.
        outfit_pixels = np.any(result[230:350, 70:180] != frame[230:350, 70:180], axis=2)
        background_pixels = np.any(result[5:70, 5:235] != frame[5:70, 5:235], axis=2)
        self.assertGreater(float(outfit_pixels.mean()), 0.95)
        self.assertGreater(float(background_pixels.mean()), 0.90)
        # Deterministic and account-specific on the same input frame.
        repeat = helpers["_apply_visual_identity"](
            frame, helpers["build_visual_identity"](seed="reel-abc", account_id="account_1"), [track])
        self.assertTrue(np.array_equal(result, repeat))
        account_two = helpers["_apply_visual_identity"](
            frame, helpers["build_visual_identity"](seed="reel-abc", account_id="account_2"), [track])
        self.assertFalse(np.array_equal(result[230:350, 70:180], account_two[230:350, 70:180]))
        self.assertFalse(np.array_equal(result[5:70, 5:235], account_two[5:70, 5:235]))
        # Without tracker metadata the YCrCb + HSV skin detector still protects
        # any visible skin (e.g. arms/hands on a detection dropout frame).
        untracked = helpers["_apply_visual_identity"](frame, identity, [])
        untracked_graded = helpers["_grade_background"](frame, None, identity)
        self.assertTrue(np.array_equal(untracked[180:321, 200:226],
                                       untracked_graded[180:321, 200:226]))
        self.assertTrue(np.array_equal(untracked[cy - 30:cy + 30, cx - 30:cx - 20],
                                       untracked_graded[cy - 30:cy + 30, cx - 30:cx - 20]))
        self.assertFalse(np.array_equal(untracked[230:350, 70:180], frame[230:350, 70:180]))
        self.assertFalse(np.array_equal(untracked[5:70, 5:235], frame[5:70, 5:235]))
        # Never blur or resize the frame: protected skin stays crisp, not softened.
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        visual_body = source[source.index("def _apply_visual_identity("):
                             source.index("\ndef _swap_frame(")]
        self.assertNotIn("resize(", visual_body)
        self.assertNotIn("GaussianBlur(frame", visual_body)

    def test_visual_identity_has_no_rectangular_subject_mask_and_grades_globally(self):
        helpers = self.visual_helpers()
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("_subject_region_mask", source)
        self.assertNotIn("def _subject_region_mask", source)
        grade_body = source[source.index("def _grade_background("):
                             source.index("\ndef _restore_track_coordinates(")]
        for forbidden in ("cv2.boundingRect", "cv2.fillConvexPoly", "cv2.rectangle",
                          "foreground"):
            self.assertNotIn(forbidden, grade_body)
        anchor_body = source[source.index("def _visual_face_anchor("):
                             source.index("\ndef _head_region_mask(")]
        torso_body = source[source.index("def _torso_cloth_mask("):
                             source.index("\ndef _shift_outfit_colors(")]
        self.assertNotIn("bbox", anchor_body)
        self.assertNotIn("bbox", torso_body)
        self.assertIn("import mediapipe as mp", source)
        self.assertIn("SelfieSegmentation", source)
        self.assertIn("_selfie_segmentation_mask(frame)", torso_body)

        frame, _, _ = self.visual_fixture()
        identity = helpers["build_visual_identity"](seed="reel-abc", account_id="account_1")
        zero = helpers["_grade_background"](
            frame, np.zeros(frame.shape[:2], dtype=np.float32), identity)
        full = helpers["_grade_background"](
            frame, np.ones(frame.shape[:2], dtype=np.float32), identity)
        # The old subject mask input is ignored: grading is mask-free and global.
        self.assertTrue(np.array_equal(zero, full))
        uniform = np.full((360, 240, 3), (110, 120, 130), dtype=np.uint8)
        graded = helpers["_grade_background"](uniform, None, identity)
        self.assertFalse(np.array_equal(graded, uniform))
        # A smooth global LUT + vignette has no rectangular edge discontinuity.
        self.assertLessEqual(int(np.abs(np.diff(graded.astype(np.int16), axis=1)).max()), 4)
        self.assertLessEqual(int(np.abs(np.diff(graded.astype(np.int16), axis=0)).max()), 4)
        # Optional MediaPipe path degrades safely to the morphological fallback.
        helpers["_MEDIAPIPE_CACHE"] = None
        self.assertIsNone(helpers["_selfie_segmentation_mask"](frame))

    def test_visual_identity_outfit_palettes_are_gentle_and_dark_hair_gets_zero_shift(self):
        helpers = self.visual_helpers()
        identities = [helpers["build_visual_identity"](seed="same-reel", account_id=f"account_{i}")
                      for i in range(1, 11)]
        self.assertEqual(len({item["name"] for item in identities}), 10)
        for identity in identities:
            self.assertGreaterEqual(identity["outfit_hue"], -10)
            self.assertLessEqual(identity["outfit_hue"], 10)
            self.assertGreaterEqual(identity["outfit_saturation"], 0.98)
            self.assertLessEqual(identity["outfit_saturation"], 1.06)

        # Bright natural cloth everywhere; dark V<80, dark L*<38 (even with V=80)
        # and bright head-region pixels must receive zero outfit hue shift.
        frame = np.full((120, 120, 3), (220, 120, 80), dtype=np.uint8)
        frame[8:28, 8:50] = (20, 30, 40)       # V < 80 dark shadow/hair
        frame[36:56, 8:50] = (80, 0, 0)        # V == 80 but L* < 38
        head_mask = np.zeros((120, 120), dtype=np.float32)
        head_mask[68:102, 70:116] = 1.0        # bright pixels inside head/hair region
        alpha = np.ones((120, 120), dtype=np.float32)
        identity = identities[0]
        shifted = helpers["_shift_outfit_colors"](frame, alpha, identity, head_mask=head_mask)
        self.assertTrue(np.array_equal(shifted[8:28, 8:50], frame[8:28, 8:50]))
        self.assertTrue(np.array_equal(shifted[36:56, 8:50], frame[36:56, 8:50]))
        self.assertTrue(np.array_equal(shifted[68:102, 70:116], frame[68:102, 70:116]))
        cloth = np.s_[68:105, 8:56]
        self.assertFalse(np.array_equal(shifted[cloth], frame[cloth]))
        old_hue = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[75, 20, 0]
        new_hue = cv2.cvtColor(shifted, cv2.COLOR_BGR2HSV)[75, 20, 0]
        hue_delta = abs(((int(new_hue) - int(old_hue) + 90) % 180) - 90)
        self.assertLessEqual(hue_delta, 10)

        # Torso-only cloth mask: zero on the head region and on dark hair pixels,
        # active over the outfit torso.
        fixture, track, _ = self.visual_fixture()
        fixture[30:48, 92:148] = (15, 15, 18)  # dark hair on top of the head region
        fixture[200:360, 60:190] = (220, 120, 80)  # bright natural outfit torso
        protected = helpers["_skin_protection_mask"](fixture, [track])
        head = helpers["_head_region_mask"](fixture.shape, [track])
        outfit_alpha = helpers["_torso_cloth_mask"](fixture, protected, [track], head)
        self.assertLess(float(outfit_alpha[30:80, 95:145].max()), 0.05)
        self.assertLess(float(outfit_alpha[30:48, 92:148].max()), 0.05)
        self.assertGreater(float(outfit_alpha[230:350, 70:180].mean()), 0.80)

    def test_visual_identity_maps_upright_tracks_back_to_the_restored_frame(self):
        helpers = self.visual_helpers()
        original, track, (cx, cy) = self.visual_fixture()
        angle = 90.0
        upright = helpers["_rotate_frame_upright"](original, angle)
        rotated_height, rotated_width = upright.shape[:2]
        forward = helpers["_expanded_rotation_matrix"](
            original.shape[1], original.shape[0], angle, (rotated_width, rotated_height))
        x1, y1, x2, y2 = (float(value) for value in track["bbox"])
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        moved = cv2.transform(corners[None], forward)[0]
        upright_track = {
            "bbox": np.array([moved[:, 0].min(), moved[:, 1].min(),
                              moved[:, 0].max(), moved[:, 1].max()], dtype=np.float32),
            "kps": cv2.transform(track["kps"][None], forward)[0],
            "landmark_2d_106": cv2.transform(track["landmark_2d_106"][None], forward)[0],
            "upright_angle": angle,
        }
        restored = helpers["_restore_upright_frame"](
            upright, angle, (original.shape[1], original.shape[0]))
        self.assertTrue(np.array_equal(restored, original))
        identity = helpers["build_visual_identity"](seed="reel-abc", account_id="account_1")
        graded_only = helpers["_grade_background"](restored, None, identity)
        protected = helpers["_skin_protection_mask"](restored, [upright_track])
        # The rotated-space track protects the face (including non-skin makeup)
        # at its true restored position, so that area receives zero outfit shift.
        self.assertGreater(float(protected[cy - 8:cy + 9, cx - 14:cx + 15].mean()), 0.95)
        result = helpers["_apply_visual_identity"](restored, identity, [upright_track])
        self.assertTrue(np.array_equal(result[cy - 30:cy + 30, cx - 30:cx + 30],
                                       graded_only[cy - 30:cy + 30, cx - 30:cx + 30]))
        self.assertTrue(np.array_equal(result[180:321, 200:226],
                                       graded_only[180:321, 200:226]))
        self.assertFalse(np.array_equal(result[230:350, 70:180], restored[230:350, 70:180]))
        self.assertFalse(np.array_equal(result[5:70, 5:235], restored[5:70, 5:235]))

    def test_face_alpha_and_feature_locks_stay_inside_contour_without_old_brow_ghosting(self):
        helpers = self.blend_helpers()
        face = self.semantic_face(cx=80, cy=80, rx=52, ry=58)
        # Pull the outline up so the old unclipped brow/bindi locks protruded
        # above the real facial contour into the hairline.
        angles = np.linspace(0, 2 * np.pi, 33, endpoint=False)
        face.landmark_2d_106[0:33] = np.stack(
            [80 + 45 * np.cos(angles), 90 + 38 * np.sin(angles)], axis=1)
        original = np.full((180, 180, 3), (100, 140, 180), dtype=np.uint8)
        original[20:56, 45:115] = (25, 20, 30)  # dark bangs/brow band
        swapped = np.full_like(original, (150, 120, 200))
        contour = helpers["_face_contour_mask"](face, original.shape)
        inside = contour > 0
        lock = helpers["_feature_lock_mask"](face, original.shape)
        self.assertEqual(lock.shape, inside.shape)
        self.assertEqual(lock.dtype, np.bool_)
        self.assertFalse(np.any(lock & ~inside))
        top = int(np.flatnonzero(inside.any(axis=1))[0])
        self.assertFalse(lock[:top].any())
        self.assertGreater(int(lock.sum()), 20)
        x, y, w, h = cv2.boundingRect(contour)
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        edge_band = max(2.0, min(w, h) * helpers["BLEND_EDGE_BAND_RATIO"])
        alpha = helpers["_dual_zone_face_alpha"](
            inside.astype(np.float32), dist, lock, edge_band, 6.0)
        self.assertEqual(alpha.shape, inside.shape)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertTrue(np.isfinite(alpha).all())
        self.assertGreaterEqual(float(alpha.min()), 0.0)
        self.assertLessEqual(float(alpha.max()), 1.0)
        self.assertTrue(np.all(alpha[lock] == 1.0))
        result = helpers["_protect_face_blend"](original, swapped, face)
        self.assertEqual(result.shape, original.shape)
        self.assertEqual(result.dtype, np.uint8)
        # Locked brow/eye pixels show the swapped face, not the old dark brow.
        locked_points = np.argwhere(lock)
        for row, col in locked_points[::max(1, len(locked_points) // 8)][:8]:
            self.assertFalse(np.array_equal(result[row, col], original[row, col]))
        # Hair above the contour is untouched: no square/angular face paste.
        self.assertTrue(np.array_equal(result[:max(1, top - 12), 50:110],
                                       original[:max(1, top - 12), 50:110]))

    def test_foreground_occluder_rejects_old_brow_patch_but_keeps_hand(self):
        helpers = self.blend_helpers()
        face = self.semantic_face(cx=80, cy=80, rx=52, ry=58)
        original = np.full((160, 160, 3), (100, 140, 180), dtype=np.uint8)
        lock = helpers["_feature_lock_mask"](face, original.shape)
        # Large warm dark makeup/brow patch inside the face but outside locks:
        # old code classed this as a foreground occluder and pasted it back.
        original[86:116, 50:78] = (45, 28, 58)
        # A genuinely non-skin red foreground hand crossing the other cheek.
        original[70:100, 100:122] = (30, 30, 160)
        foreground = helpers["_foreground_occluder_mask"](
            original, face, feature_mask=lock, reference=None)
        self.assertEqual(foreground.shape, original.shape[:2])
        self.assertEqual(foreground.dtype, np.float32)
        self.assertTrue(np.isfinite(foreground).all())
        self.assertGreaterEqual(float(foreground.min()), 0.0)
        self.assertLessEqual(float(foreground.max()), 1.0)
        self.assertLess(float(foreground[90:112, 54:74].mean()), 0.25)
        self.assertGreater(float(foreground[78:92, 106:116].mean()), 0.95)

    def test_outfit_alpha_is_smooth_and_never_produces_rectangular_patch_or_uint8_wrap(self):
        helpers = self.visual_helpers()
        frame, track, _ = self.visual_fixture()
        # Natural blue fabric gradient crossing both dark-clothing thresholds.
        for row in range(150, 360):
            value = 60 + int(150 * (row - 150) / 210)
            frame[row, 55:186] = (value, int(value * 0.55), int(value * 0.35))
        protected = helpers["_skin_protection_mask"](frame, [track])
        head = helpers["_head_region_mask"](frame.shape, [track])
        outfit = helpers["_torso_cloth_mask"](frame, protected, [track], head)
        self.assertEqual(outfit.shape, frame.shape[:2])
        self.assertEqual(outfit.dtype, np.float32)
        self.assertTrue(np.isfinite(outfit).all())
        self.assertGreaterEqual(float(outfit.min()), 0.0)
        self.assertLessEqual(float(outfit.max()), 1.0)
        # The old binary dark/head cut made a blocky torso patch.  The soft
        # matte must change gradually across the same fabric gradient.
        row_means = outfit[190:345, 90:155].mean(axis=1)
        self.assertLess(float(np.abs(np.diff(row_means)).max()), 0.12)
        interior = outfit[200:350, 70:172]
        self.assertLess(float(np.abs(np.diff(interior, axis=0)).max()), 0.12)
        self.assertLess(float(np.abs(np.diff(interior, axis=1)).max()), 0.12)
        self.assertGreater(float(outfit[290:350, 80:170].mean()), 0.60)
        identity = helpers["build_visual_identity"](seed="reel-abc", account_id="account_1")
        shifted = helpers["_shift_outfit_colors"](frame, outfit, identity, head_mask=head)
        self.assertEqual(shifted.shape, frame.shape)
        self.assertEqual(shifted.dtype, np.uint8)
        zero = outfit == 0.0
        self.assertTrue(zero.any())
        self.assertTrue(np.array_equal(shifted[zero], frame[zero]))
        # Bright saturated pixels must clip to 255, never wrap around in uint8.
        bright = np.full((48, 48, 3), 250, dtype=np.uint8)
        ones = np.ones((48, 48), dtype=np.float32)
        shifted_bright = helpers["_shift_outfit_colors"](bright, ones, identity)
        self.assertGreaterEqual(int(shifted_bright.min()), 150)
        graded_bright = helpers["_grade_background"](bright, None, identity)
        self.assertGreaterEqual(int(graded_bright.min()), 120)

    def test_consecutive_frames_keep_face_and_outfit_masks_temporally_stable(self):
        blend = self.blend_helpers()
        visual = self.visual_helpers()
        face1 = self.semantic_face(cx=80, cy=80, rx=52, ry=58)
        face2 = self.semantic_face(cx=81, cy=80, rx=52, ry=58)  # 1 px head motion
        frame1 = np.full((180, 180, 3), (100, 140, 180), dtype=np.uint8)
        frame2 = frame1.copy()
        frame1[50:110, 50:110] = (120, 150, 190)
        frame2[50:110, 51:111] = (120, 150, 190)
        swapped1 = np.full_like(frame1, (150, 120, 200))
        swapped2 = np.full_like(frame2, (151, 121, 201))
        debug1, debug2 = {}, {}
        _, stats1 = blend["_protect_face_blend"](
            frame1, swapped1, face1, return_stats=True, debug=debug1)
        _, stats2 = blend["_protect_face_blend"](
            frame2, swapped2, face2, previous_stats=stats1,
            return_stats=True, debug=debug2)
        alpha1, alpha2 = debug1["face_alpha"], debug2["face_alpha"]
        self.assertEqual(alpha1.shape, alpha2.shape)
        self.assertTrue(np.isfinite(alpha1).all() and np.isfinite(alpha2).all())
        self.assertGreaterEqual(min(float(alpha1.min()), float(alpha2.min())), 0.0)
        self.assertLessEqual(max(float(alpha1.max()), float(alpha2.max())), 1.0)
        self.assertLess(float(np.abs(alpha1 - alpha2).mean()), 0.02)

        fixture, track, _ = self.visual_fixture()
        moved = dict(track)
        moved["bbox"] = track["bbox"] + np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        moved["kps"] = track["kps"] + np.array([1.0, 0.0], dtype=np.float32)
        moved["landmark_2d_106"] = (track["landmark_2d_106"]
                                    + np.array([1.0, 0.0], dtype=np.float32))
        identity = visual["build_visual_identity"](seed="reel-abc", account_id="account_1")
        first_debug, second_debug = {}, {}
        first = visual["_apply_visual_identity"](
            fixture, identity, [track], debug=first_debug)
        shifted_fixture = np.roll(fixture, 1, axis=1)
        second = visual["_apply_visual_identity"](
            shifted_fixture, identity, [moved], debug=second_debug)
        expected = np.roll(first, 1, axis=1)
        for key in ("protected_alpha", "head_mask", "outfit_alpha"):
            a, b = first_debug[key], second_debug[key]
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
            self.assertGreaterEqual(min(float(a.min()), float(b.min())), 0.0)
            self.assertLessEqual(max(float(a.max()), float(b.max())), 1.0)
            self.assertLess(float(np.abs(a - b).mean()), 0.02, key)
        self.assertLess(float(np.abs(second.astype(np.int16)
                                     - expected.astype(np.int16)).mean()), 4.0)

    def test_feathered_swapper_pastes_inside_ellipse_not_square_roi_with_uint8_safe_blend(self):
        swapper = self.swapper_helpers()["_FeatheredFaceSwapper"]

        class Inner:
            def __init__(self):
                self.calls = []

            def get(self, frame, target_face, source_face, paste_back=True):
                self.calls.append(paste_back)
                if paste_back:
                    raise AssertionError("wrapper must request the aligned swap only")
                fake = np.full((128, 128, 3), (240, 250, 255), dtype=np.uint8)
                # Real InsightFace matrices map frame -> aligned crop; its
                # inverse (crop -> frame) places the 128 crop at 0.75 scale,
                # offset (48, 28), i.e. frame square x=48..144, y=28..124.
                matrix = np.array([[1.0 / 0.75, 0.0, -64.0],
                                   [0.0, 1.0 / 0.75, -28.0 / 0.75]], dtype=np.float64)
                return fake, matrix

        inner = Inner()
        wrapper = swapper(inner)
        frame = np.full((160, 160, 3), (30, 60, 90), dtype=np.uint8)
        result = wrapper.get(frame, None, None, paste_back=True)
        self.assertEqual(inner.calls, [False])
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, np.uint8)
        # Center receives the aligned fake face; square-bbox corners outside
        # the elliptical matte keep the original hair/background pixels.
        self.assertGreaterEqual(int(result[78, 96].min()), 240)
        for row, col in ((30, 52), (30, 138), (120, 52), (120, 138)):
            self.assertTrue(np.array_equal(result[row, col], frame[row, col]), (row, col))
        self.assertTrue(np.array_equal(result[:20], frame[:20]))
        fake, _ = wrapper.get(frame, None, None, paste_back=False)
        self.assertTrue(np.array_equal(fake, np.full((128, 128, 3), (240, 250, 255),
                                                     dtype=np.uint8)))

    def test_debug_render_helpers_are_env_gated_and_clip_float_inputs(self):
        helpers = self.debug_helpers()
        import os
        previous = os.environ.pop("DEBUG_RENDER_FRAMES", None)
        try:
            self.assertFalse(helpers["_debug_render_enabled"]())
            os.environ["DEBUG_RENDER_FRAMES"] = "1"
            self.assertTrue(helpers["_debug_render_enabled"]())
        finally:
            if previous is None:
                os.environ.pop("DEBUG_RENDER_FRAMES", None)
            else:
                os.environ["DEBUG_RENDER_FRAMES"] = previous
        clipped = helpers["_debug_uint8"](
            np.array([[[-20.0, 127.5, 300.0]]], dtype=np.float32))
        self.assertEqual(clipped.dtype, np.uint8)
        self.assertEqual(clipped.tolist(), [[[0, 128, 255]]])
        mask = helpers["_debug_uint8"](np.array([[[0.25, 0.5, 1.0]]], dtype=np.float32))
        self.assertEqual(mask.tolist(), [[[64, 128, 255]]])

    def test_visual_identity_is_wired_into_swap_video_and_worker_routes(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        swap_body = source[source.index("def swap_video("):source.index("\napp = FastAPI", 0)]
        self.assertIn("build_visual_identity(seed=seed, account_id=account_id)", swap_body)
        self.assertIn("_apply_visual_identity(", swap_body)
        self.assertLess(swap_body.index("_apply_visual_identity("),
                        swap_body.index("_polish_frame(frame)"))
        self.assertIn("account_id: str = Form(default='')", source)
        self.assertIn("reel_id: str = Form(default='')", source)
        run_files = source[source.index("def _run_swap_files("):source.index("@app.post('/swap-files')")]
        self.assertIn("seed=reel_id, account_id=account_id", run_files)
        request_start = source.index("class SwapRequest(")
        swap_request = source[request_start:source.index("\ndef ", request_start)]
        self.assertIn("account_id: str = ''", swap_request)
        self.assertIn("reel_id: str = ''", swap_request)
        main_source = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('data={"caption": caption, "account_id": account_id, "reel_id": reel_id}', main_source)
        self.assertIn("account_id=account_id, reel_id=str(reel[\"id\"])", main_source)


if __name__ == "__main__":
    unittest.main()
